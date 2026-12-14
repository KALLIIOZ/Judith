"""Fusion de las senales para estimar actividad.

- HOG + SVM confirma que hay una persona erguida.
- La velocidad del centro de la caja de movimiento distingue caminar de estar
  de pie. Se normaliza por la altura de la persona para que no dependa de la
  distancia a la camara.
- La geometria de la silueta permite marcar una postura horizontal sostenida.
  Es una heuristica de apoyo, no un detector de caidas validado.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from config import ActivityConfig
from src.domain import (
    Activity,
    ActivityState,
    BoundingBox,
    SilhouetteGeometry,
)


@dataclass(frozen=True)
class _SpeedSample:
    timestamp: float
    x: float
    y: float
    body_height: float


class SpeedEstimator:
    """Velocidad suavizada en alturas de cuerpo por segundo."""

    def __init__(self, config: ActivityConfig) -> None:
        self._config = config
        self._samples: deque[_SpeedSample] = deque()
        self._smooth_center: np.ndarray | None = None
        self._smooth_height: float | None = None
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._smooth_center = None
        self._smooth_height = None
        self._last_timestamp = None

    def update(self, timestamp: float, box: BoundingBox | None) -> float | None:
        """Actualiza con la caja del movimiento y devuelve la velocidad actual."""
        gap = (
            None
            if self._last_timestamp is None
            else timestamp - self._last_timestamp
        )
        if gap is not None and (gap < 0 or gap > 2.0 * self._config.speed_window_s):
            self.reset()

        if box is not None and box.is_valid:
            center = np.asarray(box.center, dtype=np.float64)
            height = float(max(1, box.h))
            alpha = min(0.95, max(0.05, self._config.center_smoothing))
            if self._smooth_center is None:
                self._smooth_center = center
            else:
                self._smooth_center = (
                    alpha * center + (1.0 - alpha) * self._smooth_center
                )
            if self._smooth_height is None:
                self._smooth_height = height
            else:
                self._smooth_height = (
                    alpha * height + (1.0 - alpha) * self._smooth_height
                )

            self._samples.append(
                _SpeedSample(
                    timestamp=timestamp,
                    x=float(self._smooth_center[0]),
                    y=float(self._smooth_center[1]),
                    body_height=float(self._smooth_height),
                )
            )
            self._last_timestamp = timestamp

        # Las muestras viejas se descartan aunque la persona se detenga.
        while (
            self._samples
            and timestamp - self._samples[0].timestamp
            > self._config.speed_window_s
        ):
            self._samples.popleft()

        return self._compute_speed()

    def _compute_speed(self) -> float | None:
        if len(self._samples) < 3:
            return None
        first, last = self._samples[0], self._samples[-1]
        span = last.timestamp - first.timestamp
        if span < self._config.speed_min_span_s:
            return None

        # Comparar la mitad inicial contra la final reduce el efecto del
        # temblor del detector y del balanceo normal al estar de pie.
        samples = list(self._samples)
        middle = len(samples) // 2
        early = samples[:middle]
        late = samples[middle:]
        if not early or not late:
            return None

        early_t = sum(sample.timestamp for sample in early) / len(early)
        late_t = sum(sample.timestamp for sample in late) / len(late)
        dt = late_t - early_t
        if dt <= 1e-6:
            return None

        early_x = sum(sample.x for sample in early) / len(early)
        early_y = sum(sample.y for sample in early) / len(early)
        late_x = sum(sample.x for sample in late) / len(late)
        late_y = sum(sample.y for sample in late) / len(late)
        distance = math.hypot(late_x - early_x, late_y - early_y)

        mean_height = sum(sample.body_height for sample in samples) / len(samples)
        if mean_height <= 1.0:
            return None
        return float(distance / dt / mean_height)


class ActivityClassifier:
    """Clasificador con histeresis para evitar cambios de etiqueta por ruido."""

    def __init__(self, config: ActivityConfig) -> None:
        self._config = config
        self._label = Activity.ABSENT
        self._candidate: Activity | None = None
        self._candidate_frames = 0
        self._horizontal_started_ts: float | None = None
        self._horizontal_alerted = False

    def _raw_label(
        self,
        session_active: bool,
        upright_confirmed: bool,
        geometry: SilhouetteGeometry | None,
        geometry_fresh: bool,
        speed: float | None,
    ) -> Activity:
        if not session_active:
            return Activity.ABSENT

        horizontal = False
        if geometry_fresh and geometry is not None:
            # La relacion de aspecto es la evidencia principal: una persona
            # acostada ocupa mas ancho que alto. El angulo del torso solo
            # refuerza el caso cuando la caja ya es al menos cuadrada; asi se
            # evita que un fragmento vertical del blob (con PCA horizontal)
            # dispare una falsa alarma.
            horizontal = (
                geometry.aspect_ratio >= self._config.horizontal_aspect_ratio
            )
            if (
                not horizontal
                and geometry.aspect_ratio >= 1.0
                and geometry.torso_angle_deg is not None
                and abs(geometry.torso_angle_deg)
                >= self._config.horizontal_tilt_deg
            ):
                horizontal = True

        # Si HOG confirma una persona erguida, esa evidencia manda sobre una
        # mascara fragmentada que podria parecer horizontal.
        if horizontal and not upright_confirmed:
            return Activity.HORIZONTAL
        if upright_confirmed:
            # Histeresis: para empezar a caminar hace falta superar el umbral
            # alto; para dejar de caminar hay que caer por debajo del bajo.
            # Evita parpadeos cuando la velocidad ronda la frontera.
            threshold = (
                self._config.standing_speed_threshold
                if self._label == Activity.WALKING
                else self._config.walking_speed_threshold
            )
            if speed is not None and speed >= threshold:
                return Activity.WALKING
            return Activity.STANDING
        return Activity.UNKNOWN

    def update(
        self,
        timestamp: float,
        session_active: bool,
        upright_confirmed: bool,
        geometry: SilhouetteGeometry | None,
        geometry_fresh: bool,
        speed: float | None,
    ) -> ActivityState:
        if not session_active:
            changed = self._label != Activity.ABSENT
            self._label = Activity.ABSENT
            self._candidate = None
            self._candidate_frames = 0
            self._horizontal_started_ts = None
            self._horizontal_alerted = False
            return ActivityState(
                label=Activity.ABSENT,
                changed=changed,
                speed_body_heights_s=None,
                upright_confirmed=False,
                horizontal_for_s=0.0,
                horizontal_alert=False,
                alert_triggered=False,
                reason="Sin presencia en la escena",
            )

        raw = self._raw_label(
            session_active,
            upright_confirmed,
            geometry,
            geometry_fresh,
            speed,
        )
        changed = False
        if raw == self._label:
            self._candidate = None
            self._candidate_frames = 0
        else:
            if raw == self._candidate:
                self._candidate_frames += 1
            else:
                self._candidate = raw
                self._candidate_frames = 1
            if self._candidate_frames >= max(1, self._config.confirm_frames):
                self._label = raw
                self._candidate = None
                self._candidate_frames = 0
                changed = True

        horizontal_for_s = 0.0
        horizontal_alert = False
        alert_triggered = False
        if self._label == Activity.HORIZONTAL:
            if self._horizontal_started_ts is None:
                self._horizontal_started_ts = timestamp
            horizontal_for_s = max(0.0, timestamp - self._horizontal_started_ts)
            horizontal_alert = (
                horizontal_for_s >= self._config.horizontal_alert_s
            )
            if horizontal_alert and not self._horizontal_alerted:
                self._horizontal_alerted = True
                alert_triggered = True
        else:
            self._horizontal_started_ts = None
            self._horizontal_alerted = False

        if self._label == Activity.HORIZONTAL:
            reason = "Silueta horizontal sin confirmacion de persona erguida"
        elif self._label == Activity.WALKING:
            reason = "Persona erguida confirmada por HOG y con desplazamiento"
        elif self._label == Activity.STANDING:
            reason = "Persona erguida confirmada por HOG sin desplazamiento"
        elif self._label == Activity.UNKNOWN:
            reason = "Movimiento presente, persona erguida no confirmada"
        else:
            reason = ""

        return ActivityState(
            label=self._label,
            changed=changed,
            speed_body_heights_s=speed,
            upright_confirmed=upright_confirmed,
            horizontal_for_s=horizontal_for_s,
            horizontal_alert=horizontal_alert,
            alert_triggered=alert_triggered,
            reason=reason,
        )
