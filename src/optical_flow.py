"""Flujo optico para medir la velocidad vertical de una posible caida.

Se soportan dos calculos:

- **Farneback (denso)**: calcula un vector por pixel sobre una copia reducida
  del frame y toma la mediana dentro de la silueta de la persona.
- **Lucas-Kanade (disperso)**: sigue esquinas dentro de la caja de la persona.

La velocidad se expresa en *alturas de cuerpo por segundo*, usando como escala
el lado mayor de la caja (una aproximacion a la longitud del cuerpo que no
depende de si la persona esta de pie o acostada). En coordenadas de imagen, el
eje Y crece hacia abajo: una caida produce un pico positivo fuerte y luego una
detencion.

El patron pico -> detencion es una **heuristica**. No es un detector de caidas
validado ni un dispositivo medico.
"""

from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from config import OpticalFlowConfig
from src.domain import BoundingBox, OpticalFlowResult

logger = logging.getLogger(__name__)

_VALID_METHODS = {"farneback", "lk"}


class OpticalFlowAnalyzer:
    """Calcula flujo vertical y mantiene el estado temporal del patron de caida."""

    def __init__(self, config: OpticalFlowConfig) -> None:
        self._config = config
        method = config.method.strip().lower()
        if not config.enabled or method == "none":
            method = "none"
        elif method not in _VALID_METHODS:
            logger.warning(
                "Metodo de flujo optico desconocido '%s'; se desactiva. Usa "
                "'farneback' o 'lk'.",
                config.method,
            )
            method = "none"
        self._method = method

        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._prev_scale: float | None = None
        self._prev_points: np.ndarray | None = None

        # Pico candidato que aun no fue seguido por una detencion.
        self._peak_ts: float | None = None
        self._peak_speed: float | None = None
        # Ultimo patron pico -> detencion confirmado.
        self._last_peak_speed: float | None = None
        self._last_peak_ts: float | None = None
        self._last_fall_pattern_ts: float | None = None
        self._last_alert_ts: float | None = None

    @property
    def method(self) -> str:
        return self._method

    @property
    def available(self) -> bool:
        return self._method in _VALID_METHODS

    def reset(self) -> None:
        """Olvida el frame anterior y el patron temporal (nueva sesion)."""
        self._prev_gray = None
        self._prev_ts = None
        self._prev_scale = None
        self._prev_points = None
        self._peak_ts = None
        self._peak_speed = None
        self._last_peak_speed = None
        self._last_peak_ts = None
        self._last_fall_pattern_ts = None
        self._last_alert_ts = None

    def idle_result(self, reason: str) -> OpticalFlowResult:
        """Resultado sin calculo, para frames sin sujeto o con flujo apagado."""
        return OpticalFlowResult(
            method=self._method,
            available=self.available,
            valid=False,
            points=0,
            mean_dx_px=None,
            mean_dy_px=None,
            vertical_speed_body_heights_s=None,
            magnitude_body_heights_s=None,
            body_length_px=None,
            downward=False,
            peak_detected=False,
            fall_pattern=False,
            alert_triggered=False,
            peak_vertical_speed=None,
            seconds_since_peak=None,
            stopped_after_peak=False,
            reason=reason,
        )

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _scale_for(self, width: int) -> float:
        scale = min(
            float(self._config.process_scale),
            float(self._config.max_process_width) / float(max(1, width)),
        )
        return max(0.15, min(1.0, scale))

    @staticmethod
    def _scale_box(box: BoundingBox, scale: float, width: int, height: int) -> BoundingBox:
        return BoundingBox(
            int(round(box.x * scale)),
            int(round(box.y * scale)),
            int(round(box.w * scale)),
            int(round(box.h * scale)),
        ).clip(width, height)

    def _region_mask(
        self,
        mask: np.ndarray | None,
        box: BoundingBox,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Mascara del cuerpo dentro de la caja; si falta, usa la caja entera."""
        height, width = shape
        region = np.zeros((height, width), dtype=np.uint8)
        if mask is not None and mask.size > 0:
            scaled = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            roi = scaled[box.y : box.y2, box.x : box.x2]
            if roi.size > 0 and cv2.countNonZero(roi) >= self._config.mask_min_pixels:
                region[box.y : box.y2, box.x : box.x2] = roi
                return region
        region[box.y : box.y2, box.x : box.x2] = 255
        return region

    def _dense_displacement(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        box: BoundingBox,
        mask: np.ndarray | None,
    ) -> tuple[float, float, int] | None:
        """Mediana del flujo Farneback dentro de la caja (px del frame reducido)."""
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            current,
            None,
            self._config.farneback_pyr_scale,
            self._config.farneback_levels,
            self._config.farneback_winsize,
            self._config.farneback_iterations,
            self._config.farneback_poly_n,
            self._config.farneback_poly_sigma,
            0,
        )
        if flow is None:
            return None

        region_flow = flow[box.y : box.y2, box.x : box.x2]
        if region_flow.size == 0:
            return None
        region_mask = self._region_mask(mask, box, previous.shape[:2])
        selected = region_mask[box.y : box.y2, box.x : box.x2] > 0
        if int(np.count_nonzero(selected)) < self._config.min_points:
            return None

        vectors = region_flow[selected]
        if vectors.shape[0] < self._config.min_points:
            return None
        dx = float(np.median(vectors[:, 0]))
        dy = float(np.median(vectors[:, 1]))
        return dx, dy, int(vectors.shape[0])

    def _detect_lk_points(
        self, gray: np.ndarray, box: BoundingBox, mask: np.ndarray | None
    ) -> np.ndarray | None:
        """Esquinas dentro de la caja para el metodo disperso."""
        region_mask = self._region_mask(mask, box, gray.shape[:2])
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self._config.max_points,
            qualityLevel=self._config.lk_quality,
            minDistance=self._config.lk_min_distance,
            mask=region_mask,
            blockSize=7,
            useHarrisDetector=False,
        )
        if points is None or len(points) < self._config.min_points:
            return None
        return np.asarray(points, dtype=np.float32).reshape(-1, 2)

    def _sparse_displacement(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        box: BoundingBox,
        mask: np.ndarray | None,
    ) -> tuple[float, float, int] | None:
        """Sigue puntos con Lucas-Kanade y devuelve su desplazamiento mediano."""
        points = self._prev_points
        if points is None or len(points) < self._config.min_points:
            # En el primer frame solo se detectan puntos; el movimiento se
            # empieza a medir en el siguiente.
            self._prev_points = self._detect_lk_points(previous, box, mask)
            return None

        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            points.reshape(-1, 1, 2).astype(np.float32),
            None,
            winSize=(self._config.lk_win_size, self._config.lk_win_size),
            maxLevel=self._config.lk_max_level,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if next_points is None or status is None:
            self._prev_points = self._detect_lk_points(current, box, mask)
            return None

        status = np.asarray(status).reshape(-1)
        errors = (
            np.asarray(errors).reshape(-1)
            if errors is not None
            else np.zeros_like(status, dtype=np.float32)
        )
        tracked = np.asarray(next_points).reshape(-1, 2)
        valid = (
            (status == 1)
            & np.isfinite(tracked).all(axis=1)
            & (errors < self._config.lk_max_error)
        )
        old = points[valid]
        new = tracked[valid]
        if old.shape[0] < self._config.min_points:
            self._prev_points = self._detect_lk_points(current, box, mask)
            return None

        # Conservar puntos que siguen cerca de la caja actual evita que el
        # fondo o un blob vecino contaminen la mediana.
        margin = 0.25
        x1 = box.x - box.w * margin
        y1 = box.y - box.h * margin
        x2 = box.x2 + box.w * margin
        y2 = box.y2 + box.h * margin
        inside = (
            (new[:, 0] >= x1)
            & (new[:, 0] <= x2)
            & (new[:, 1] >= y1)
            & (new[:, 1] <= y2)
        )
        old = old[inside]
        new = new[inside]
        if new.shape[0] < self._config.min_points:
            self._prev_points = self._detect_lk_points(current, box, mask)
            return None

        displacement = new - old
        dx = float(np.median(displacement[:, 0]))
        dy = float(np.median(displacement[:, 1]))
        self._prev_points = new
        return dx, dy, int(new.shape[0])

    def _update_fall_state(
        self, timestamp: float, vertical_speed: float | None
    ) -> dict[str, object]:
        """Detecta pico descendente y su detencion posterior."""
        peak_detected = False
        stopped = False
        alert_triggered = False

        if (
            vertical_speed is not None
            and vertical_speed >= self._config.fall_peak_speed
        ):
            peak_detected = True
            if self._peak_ts is None or vertical_speed >= (self._peak_speed or 0.0):
                self._peak_ts = timestamp
                self._peak_speed = float(vertical_speed)

        if self._peak_ts is not None:
            age = max(0.0, timestamp - self._peak_ts)
            if age > self._config.fall_max_peak_age_s:
                # El pico no fue seguido de una detencion: se descarta.
                self._peak_ts = None
                self._peak_speed = None
            elif (
                vertical_speed is not None
                and vertical_speed <= self._config.fall_stop_speed
                and age >= self._config.fall_min_peak_age_s
            ):
                stopped = True
                peak_speed = self._peak_speed or 0.0
                self._last_peak_speed = peak_speed
                self._last_peak_ts = timestamp
                self._last_fall_pattern_ts = timestamp
                if (
                    self._last_alert_ts is None
                    or timestamp - self._last_alert_ts
                    >= self._config.fall_alert_cooldown_s
                ):
                    alert_triggered = True
                    self._last_alert_ts = timestamp
                self._peak_ts = None
                self._peak_speed = None

        fall_pattern = stopped
        if (
            self._last_fall_pattern_ts is not None
            and timestamp - self._last_fall_pattern_ts
            <= self._config.fall_pattern_hold_s
        ):
            fall_pattern = True

        seconds_since_peak: float | None = None
        if self._peak_ts is not None:
            seconds_since_peak = max(0.0, timestamp - self._peak_ts)
        elif self._last_peak_ts is not None:
            seconds_since_peak = max(0.0, timestamp - self._last_peak_ts)

        peak_speed = self._peak_speed if self._peak_ts is not None else self._last_peak_speed
        return {
            "peak_detected": peak_detected,
            "fall_pattern": fall_pattern,
            "alert_triggered": alert_triggered,
            "peak_vertical_speed": peak_speed,
            "seconds_since_peak": seconds_since_peak,
            "stopped_after_peak": stopped,
        }

    def update(
        self,
        frame: np.ndarray,
        timestamp: float,
        box: BoundingBox | None,
        mask: np.ndarray | None = None,
    ) -> OpticalFlowResult:
        """Calcula el flujo del frame actual respecto del anterior."""
        if not self.available:
            return self.idle_result("Flujo optico deshabilitado")
        if frame is None or frame.size == 0:
            return self.idle_result("Frame vacio")
        if box is None or not box.is_valid:
            return self.idle_result("Sin caja de sujeto para medir flujo")

        body_length = float(max(box.w, box.h))
        if body_length < self._config.min_body_length_px:
            self._prev_gray = None
            self._prev_ts = None
            self._prev_points = None
            return self.idle_result("Sujeto demasiado pequeno para medir flujo")

        gray = self._to_gray(frame)
        frame_h, frame_w = gray.shape[:2]
        scale = self._scale_for(frame_w)
        if scale < 0.999:
            small = cv2.resize(
                gray,
                (max(1, int(round(frame_w * scale))), max(1, int(round(frame_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray
        small_h, small_w = small.shape[:2]
        small_box = self._scale_box(box, scale, small_w, small_h)
        if not small_box.is_valid:
            return self.idle_result("Caja de sujeto fuera del frame")

        if (
            self._prev_gray is None
            or self._prev_ts is None
            or self._prev_scale is None
            or abs(self._prev_scale - scale) > 1e-6
        ):
            self._prev_gray = small
            self._prev_ts = timestamp
            self._prev_scale = scale
            self._prev_points = (
                self._detect_lk_points(small, small_box, mask)
                if self._method == "lk"
                else None
            )
            return self.idle_result("Primer frame de flujo; se necesita el siguiente")

        gap = timestamp - self._prev_ts
        if gap <= 0.0 or gap > self._config.reset_gap_s:
            self._prev_gray = small
            self._prev_ts = timestamp
            self._prev_scale = scale
            self._prev_points = (
                self._detect_lk_points(small, small_box, mask)
                if self._method == "lk"
                else None
            )
            return self.idle_result("Salto temporal; se reinicia el flujo")

        if self._method == "farneback":
            displacement = self._dense_displacement(
                self._prev_gray, small, small_box, mask
            )
        else:
            displacement = self._sparse_displacement(
                self._prev_gray, small, small_box, mask
            )

        self._prev_gray = small
        self._prev_ts = timestamp
        self._prev_scale = scale

        if displacement is None:
            return self.idle_result("Flujo insuficiente en este frame")

        dx_small, dy_small, points = displacement
        # Volver a pixeles del frame original antes de normalizar.
        dx_px = dx_small / scale
        dy_px = dy_small / scale
        vertical_speed = (dy_px / gap) / body_length
        magnitude = (math.hypot(dx_px, dy_px) / gap) / body_length

        fall = self._update_fall_state(timestamp, vertical_speed)
        peak_speed = fall["peak_vertical_speed"]
        if fall["alert_triggered"]:
            reason = (
                f"Pico descendente de {float(peak_speed or 0.0):.2f} alturas/s " # type: ignore
                "seguido de detencion; patron de caida heuristico"
            )
        elif fall["stopped_after_peak"]:
            reason = "Pico descendente con detencion; patron de caida heuristico"
        elif fall["peak_detected"]:
            reason = (
                f"Pico descendente de {vertical_speed:.2f} alturas/s; "
                "esperando detencion"
            )
        elif fall["fall_pattern"]:
            reason = "Patron de caida reciente (pico + detencion)"
        else:
            reason = "Flujo vertical sin patron de caida"

        return OpticalFlowResult(
            method=self._method,
            available=True,
            valid=True,
            points=points,
            mean_dx_px=float(dx_px),
            mean_dy_px=float(dy_px),
            vertical_speed_body_heights_s=float(vertical_speed),
            magnitude_body_heights_s=float(magnitude),
            body_length_px=body_length,
            downward=vertical_speed > self._config.still_speed,
            peak_detected=bool(fall["peak_detected"]),
            fall_pattern=bool(fall["fall_pattern"]),
            alert_triggered=bool(fall["alert_triggered"]),
            peak_vertical_speed=(
                None if peak_speed is None else float(peak_speed) # type: ignore
            ),
            seconds_since_peak=(
                None
                if fall["seconds_since_peak"] is None
                else float(fall["seconds_since_peak"]) # type: ignore
            ),
            stopped_after_peak=bool(fall["stopped_after_peak"]),
            reason=reason,
        )
