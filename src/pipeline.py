"""Orquestador del pipeline de monitoreo.

Orden de cada frame:
1. MOG2 detecta movimiento y presencia; una entrada abre una sesion.
2. Si la sesion esta abierta, HOG + SVM busca personas erguidas en las ROIs de
   movimiento (con cache temporal para no ejecutarlo en todos los frames).
3. Se elige una caja de sujeto y se extrae la geometria de la silueta.
4. Se estima velocidad y actividad con histeresis.
5. Se generan eventos, se escribe el CSV y se devuelve un FrameAnalysis para la
   interfaz.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from config import AppConfig
from src.activity import ActivityClassifier, SpeedEstimator
from src.domain import (
    Activity,
    BoundingBox,
    FrameAnalysis,
    MonitoringEvent,
    PersonDetection,
    Posture,
)
from src.events import AnalysisLogger
from src.geometry import GeometryExtractor
from src.motion import MotionDetector
from src.optical_flow import OpticalFlowAnalyzer
from src.person import PersonDetector
from src.posture import PostureClassifier

logger = logging.getLogger(__name__)


@dataclass
class PipelineStats:
    """Contadores utiles para el resumen final."""

    frames: int = 0
    sessions_started: int = 0
    sessions_closed: int = 0
    events: int = 0
    activity_changes: int = 0
    horizontal_alerts: int = 0
    fall_alerts: int = 0
    posture_changes: int = 0
    flow_runs: int = 0
    hog_runs: int = 0
    hog_positive_frames: int = 0
    backend: str = "none"
    flow_method: str = "none"
    posture_backend: str = "heuristic"


class MonitoringPipeline:
    """Une los modelos y mantiene el estado temporal entre frames."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._motion = MotionDetector(config.motion)
        self._person = PersonDetector(config.person)
        self._geometry = GeometryExtractor(config.geometry)
        self._speed = SpeedEstimator(config.activity)
        self._activity = ActivityClassifier(config.activity)
        self._flow = OpticalFlowAnalyzer(config.optical_flow)
        self._posture = PostureClassifier(config.posture)
        self._logger = AnalysisLogger(config.logging)

        self._session_active = False
        self._session_started_ts: float | None = None
        self._last_seen_ts: float | None = None
        self._last_motion_box: BoundingBox | None = None
        self._last_subject_box: BoundingBox | None = None
        self._last_hog_box: BoundingBox | None = None
        self._last_detections: tuple[PersonDetection, ...] = ()
        self._last_detection_ts: float | None = None
        self._last_hog_ts: float | None = None
        self._last_geometry = None
        self._last_geometry_ts: float | None = None
        self._last_activity = Activity.ABSENT
        self._last_posture = Posture.UNKNOWN
        self._session_id = 0
        self._hog_countdown = 0
        self._stats = PipelineStats(
            backend=self._person.backend,
            flow_method=self._flow.method,
            posture_backend=self._posture.backend,
        )

        if not self._person.available:
            logger.warning(
                "El pipeline arrancara sin HOG+SVM. La geometria y MOG2 seguiran "
                "funcionando, pero la actividad quedara como UNKNOWN hasta cargar "
                "models/hog_svm.joblib (ver training/README_TRAINING.md)."
            )

    @property
    def stats(self) -> PipelineStats:
        return self._stats

    @property
    def logger(self) -> AnalysisLogger:
        return self._logger

    def _run_person_detection(
        self,
        frame: np.ndarray,
        motion_boxes: tuple[BoundingBox, ...],
        timestamp: float,
    ) -> tuple[list[PersonDetection], bool]:
        """Ejecuta HOG con cadencia y devuelve (detecciones vigentes, si corrio)."""
        frame_h, frame_w = frame.shape[:2]
        rois = list(motion_boxes)
        # Continuidad: MOG2 puede fragmentar o perder la silueta cuando la
        # persona se detiene. Se sigue buscando alrededor de la ultima caja
        # confirmada por HOG, aunque el blob actual este en otra zona.
        if self._last_hog_box is not None:
            continuity = self._last_hog_box.expand(
                0.5, frame_width=frame_w, frame_height=frame_h
            )
            if continuity.is_valid and not any(
                continuity.iou(box) > 0.5 for box in rois
            ):
                rois.append(continuity)
        if not rois:
            fallback = self._last_motion_box or self._last_subject_box
            if fallback is not None:
                rois = [
                    fallback.expand(
                        0.35, frame_width=frame_w, frame_height=frame_h
                    )
                ]

        ran = False
        self._hog_countdown -= 1
        if self._hog_countdown <= 0:
            fresh = self._person.detect(frame, rois=rois)
            ran = True
            self._hog_countdown = max(
                1, self._config.person.detect_interval_frames
            )
            self._stats.hog_runs += 1
            if fresh:
                self._last_detections = tuple(fresh)
                self._last_detection_ts = timestamp
                self._last_hog_ts = timestamp
                self._last_seen_ts = timestamp
                self._last_hog_box = max(
                    fresh, key=lambda item: item.score
                ).box
                self._stats.hog_positive_frames += 1

        if (
            self._last_detections
            and self._last_detection_ts is not None
            and timestamp - self._last_detection_ts
            <= self._config.person.detection_ttl_s
        ):
            return list(self._last_detections), ran

        self._last_detections = ()
        self._last_detection_ts = None
        return [], ran

    def _close_session(self, timestamp: float) -> MonitoringEvent | None:
        if (
            self._session_started_ts is None
            or self._last_seen_ts is None
            or timestamp - self._last_seen_ts < self._config.activity.exit_timeout_s
        ):
            return None

        duration = timestamp - self._session_started_ts
        event = MonitoringEvent(
            name="session_end",
            note=(
                f"Salida tras {timestamp - self._last_seen_ts:.1f}s sin evidencia "
                f"de persona; sesion de {duration:.1f}s"
            ),
        )
        self._session_active = False
        self._stats.sessions_closed += 1
        self._session_started_ts = None
        self._last_seen_ts = None
        self._last_motion_box = None
        self._last_subject_box = None
        self._last_hog_box = None
        self._last_detections = ()
        self._last_detection_ts = None
        self._last_hog_ts = None
        self._last_geometry = None
        self._last_geometry_ts = None
        self._speed.reset()
        self._flow.reset()
        self._posture.reset()
        self._last_posture = Posture.UNKNOWN
        self._hog_countdown = 0
        return event

    def process(
        self, frame: np.ndarray, timestamp: float, frame_index: int | None = None
    ) -> FrameAnalysis:
        """Procesa un frame y devuelve todo su analisis."""
        if frame is None or frame.size == 0:
            raise ValueError("Frame vacio en MonitoringPipeline")

        self._stats.frames += 1
        if frame_index is None:
            frame_index = self._stats.frames - 1
        frame_h, frame_w = frame.shape[:2]
        events: list[MonitoringEvent] = []

        motion = self._motion.update(frame, timestamp)

        # 1. Entrada: se abre una sesion cuando MOG2 confirma presencia.
        if not self._session_active and motion.present:
            self._session_active = True
            self._session_started_ts = timestamp
            self._last_seen_ts = timestamp
            self._session_id += 1
            self._hog_countdown = 0
            self._flow.reset()
            self._posture.reset()
            self._last_posture = Posture.UNKNOWN
            self._stats.sessions_started += 1
            events.append(
                MonitoringEvent(
                    name="session_start",
                    note="Entrada detectada por MOG2 (presencia confirmada)",
                )
            )

        if self._session_active and (motion.present or motion.active):
            self._last_seen_ts = timestamp
        if motion.primary_box is not None:
            self._last_motion_box = motion.primary_box

        # 2. HOG + SVM, solo mientras la sesion esta abierta.
        detections: list[PersonDetection] = []
        hog_ran = False
        if self._session_active:
            detections, hog_ran = self._run_person_detection(
                frame, motion.boxes, timestamp
            )

        # 3. Cierre: MOG2 ya perdio presencia y no hay evidencia reciente de
        # persona/HOG. Se evalua despues de HOG para no cerrar con una deteccion.
        if self._session_active and not motion.present:
            close_event = self._close_session(timestamp)
            if close_event is not None:
                events.append(close_event)

        # 4. Sujeto: se prefiere HOG; si no, el blob de movimiento.
        subject_box: BoundingBox | None = None
        subject_source = "none"
        best_detection: PersonDetection | None = None
        if detections:
            best_detection = max(detections, key=lambda item: item.score)
        if self._session_active and best_detection is not None:
            subject_box = best_detection.box
            subject_source = "hog-svm"
        elif self._session_active and motion.primary_box is not None:
            subject_box = motion.primary_box
            subject_source = "motion"
        elif self._session_active and self._last_subject_box is not None:
            subject_box = self._last_subject_box
            subject_source = "cached"
        if subject_box is not None:
            self._last_subject_box = subject_box

        # 5. Geometria de la silueta. Si el blob se fragmenta o desaparece por
        # unos instantes, se reutiliza la ultima geometria valida (marcada como
        # stale) para no perder la etiqueta inmediatamente.
        geometry = None
        geometry_stale = False
        if self._session_active and subject_box is not None:
            candidate_boxes: list[BoundingBox] = [subject_box]
            if (
                motion.primary_box is not None
                and motion.primary_box.iou(subject_box) < 0.05
            ):
                candidate_boxes.append(motion.primary_box)

            fresh_geometry = None
            for candidate in candidate_boxes:
                fresh_geometry = self._geometry.extract(motion.mask, candidate)
                if fresh_geometry is not None:
                    break

            if fresh_geometry is not None:
                geometry = fresh_geometry
                self._last_geometry = fresh_geometry
                self._last_geometry_ts = timestamp
            elif (
                self._last_geometry is not None
                and self._last_geometry_ts is not None
                and timestamp - self._last_geometry_ts
                <= self._config.activity.geometry_ttl_s
            ):
                geometry = self._last_geometry
                geometry_stale = True

        # 6. Velocidad: se calcula con el blob de movimiento, que sigue el
        # cuerpo y no la caja algo inestable de HOG.
        if self._session_active:
            speed = self._speed.update(
                timestamp,
                motion.primary_box if motion.active else None,
            )
        else:
            self._speed.reset()
            speed = None

        upright_recent = (
            self._session_active
            and self._last_hog_ts is not None
            and timestamp - self._last_hog_ts
            <= self._config.activity.upright_ttl_s
        )

        # 7. Flujo optico: velocidad vertical dentro de la caja del sujeto.
        if self._session_active and subject_box is not None:
            flow = self._flow.update(frame, timestamp, subject_box, motion.mask)
            if flow.valid:
                self._stats.flow_runs += 1
        else:
            flow = self._flow.idle_result("Sin sesion o sujeto para medir flujo")

        # 8. Postura: modelo SVM/RandomForest si existe; si no, heuristica.
        posture = self._posture.update(
            timestamp=timestamp,
            session_active=self._session_active,
            geometry=geometry,
            geometry_fresh=geometry is not None and not geometry_stale,
            speed=speed,
            flow=flow,
            upright_confirmed=upright_recent,
            frame_width=frame_w,
            frame_height=frame_h,
        )

        # 9. Actividad: fusion de HOG, velocidad y geometria.
        previous_activity = self._last_activity
        activity = self._activity.update(
            timestamp=timestamp,
            session_active=self._session_active,
            upright_confirmed=upright_recent,
            geometry=geometry,
            geometry_fresh=geometry is not None and not geometry_stale,
            speed=speed,
        )
        if (
            activity.changed
            and activity.label
            in (Activity.STANDING, Activity.WALKING, Activity.HORIZONTAL)
        ):
            self._stats.activity_changes += 1
            events.append(
                MonitoringEvent(
                    name="activity_change",
                    note=(
                        f"{previous_activity.value} -> {activity.label.value}; "
                        f"{activity.reason}"
                    ),
                )
            )

        previous_posture = self._last_posture
        if (
            posture.changed
            and posture.label
            in (Posture.STANDING, Posture.SITTING, Posture.LYING)
        ):
            self._stats.posture_changes += 1
            events.append(
                MonitoringEvent(
                    name="posture_change",
                    note=(
                        f"{previous_posture.value} -> {posture.label.value}; "
                        f"{posture.reason}"
                    ),
                )
            )
        self._last_posture = posture.label

        if activity.alert_triggered:
            self._stats.horizontal_alerts += 1
            events.append(
                MonitoringEvent(
                    name="horizontal_alert",
                    note=(
                        f"Postura horizontal sostenida durante "
                        f"{activity.horizontal_for_s:.1f}s; revisar imagen"
                    ),
                )
            )

        # La alerta de caida se agrega al final para que el HUD la muestre
        # como ultimo evento del frame.
        if flow.alert_triggered:
            self._stats.fall_alerts += 1
            peak_text = (
                "--"
                if flow.peak_vertical_speed is None
                else f"{flow.peak_vertical_speed:.2f}"
            )
            current_text = (
                "--"
                if flow.vertical_speed_body_heights_s is None
                else f"{flow.vertical_speed_body_heights_s:.2f}"
            )
            events.append(
                MonitoringEvent(
                    name="fall_alert",
                    note=(
                        "Patron pico descendente + detencion: "
                        f"pico {peak_text} alturas/s, actual {current_text} "
                        f"alturas/s, postura {posture.label.value}. "
                        "Heuristico; revisar imagen"
                    ),
                )
            )
        self._last_activity = activity.label

        session_duration = (
            max(0.0, timestamp - self._session_started_ts)
            if self._session_active and self._session_started_ts is not None
            else 0.0
        )
        self._stats.events += len(events)
        analysis = FrameAnalysis(
            frame_index=frame_index,
            timestamp=timestamp,
            motion=motion,
            detections=tuple(detections),
            subject_box=subject_box,
            subject_source=subject_source,
            geometry=geometry,
            geometry_stale=geometry_stale,
            activity=activity,
            flow=flow,
            posture=posture,
            session_id=self._session_id,
            session_active=self._session_active,
            session_duration_s=session_duration,
            events=tuple(events),
            hog_ran=hog_ran,
            person_backend=self._person.backend,
        )
        self._logger.record(analysis)
        return analysis

    def close(self) -> None:
        """Libera el buffer de logs. No cierra la fuente de video."""
        self._logger.close()
