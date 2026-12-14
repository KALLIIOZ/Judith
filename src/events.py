"""Registro de eventos y features en CSV mediante pandas.

- ``events.csv``: una fila por evento (entrada, salida, cambio de actividad,
  cambio de postura, alerta horizontal o patron de caida). Es el archivo
  pensado para revisar el dia.
- ``features.csv``: opcional, una fila por frame. Incluye geometria, flujo
  optico y la prediccion de postura; sirve como base para etiquetar y entrenar
  el clasificador de postura.

Se usa ``utf-8-sig`` para que Excel en Windows abra los acentos correctamente.
Si un CSV existente tiene un esquema anterior, se renombra antes de escribir
para no mezclar columnas.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import LoggingConfig
from src.domain import FrameAnalysis

logger = logging.getLogger(__name__)

FRAME_COLUMNS: list[str] = [
    "logged_at",
    "video_time_s",
    "frame_index",
    "record_type",
    "event",
    "note",
    "activity",
    "activity_reason",
    "session_active",
    "session_duration_s",
    "person_detected",
    "detection_score",
    "hog_backend",
    "hog_ran",
    "subject_source",
    "geometry_stale",
    "motion_active",
    "motion_present",
    "foreground_area",
    "x",
    "y",
    "w",
    "h",
    "aspect_ratio",
    "torso_angle_deg",
    "centroid_x",
    "centroid_y",
    "ellipse_center_x",
    "ellipse_center_y",
    "ellipse_axis_a",
    "ellipse_axis_b",
    "ellipse_angle_deg",
    "silhouette_area",
    "fill_ratio",
    "speed_body_heights_s",
    "horizontal_for_s",
    "horizontal_alert",
    "hu_1",
    "hu_2",
    "hu_3",
    "hu_4",
    "hu_5",
    "hu_6",
    "hu_7",
    "session_id",
    "frame_width",
    "frame_height",
    "flow_method",
    "flow_valid",
    "flow_points",
    "flow_dx_px",
    "flow_dy_px",
    "flow_vertical_body_heights_s",
    "flow_magnitude_body_heights_s",
    "flow_downward",
    "flow_peak_body_heights_s",
    "flow_seconds_since_peak",
    "flow_stopped_after_peak",
    "flow_fall_pattern",
    "fall_alert",
    "posture_prediction",
    "posture_raw_prediction",
    "posture_confidence",
    "posture_source",
    "posture_changed",
]


def _rounded(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


class AnalysisLogger:
    """Escribe eventos y features sin bloquear el pipeline si falla el disco."""

    def __init__(self, config: LoggingConfig) -> None:
        self._config = config
        self._events_path = Path(config.events_path) if config.events_path else None
        self._features_path = (
            Path(config.features_path) if config.features_path else None
        )
        self._feature_buffer: list[dict[str, Any]] = []
        self._event_rows = 0
        self._feature_rows = 0
        self._disabled = False
        self._error_logged = False
        self._schema_checked: set[Path] = set()

    @property
    def event_count(self) -> int:
        return self._event_rows

    @property
    def feature_count(self) -> int:
        return self._feature_rows

    def _base_row(
        self,
        analysis: FrameAnalysis,
        logged_at: str,
        record_type: str,
        event: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        geometry = analysis.geometry
        subject = analysis.subject_box
        box = geometry.bbox if geometry is not None else subject
        best_score = (
            max(detection.score for detection in analysis.detections)
            if analysis.detections
            else None
        )

        row: dict[str, Any] = {
            "logged_at": logged_at,
            "video_time_s": round(analysis.timestamp, 3),
            "frame_index": analysis.frame_index,
            "record_type": record_type,
            "event": event,
            "note": note,
            "activity": analysis.activity.label.value,
            "activity_reason": analysis.activity.reason,
            "session_active": int(analysis.session_active),
            "session_duration_s": _rounded(analysis.session_duration_s, 2),
            "person_detected": int(bool(analysis.detections)),
            "detection_score": _rounded(best_score),
            "hog_backend": analysis.person_backend,
            "hog_ran": int(analysis.hog_ran),
            "subject_source": analysis.subject_source,
            "geometry_stale": int(analysis.geometry_stale),
            "motion_active": int(analysis.motion.active),
            "motion_present": int(analysis.motion.present),
            "foreground_area": analysis.motion.foreground_area,
            "x": box.x if box is not None else None,
            "y": box.y if box is not None else None,
            "w": box.w if box is not None else None,
            "h": box.h if box is not None else None,
            "aspect_ratio": _rounded(
                geometry.aspect_ratio if geometry else None
            ),
            "torso_angle_deg": _rounded(
                geometry.torso_angle_deg if geometry else None
            ),
            "centroid_x": _rounded(geometry.centroid[0] if geometry else None),
            "centroid_y": _rounded(geometry.centroid[1] if geometry else None),
            "ellipse_center_x": _rounded(
                geometry.ellipse_center[0] if geometry and geometry.ellipse_center else None
            ),
            "ellipse_center_y": _rounded(
                geometry.ellipse_center[1] if geometry and geometry.ellipse_center else None
            ),
            "ellipse_axis_a": _rounded(
                geometry.ellipse_axes[0] if geometry and geometry.ellipse_axes else None
            ),
            "ellipse_axis_b": _rounded(
                geometry.ellipse_axes[1] if geometry and geometry.ellipse_axes else None
            ),
            "ellipse_angle_deg": _rounded(
                geometry.ellipse_angle_deg if geometry else None
            ),
            "silhouette_area": geometry.area if geometry else None,
            "fill_ratio": _rounded(geometry.fill_ratio if geometry else None),
            "speed_body_heights_s": _rounded(
                analysis.activity.speed_body_heights_s
            ),
            "horizontal_for_s": _rounded(
                analysis.activity.horizontal_for_s, 2
            ),
            "horizontal_alert": int(analysis.activity.horizontal_alert),
            "session_id": analysis.session_id,
            "frame_width": int(analysis.motion.mask.shape[1]),
            "frame_height": int(analysis.motion.mask.shape[0]),
            "flow_method": analysis.flow.method,
            "flow_valid": int(analysis.flow.valid),
            "flow_points": int(analysis.flow.points),
            "flow_dx_px": _rounded(analysis.flow.mean_dx_px),
            "flow_dy_px": _rounded(analysis.flow.mean_dy_px),
            "flow_vertical_body_heights_s": _rounded(
                analysis.flow.vertical_speed_body_heights_s
            ),
            "flow_magnitude_body_heights_s": _rounded(
                analysis.flow.magnitude_body_heights_s
            ),
            "flow_downward": int(analysis.flow.downward),
            "flow_peak_body_heights_s": _rounded(
                analysis.flow.peak_vertical_speed
            ),
            "flow_seconds_since_peak": _rounded(
                analysis.flow.seconds_since_peak, 2
            ),
            "flow_stopped_after_peak": int(analysis.flow.stopped_after_peak),
            "flow_fall_pattern": int(analysis.flow.fall_pattern),
            "fall_alert": int(analysis.flow.alert_triggered),
            "posture_prediction": analysis.posture.label.value,
            "posture_raw_prediction": analysis.posture.raw_label.value,
            "posture_confidence": _rounded(analysis.posture.confidence),
            "posture_source": analysis.posture.source,
            "posture_changed": int(analysis.posture.changed),
        }

        hu_log = geometry.hu_moments_log if geometry is not None else None
        for index in range(7):
            row[f"hu_{index + 1}"] = (
                _rounded(hu_log[index]) if hu_log is not None else None
            )
        return row

    def _prepare_path(self, path: Path) -> bool:
        """Valida el esquema una vez; rota un CSV viejo en lugar de corromperlo."""
        if path in self._schema_checked:
            return True
        self._schema_checked.add(path)
        if not path.exists() or path.stat().st_size == 0:
            return True
        try:
            header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
            existing = [str(column) for column in header.columns]
            if existing == FRAME_COLUMNS:
                return True
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = path.with_name(f"{path.stem}.legacy-{stamp}{path.suffix}")
            path.rename(backup)
            logger.warning(
                "El CSV %s tenia un esquema anterior; se conservo en %s y se "
                "creara uno nuevo.",
                path,
                backup,
            )
            return True
        except Exception:
            logger.exception(
                "No se pudo validar el esquema del CSV %s; no se escribira para "
                "evitar mezclar columnas.",
                path,
            )
            return False

    def _append_rows(
        self, rows: list[dict[str, Any]], path: Path, label: str
    ) -> bool:
        if self._disabled or not rows:
            return False
        if not self._prepare_path(path):
            self._disabled = True
            return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            has_content = path.exists() and path.stat().st_size > 0
            pd.DataFrame(rows, columns=FRAME_COLUMNS).to_csv(
                path,
                mode="a",
                header=not has_content,
                index=False,
                encoding="utf-8-sig",
            )
            return True
        except Exception:
            if not self._error_logged:
                logger.exception("No se pudo escribir el CSV de %s en %s", label, path)
                self._error_logged = True
            self._disabled = True
            return False

    def record(self, analysis: FrameAnalysis) -> None:
        """Registra los eventos del frame y, si esta activo, sus features."""
        logged_at = datetime.now().astimezone().isoformat(timespec="milliseconds")

        if self._events_path is not None and analysis.events:
            rows = [
                self._base_row(
                    analysis,
                    logged_at,
                    record_type="event",
                    event=event.name,
                    note=event.note,
                )
                for event in analysis.events
            ]
            if self._append_rows(rows, self._events_path, "eventos"):
                self._event_rows += len(rows)

        if self._features_path is not None:
            self._feature_buffer.append(
                self._base_row(analysis, logged_at, record_type="frame")
            )
            if len(self._feature_buffer) >= max(1, self._config.flush_every):
                self.flush()

    def flush(self) -> None:
        if not self._feature_buffer or self._features_path is None:
            return
        rows = self._feature_buffer
        self._feature_buffer = []
        if self._append_rows(rows, self._features_path, "features"):
            self._feature_rows += len(rows)

    def close(self) -> None:
        self.flush()
