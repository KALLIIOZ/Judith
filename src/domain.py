"""Estructuras de datos compartidas por el pipeline.

Son dataclasses pequenas e inmutables para que cada modulo reciba exactamente
lo que necesita y sea facil probarlas sin abrir una camara.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Caja rectangular en pixeles, con origen en la esquina superior izquierda."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(f"Caja invalida: {self}")

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def is_valid(self) -> bool:
        return self.w > 0 and self.h > 0

    def to_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x2, self.y2)

    def clip(self, frame_width: int, frame_height: int) -> "BoundingBox":
        """Recorta la caja a los limites del frame."""
        x1 = max(0, min(int(self.x), frame_width))
        y1 = max(0, min(int(self.y), frame_height))
        x2 = max(0, min(int(self.x2), frame_width))
        y2 = max(0, min(int(self.y2), frame_height))
        return BoundingBox(x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def expand(
        self,
        margin: float,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> "BoundingBox":
        """Agrega un margen proporcional a ancho/alto y opcionalmente recorta."""
        if margin < 0:
            raise ValueError("El margen no puede ser negativo")
        mx = int(round(self.w * margin))
        my = int(round(self.h * margin))
        out = BoundingBox(self.x - mx, self.y - my, self.w + 2 * mx, self.h + 2 * my)
        if frame_width is not None and frame_height is not None:
            out = out.clip(frame_width, frame_height)
        return out

    def intersection_area(self, other: "BoundingBox") -> int:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        return max(0, x2 - x1) * max(0, y2 - y1)

    def iou(self, other: "BoundingBox") -> float:
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        return float(inter) / float(union) if union > 0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x2 and self.y <= y <= self.y2


@dataclass(frozen=True)
class MotionResult:
    """Resultado de MOG2 en un frame."""

    active: bool
    present: bool
    just_entered: bool
    just_left: bool
    mask: np.ndarray
    boxes: tuple[BoundingBox, ...]
    primary_box: BoundingBox | None
    foreground_area: int
    foreground_ratio: float
    seconds_since_motion: float
    warmup: bool


@dataclass(frozen=True)
class PersonDetection:
    """Deteccion de persona erguida producida por HOG + SVM."""

    box: BoundingBox
    score: float
    source: str


@dataclass(frozen=True)
class SilhouetteGeometry:
    """Geometria calculada sobre la silueta de movimiento de una persona."""

    bbox: BoundingBox
    area: int
    fill_ratio: float
    centroid: tuple[float, float]
    aspect_ratio: float
    torso_angle_deg: float | None
    hu_moments: np.ndarray
    hu_moments_log: np.ndarray
    ellipse_center: tuple[float, float] | None
    ellipse_axes: tuple[float, float] | None
    ellipse_angle_deg: float | None


class Activity(str, Enum):
    """Actividad estimada a partir de las tres senales."""

    ABSENT = "absent"
    UNKNOWN = "unknown"
    STANDING = "standing"
    WALKING = "walking"
    HORIZONTAL = "horizontal"


@dataclass(frozen=True)
class ActivityState:
    """Estado estable de actividad y sus senales de apoyo."""

    label: Activity
    changed: bool
    speed_body_heights_s: float | None
    upright_confirmed: bool
    horizontal_for_s: float
    horizontal_alert: bool
    alert_triggered: bool
    reason: str


@dataclass(frozen=True)
class OpticalFlowResult:
    """Velocidad vertical estimada con flujo optico y patron de caida.

    ``vertical_speed_body_heights_s`` es positivo cuando el movimiento va hacia
    abajo en la imagen. ``fall_pattern`` indica que se observo un pico
    descendente seguido de una detencion; ``alert_triggered`` es verdadero solo
    en el frame en que se emite una nueva alerta (respeta el cooldown).
    """

    method: str
    available: bool
    valid: bool
    points: int
    mean_dx_px: float | None
    mean_dy_px: float | None
    vertical_speed_body_heights_s: float | None
    magnitude_body_heights_s: float | None
    body_length_px: float | None
    downward: bool
    peak_detected: bool
    fall_pattern: bool
    alert_triggered: bool
    peak_vertical_speed: float | None
    seconds_since_peak: float | None
    stopped_after_peak: bool
    reason: str


class Posture(str, Enum):
    """Postura estimada por el clasificador o por la regla de respaldo."""

    UNKNOWN = "unknown"
    STANDING = "standing"
    SITTING = "sitting"
    LYING = "lying"


@dataclass(frozen=True)
class PostureState:
    """Postura estable (suavizada) y prediccion instantanea del modelo."""

    label: Posture
    raw_label: Posture
    confidence: float | None
    changed: bool
    source: str
    reason: str


@dataclass(frozen=True)
class MonitoringEvent:
    """Evento discreto que se escribe en el CSV de eventos."""

    name: str
    note: str


@dataclass(frozen=True)
class FrameAnalysis:
    """Todo lo que el pipeline sabe de un frame, listo para visualizar/loguear."""

    frame_index: int
    timestamp: float
    motion: MotionResult
    detections: tuple[PersonDetection, ...]
    subject_box: BoundingBox | None
    subject_source: str
    geometry: SilhouetteGeometry | None
    geometry_stale: bool
    activity: ActivityState
    flow: OpticalFlowResult
    posture: PostureState
    session_id: int
    session_active: bool
    session_duration_s: float
    events: tuple[MonitoringEvent, ...]
    hog_ran: bool
    person_backend: str
