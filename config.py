"""Configuracion central del monitor.

Todos los umbrales viven aqui para que el resto del codigo no tenga valores
magicos. Los valores estan pensados para una camara fija de interior 640x480 o
1280x720; si cambias de camara, calibra ``MotionConfig`` y ``ActivityConfig``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Raiz del proyecto: se usa para resolver modelos y logs aunque el programa se
# ejecute desde otra carpeta.
PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class MotionConfig:
    """Parametros de MOG2 y de la maquina de estados de presencia."""

    history: int = 500
    var_threshold: float = 16.0
    detect_shadows: bool = True
    # Tasa de aprendizaje fija: con -1 (automatica) OpenCV 5 absorbio un
    # objeto que se movia muy lento en pocos frames. 0.001 deja una constante
    # de tiempo de ~40 s a 25 fps; si aparecen "fantasmas" despues de salir,
    # subir a 0.002-0.005; si una persona quieta desaparece, bajar a 0.0005.
    learning_rate: float = 0.001
    warmup_frames: int = 20
    presence_frames: int = 5
    absence_seconds: float = 2.0
    min_area_ratio: float = 0.004
    min_area_px: int = 500
    kernel_size: int = 5
    merge_gap_px: int = 24
    max_boxes: int = 4


@dataclass(frozen=True)
class PersonConfig:
    """Parametros de HOG + SVM y de la busqueda multiescala."""

    custom_model_path: Path = PROJECT_ROOT / "models" / "hog_svm.joblib"
    use_custom_model: bool = True
    allow_opencv_default: bool = True

    # Se ejecuta HOG cada N frames para no saturar la CPU.
    detect_interval_frames: int = 4
    detection_ttl_s: float = 0.8

    # Detector HOG incluido en OpenCV 4 (no existe en OpenCV 5).
    hit_threshold: float = 0.0
    win_stride: tuple[int, int] = (8, 8)
    padding: tuple[int, int] = (8, 8)
    scale_step: float = 1.05
    final_threshold: float = 2.0

    # Regiones de busqueda: solo alrededor del movimiento confirmado.
    roi_margin: float = 0.25
    max_rois: int = 3
    min_height_ratio: float = 0.08
    nms_iou: float = 0.35

    # Detector propio entrenado con scikit-learn + joblib.
    # Stride de 1 celda (8 px) sigue el estandar de HOG y evita perder
    # personas por una alineacion desafortunada de la ventana.
    custom_stride_cells: int = 1
    custom_scale_step: float = 0.85
    custom_min_scale: float = 0.22
    custom_score_threshold: float | None = None


@dataclass(frozen=True)
class GeometryConfig:
    """Parametros para limpiar la silueta y calcular su geometria."""

    torso_fraction: float = 0.55
    min_area_px: int = 120
    min_contour_area_px: int = 40
    keep_contour_ratio: float = 0.20
    max_ellipse_points: int = 4000


@dataclass(frozen=True)
class ActivityConfig:
    """Umbrales de la fusion movimiento + HOG + geometria."""

    upright_ttl_s: float = 0.9
    geometry_ttl_s: float = 0.9
    exit_timeout_s: float = 2.5
    speed_window_s: float = 1.2
    speed_min_span_s: float = 0.35
    center_smoothing: float = 0.35
    walking_speed_threshold: float = 0.18  # alturas de cuerpo por segundo
    standing_speed_threshold: float = 0.12  # salida de WALKING (histeresis)
    horizontal_aspect_ratio: float = 1.20
    horizontal_tilt_deg: float = 65.0
    confirm_frames: int = 6
    horizontal_alert_s: float = 4.0


@dataclass(frozen=True)
class LoggingConfig:
    """Rutas de salida. ``features_path=None`` desactiva el CSV por frame."""

    events_path: Path | None = PROJECT_ROOT / "logs" / "events.csv"
    features_path: Path | None = None
    flush_every: int = 120


@dataclass(frozen=True)
class AppConfig:
    """Configuracion completa e inmutable de la aplicacion."""

    motion: MotionConfig = field(default_factory=MotionConfig)
    person: PersonConfig = field(default_factory=PersonConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    activity: ActivityConfig = field(default_factory=ActivityConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
