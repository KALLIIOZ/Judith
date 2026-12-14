"""Clasificador de postura a partir de geometria, velocidad y flujo.

El modelo se entrena aparte con ``training/train_posture_classifier.py`` y se
guarda como un bundle ``joblib`` que incluye el esquema de caracteristicas. La
inferencia valida ese esquema para no mezclar modelos viejos con features
nuevas.

Clases entrenables:

- ``standing``: de pie o caminando.
- ``sitting``: sentada.
- ``lying``: acostada o en el suelo.

La postura no es lo mismo que una caida: la caida se estima con el patron de
flujo optico. Si no hay modelo, se usa una regla geometrica conservadora
(silueta ancha -> acostada; HOG reciente -> de pie). Es una heuristica, no un
diagnostico.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import PostureConfig
from src.domain import (
    OpticalFlowResult,
    Posture,
    PostureState,
    SilhouetteGeometry,
)

logger = logging.getLogger(__name__)

POSTURE_FEATURE_SCHEMA_VERSION = 1
POSTURE_FEATURE_NAMES: tuple[str, ...] = (
    "aspect_ratio",
    "log_aspect_ratio",
    "torso_upright_cos",
    "abs_torso_tilt_deg",
    "torso_missing",
    "fill_ratio",
    "ellipse_axis_ratio",
    "ellipse_missing",
    "body_height_ratio",
    "body_width_ratio",
    "speed_body_heights_s",
    "flow_vertical_body_heights_s",
    "flow_magnitude_body_heights_s",
    "flow_missing",
    "hu_1",
    "hu_2",
    "hu_3",
    "hu_4",
    "hu_5",
    "hu_6",
    "hu_7",
)
POSTURE_CLASSES: tuple[Posture, ...] = (
    Posture.STANDING,
    Posture.SITTING,
    Posture.LYING,
)

_POSTURE_TEXT_ES = {
    Posture.UNKNOWN: "no determinada",
    Posture.STANDING: "de pie",
    Posture.SITTING: "sentada",
    Posture.LYING: "acostada",
}

_LABEL_ALIASES = {
    "standing": Posture.STANDING,
    "stand": Posture.STANDING,
    "upright": Posture.STANDING,
    "de_pie": Posture.STANDING,
    "depie": Posture.STANDING,
    "parado": Posture.STANDING,
    "parada": Posture.STANDING,
    "erguido": Posture.STANDING,
    "erguida": Posture.STANDING,
    "sitting": Posture.SITTING,
    "sit": Posture.SITTING,
    "sentado": Posture.SITTING,
    "sentada": Posture.SITTING,
    "lying": Posture.LYING,
    "lie": Posture.LYING,
    "acostado": Posture.LYING,
    "acostada": Posture.LYING,
    "tumbado": Posture.LYING,
    "tumbada": Posture.LYING,
    "horizontal": Posture.LYING,
    "caido": Posture.LYING,
    "caida": Posture.LYING,
    "fallen": Posture.LYING,
}


def _finite(value: Any, default: float | None = None) -> float | None:
    """Convierte a float finito; acepta NaN/None de pandas."""
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def normalize_posture_label(value: Any) -> Posture | None:
    """Normaliza etiquetas en ingles/espanol; devuelve None si no es valida."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"", "nan", "none", "null", "unknown", "no_confirmada", "no_confirmado"}:
        return None
    return _LABEL_ALIASES.get(text)


def _assemble_feature_vector(
    *,
    aspect_ratio: float | None,
    torso_angle_deg: float | None,
    fill_ratio: float | None,
    ellipse_axis_a: float | None,
    ellipse_axis_b: float | None,
    body_width: float | None,
    body_height: float | None,
    frame_width: float | None,
    frame_height: float | None,
    speed: float | None,
    flow_vertical: float | None,
    flow_magnitude: float | None,
    hu_log: tuple[float | None, ...] | None,
) -> np.ndarray | None:
    """Construye el vector en el orden exacto de ``POSTURE_FEATURE_NAMES``."""
    aspect = _finite(aspect_ratio)
    if aspect is None or aspect <= 0.0:
        return None

    torso = _finite(torso_angle_deg)
    torso_missing = 1.0 if torso is None else 0.0
    torso_radians = math.radians(0.0 if torso is None else torso)
    torso_cos = math.cos(torso_radians)
    abs_tilt = 90.0 if torso is None else abs(torso)

    fill = _finite(fill_ratio, 0.0) or 0.0
    axis_a = _finite(ellipse_axis_a)
    axis_b = _finite(ellipse_axis_b)
    if axis_a is not None and axis_b is not None and max(axis_a, axis_b) > 0.0:
        ellipse_ratio = min(axis_a, axis_b) / max(axis_a, axis_b)
        ellipse_missing = 0.0
    else:
        ellipse_ratio = 0.0
        ellipse_missing = 1.0

    width = _finite(body_width, 0.0) or 0.0
    height = _finite(body_height, 0.0) or 0.0
    frame_w = _finite(frame_width, 0.0) or 0.0
    frame_h = _finite(frame_height, 0.0) or 0.0
    body_height_ratio = height / frame_h if frame_h > 0.0 else 0.0
    body_width_ratio = width / frame_w if frame_w > 0.0 else 0.0

    speed_value = _finite(speed, 0.0) or 0.0
    flow_v = _finite(flow_vertical)
    flow_mag = _finite(flow_magnitude)
    flow_missing = 1.0 if flow_v is None and flow_mag is None else 0.0

    hu_values: list[float] = []
    for index in range(7):
        value = None if hu_log is None or index >= len(hu_log) else hu_log[index]
        hu_values.append(_finite(value, 0.0) or 0.0)

    values = np.asarray(
        [
            aspect,
            math.log(max(aspect, 1e-3)),
            torso_cos,
            abs_tilt,
            torso_missing,
            fill,
            ellipse_ratio,
            ellipse_missing,
            body_height_ratio,
            body_width_ratio,
            speed_value,
            flow_v if flow_v is not None else 0.0,
            flow_mag if flow_mag is not None else 0.0,
            flow_missing,
            *hu_values,
        ],
        dtype=np.float64,
    )
    if values.shape[0] != len(POSTURE_FEATURE_NAMES):
        raise ValueError("El vector de postura no coincide con el esquema")
    return values


def posture_features(
    geometry: SilhouetteGeometry | None,
    speed: float | None,
    flow: OpticalFlowResult | None,
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    """Vector de features para inferencia, a partir de las senales del frame."""
    if geometry is None:
        return None
    ellipse_a = geometry.ellipse_axes[0] if geometry.ellipse_axes else None
    ellipse_b = geometry.ellipse_axes[1] if geometry.ellipse_axes else None
    flow_vertical = (
        flow.vertical_speed_body_heights_s
        if flow is not None and flow.valid
        else None
    )
    flow_magnitude = (
        flow.magnitude_body_heights_s
        if flow is not None and flow.valid
        else None
    )
    return _assemble_feature_vector(
        aspect_ratio=geometry.aspect_ratio,
        torso_angle_deg=geometry.torso_angle_deg,
        fill_ratio=geometry.fill_ratio,
        ellipse_axis_a=ellipse_a,
        ellipse_axis_b=ellipse_b,
        body_width=float(geometry.bbox.w),
        body_height=float(geometry.bbox.h),
        frame_width=float(frame_width),
        frame_height=float(frame_height),
        speed=speed,
        flow_vertical=flow_vertical,
        flow_magnitude=flow_magnitude,
        hu_log=tuple(float(value) for value in geometry.hu_moments_log),
    )


def posture_features_from_row(row: Mapping[str, Any]) -> np.ndarray | None:
    """Reconstruye el vector desde una fila de ``features.csv``.

    Se usa en entrenamiento para que las features sean exactamente las mismas
    que calcula la inferencia. Las columnas de flujo y dimensiones del frame
    pueden faltar en CSV antiguos; en ese caso se marcan como ausentes.
    """
    hu_log = tuple(_finite(row.get(f"hu_{index}")) for index in range(1, 8))
    return _assemble_feature_vector(
        aspect_ratio=_finite(row.get("aspect_ratio")),
        torso_angle_deg=_finite(row.get("torso_angle_deg")),
        fill_ratio=_finite(row.get("fill_ratio")),
        ellipse_axis_a=_finite(row.get("ellipse_axis_a")),
        ellipse_axis_b=_finite(row.get("ellipse_axis_b")),
        body_width=_finite(row.get("w")),
        body_height=_finite(row.get("h")),
        frame_width=_finite(row.get("frame_width")),
        frame_height=_finite(row.get("frame_height")),
        speed=_finite(row.get("speed_body_heights_s")),
        flow_vertical=_finite(row.get("flow_vertical_body_heights_s")),
        flow_magnitude=_finite(row.get("flow_magnitude_body_heights_s")),
        hu_log=hu_log,
    )


class PostureClassifier:
    """Carga el modelo (si existe), predice y suaviza el cambio de postura."""

    def __init__(self, config: PostureConfig) -> None:
        self._config = config
        self._model = None
        self._model_type = "none"
        self._classes: tuple[Posture, ...] = ()
        self._synthetic_demo = False
        self._backend = "heuristic"

        if config.use_custom_model and config.custom_model_path.exists():
            self._load_model(config.custom_model_path)
        elif config.use_custom_model:
            logger.warning(
                "No existe el modelo de postura %s. Se usara la regla "
                "geometrica de respaldo; entrena con "
                "training/train_posture_classifier.py.",
                config.custom_model_path,
            )
        else:
            logger.info("Modelo de postura desactivado; se usara la heuristica.")

        self._label = Posture.UNKNOWN
        self._label_confidence: float | None = None
        self._candidate: Posture | None = None
        self._candidate_frames = 0

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def synthetic_demo(self) -> bool:
        return self._synthetic_demo

    def _load_model(self, path: Path) -> None:
        try:
            bundle = joblib.load(path)
            if not isinstance(bundle, dict):
                raise ValueError("El archivo no contiene un bundle de modelo")
            if bundle.get("kind") != "posture_classifier":
                raise ValueError("El bundle no es un clasificador de postura")
            if int(bundle.get("feature_schema_version", -1)) != (
                POSTURE_FEATURE_SCHEMA_VERSION
            ):
                raise ValueError(
                    "La version del esquema de features no coincide; reentrena"
                )
            names = tuple(str(name) for name in bundle.get("feature_names", ()))
            if names != POSTURE_FEATURE_NAMES:
                raise ValueError(
                    "Las features del modelo no coinciden con POSTURE_FEATURE_NAMES"
                )
            model = bundle.get("model")
            if model is None or not hasattr(model, "predict_proba"):
                raise ValueError("El modelo no implementa predict_proba()")

            classes: list[Posture] = []
            for value in getattr(model, "classes_", ()):
                label = normalize_posture_label(value)
                if label is not None and label not in classes:
                    classes.append(label)
            if len(classes) < 2:
                raise ValueError("El modelo no tiene clases de postura validas")

            model_type = str(bundle.get("model_type", "svm")).lower()
            if model_type not in {"svm", "random_forest"}:
                model_type = "svm"
            self._model = model
            self._model_type = model_type
            self._classes = tuple(classes)
            self._synthetic_demo = bool(bundle.get("synthetic_demo", False))
            self._backend = f"custom-{model_type}"
            logger.info(
                "Modelo de postura cargado desde %s (%s, clases=%s%s)",
                path,
                self._backend,
                [label.value for label in classes],
                ", demo sintetico" if self._synthetic_demo else "",
            )
            if self._synthetic_demo:
                logger.warning(
                    "El modelo de postura es un DEMO sintetico; no lo uses para "
                    "decisiones reales. Entrena con datos etiquetados de la "
                    "habitacion."
                )
        except Exception:
            logger.exception(
                "No se pudo cargar el modelo de postura %s; se usara la heuristica.",
                path,
            )
            self._model = None
            self._model_type = "none"
            self._classes = ()
            self._synthetic_demo = False
            self._backend = "heuristic"

    def _predict_with_model(
        self, features: np.ndarray
    ) -> tuple[Posture, float | None, str]:
        assert self._model is not None
        try:
            probabilities = np.asarray(
                self._model.predict_proba(features.reshape(1, -1)),
                dtype=np.float64,
            ).reshape(-1)
        except Exception:
            logger.exception("Fallo predict_proba del modelo de postura")
            return Posture.UNKNOWN, None, "Fallo la inferencia del modelo"

        model_classes = list(getattr(self._model, "classes_", ()))
        if probabilities.size == 0 or probabilities.size != len(model_classes):
            return Posture.UNKNOWN, None, "Salida invalida del modelo de postura"

        best = int(np.argmax(probabilities))
        confidence = float(probabilities[best])
        predicted = normalize_posture_label(model_classes[best])
        if predicted is None:
            return Posture.UNKNOWN, confidence, "Clase desconocida del modelo"

        if confidence < self._config.min_confidence:
            return (
                Posture.UNKNOWN,
                confidence,
                (
                    f"Confianza insuficiente para "
                    f"{_POSTURE_TEXT_ES[predicted]} ({confidence:.2f} < "
                    f"{self._config.min_confidence:.2f})"
                ),
            )
        return (
            predicted,
            confidence,
            f"Modelo {self._model_type} ({confidence:.2f})",
        )

    def _heuristic(
        self,
        geometry: SilhouetteGeometry | None,
        upright_confirmed: bool,
    ) -> tuple[Posture, float | None, str]:
        """Regla de respaldo cuando no hay modelo entrenado."""
        if geometry is not None:
            lying = geometry.aspect_ratio >= self._config.lying_aspect_ratio
            if (
                not lying
                and geometry.aspect_ratio >= 1.0
                and geometry.torso_angle_deg is not None
                and abs(geometry.torso_angle_deg) >= self._config.lying_tilt_deg
            ):
                lying = True
            if lying:
                return (
                    Posture.LYING,
                    None,
                    "Heuristica: silueta ancha/inclinada compatible con acostada",
                )
        if upright_confirmed:
            return Posture.STANDING, None, "Heuristica: HOG confirma persona erguida"
        return (
            Posture.UNKNOWN,
            None,
            "Heuristica sin evidencia suficiente; entrena un modelo de postura",
        )

    def reset(self) -> None:
        self._label = Posture.UNKNOWN
        self._label_confidence = None
        self._candidate = None
        self._candidate_frames = 0

    def update(
        self,
        timestamp: float,
        session_active: bool,
        geometry: SilhouetteGeometry | None,
        geometry_fresh: bool,
        speed: float | None,
        flow: OpticalFlowResult | None,
        upright_confirmed: bool,
        frame_width: int,
        frame_height: int,
    ) -> PostureState:
        """Predice la postura instantanea y devuelve la etiqueta estabilizada."""
        del timestamp, geometry_fresh  # se conservan en la firma por simetria
        if not session_active:
            changed = self._label != Posture.UNKNOWN
            self.reset()
            return PostureState(
                label=Posture.UNKNOWN,
                raw_label=Posture.UNKNOWN,
                confidence=None,
                changed=changed,
                source=self._backend,
                reason="Sin presencia en la escena",
            )

        features = posture_features(geometry, speed, flow, frame_width, frame_height)
        if features is None:
            instant = Posture.UNKNOWN
            confidence = None
            reason = "Sin geometria suficiente para clasificar la postura"
        elif self._model is not None:
            instant, confidence, reason = self._predict_with_model(features)
        else:
            instant, confidence, reason = self._heuristic(geometry, upright_confirmed)

        changed = False
        if instant == self._label:
            self._candidate = None
            self._candidate_frames = 0
            if confidence is not None:
                self._label_confidence = confidence
        else:
            if instant == self._candidate:
                self._candidate_frames += 1
            else:
                self._candidate = instant
                self._candidate_frames = 1
            if self._candidate_frames >= max(1, self._config.confirm_frames):
                self._label = instant
                self._label_confidence = confidence
                self._candidate = None
                self._candidate_frames = 0
                changed = True

        display_confidence = (
            confidence if instant == self._label else self._label_confidence
        )
        return PostureState(
            label=self._label,
            raw_label=instant,
            confidence=display_confidence,
            changed=changed,
            source=self._backend,
            reason=reason,
        )
