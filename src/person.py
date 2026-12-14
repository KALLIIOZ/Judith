"""Deteccion de personas erguidas con HOG + SVM.

Hay dos rutas:
1. Modelo propio ``models/hog_svm.joblib`` entrenado con
   ``training/train_hog_svm.py``. Es la ruta recomendada y funciona igual en
   OpenCV 4 y 5.
2. Detector de personas incluido en OpenCV 4 (``cv2.HOGDescriptor``), usado
   como respaldo automatico si esta disponible. OpenCV 5 ya no lo incluye.

La busqueda se limita a las regiones con movimiento y se hace una piramide de
escalas; despues se aplica NMS para eliminar cajas repetidas.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import joblib
import numpy as np

from config import PersonConfig
from src.domain import BoundingBox, PersonDetection
from src.hog import HOGConfig, HOGFeatureExtractor

logger = logging.getLogger(__name__)


def _nms(
    detections: Sequence[PersonDetection], iou_threshold: float
) -> list[PersonDetection]:
    """Non-Maximum Suppression clasico, de mayor a menor score."""
    kept: list[PersonDetection] = []
    for detection in sorted(
        detections, key=lambda item: item.score, reverse=True
    ):
        if all(
            detection.box.iou(other.box) <= iou_threshold for other in kept
        ):
            kept.append(detection)
    return kept


def _merge_regions(
    regions: Sequence[BoundingBox], frame_width: int, frame_height: int
) -> list[BoundingBox]:
    """Une regiones de busqueda muy solapadas para no repetir trabajo."""
    merged: list[BoundingBox] = []
    for region in sorted(regions, key=lambda box: box.area, reverse=True):
        region = region.clip(frame_width, frame_height)
        if not region.is_valid:
            continue
        replaced = False
        for index, current in enumerate(merged):
            smaller = min(region.area, current.area)
            if smaller > 0 and region.intersection_area(current) / smaller > 0.5:
                x1, y1 = min(region.x, current.x), min(region.y, current.y)
                x2, y2 = max(region.x2, current.x2), max(region.y2, current.y2)
                merged[index] = BoundingBox(x1, y1, x2 - x1, y2 - y1).clip(
                    frame_width, frame_height
                )
                replaced = True
                break
        if not replaced:
            merged.append(region)
    return merged


class PersonDetector:
    """Fachada unica para el detector HOG + SVM propio o el de OpenCV 4."""

    def __init__(self, config: PersonConfig) -> None:
        self._config = config
        self._custom_model = None
        self._custom_extractor: HOGFeatureExtractor | None = None
        self._custom_threshold = 0.0
        self._builtin_hog = None
        self._backend = "none"

        if config.use_custom_model and config.custom_model_path.exists():
            self._load_custom_model()
        if self._backend == "none" and config.allow_opencv_default:
            self._load_opencv_default()

        if self._backend == "none":
            logger.warning(
                "HOG+SVM no disponible. Entrena un modelo con "
                "training/train_hog_svm.py o usa OpenCV 4."
            )

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def available(self) -> bool:
        return self._backend != "none"

    def _load_custom_model(self) -> None:
        try:
            bundle = joblib.load(self._config.custom_model_path)
            if not isinstance(bundle, dict):
                raise ValueError("El archivo no contiene un bundle de modelo")
            model = bundle.get("model")
            if model is None or not hasattr(model, "decision_function"):
                raise ValueError("El modelo no implementa decision_function()")
            hog_config = HOGConfig.from_dict(dict(bundle.get("hog_config", {})))
            window = tuple(bundle.get("window", hog_config.win_size))
            if tuple(hog_config.win_size) != tuple(window):
                raise ValueError("La ventana del bundle no coincide con HOGConfig")

            threshold = (
                float(bundle.get("threshold", 0.0))
                if self._config.custom_score_threshold is None
                else float(self._config.custom_score_threshold)
            )
            self._custom_extractor = HOGFeatureExtractor(hog_config)
            self._custom_model = model
            self._custom_threshold = threshold
            self._backend = "custom-hog-svm"
            logger.info(
                "Modelo HOG+SVM propio cargado desde %s (umbral=%.3f)",
                self._config.custom_model_path,
                threshold,
            )
        except Exception:
            logger.exception(
                "No se pudo cargar el modelo HOG+SVM %s; se intentara el respaldo",
                self._config.custom_model_path,
            )
            self._custom_model = None
            self._custom_extractor = None
            self._backend = "none"

    def _load_opencv_default(self) -> None:
        if not hasattr(cv2, "HOGDescriptor") or not hasattr(
            cv2, "HOGDescriptor_getDefaultPeopleDetector"
        ):
            return
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self._builtin_hog = hog
            self._backend = "opencv-hog-default"
            logger.info("Usando detector HOG+SVM incluido en OpenCV")
        except Exception:
            logger.exception("No se pudo inicializar el HOG de OpenCV")
            self._builtin_hog = None

    def _search_regions(
        self, frame_shape: tuple[int, ...], rois: Sequence[BoundingBox]
    ) -> list[BoundingBox]:
        frame_h, frame_w = frame_shape[:2]
        regions: list[BoundingBox] = []
        for roi in rois:
            if not roi.is_valid:
                continue
            expanded = roi.expand(
                self._config.roi_margin, frame_width=frame_w, frame_height=frame_h
            )
            if expanded.is_valid:
                regions.append(expanded)
        if not regions:
            regions = [BoundingBox(0, 0, frame_w, frame_h)]
        merged = _merge_regions(regions, frame_w, frame_h)
        merged.sort(key=lambda box: box.area, reverse=True)
        return merged[: self._config.max_rois]

    def _detect_custom(
        self, gray: np.ndarray, regions: Sequence[BoundingBox]
    ) -> list[PersonDetection]:
        if self._custom_model is None or self._custom_extractor is None:
            return []
        extractor = self._custom_extractor
        win_w, win_h = extractor.config.win_size
        frame_h, frame_w = gray.shape[:2]
        detections: list[PersonDetection] = []

        for region in regions:
            crop = gray[region.y : region.y2, region.x : region.x2]
            if crop.size == 0:
                continue
            # Si la region es menor que la ventana, se escala hacia arriba.
            scale = max(
                1.0,
                float(win_w) / float(crop.shape[1]),
                float(win_h) / float(crop.shape[0]),
            )
            while scale >= self._config.custom_min_scale - 1e-9:
                new_w = max(1, int(round(crop.shape[1] * scale)))
                new_h = max(1, int(round(crop.shape[0] * scale)))
                if new_w < win_w or new_h < win_h:
                    break
                interpolation = (
                    cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                )
                resized = cv2.resize(
                    crop, (new_w, new_h), interpolation=interpolation
                )
                try:
                    features, positions = extractor.describe_windows(
                        resized, stride_cells=self._config.custom_stride_cells
                    )
                except ValueError:
                    break

                scores = np.asarray(
                    self._custom_model.decision_function(features),
                    dtype=np.float64,
                ).ravel()
                for (px, py), score in zip(positions, scores):
                    if score < self._custom_threshold:
                        continue
                    x = region.x + int(round(px / scale))
                    y = region.y + int(round(py / scale))
                    w = int(round(win_w / scale))
                    h = int(round(win_h / scale))
                    box = BoundingBox(x, y, w, h).clip(frame_w, frame_h)
                    if box.is_valid:
                        detections.append(
                            PersonDetection(
                                box=box,
                                score=float(score),
                                source=self._backend,
                            )
                        )
                scale *= self._config.custom_scale_step

        return detections

    def _detect_opencv_default(
        self, gray: np.ndarray, regions: Sequence[BoundingBox]
    ) -> list[PersonDetection]:
        if self._builtin_hog is None:
            return []
        frame_h, frame_w = gray.shape[:2]
        detections: list[PersonDetection] = []
        pad_w, pad_h = self._config.padding
        min_w = 64 + 2 * pad_w
        min_h = 128 + 2 * pad_h

        for region in regions:
            crop = gray[region.y : region.y2, region.x : region.x2]
            if crop.shape[1] < min_w or crop.shape[0] < min_h:
                continue
            try:
                rects, weights = self._builtin_hog.detectMultiScale(
                    crop,
                    hitThreshold=self._config.hit_threshold,
                    winStride=self._config.win_stride,
                    padding=self._config.padding,
                    scale=self._config.scale_step,
                    finalThreshold=self._config.final_threshold,
                )
            except cv2.error:
                logger.debug("Fallo detectMultiScale en una region", exc_info=True)
                continue
            weights = np.ravel(weights)
            for index, (x, y, w, h) in enumerate(rects):
                score = (
                    float(weights[index]) if index < len(weights) else 0.0
                )
                box = BoundingBox(
                    region.x + int(x),
                    region.y + int(y),
                    int(w),
                    int(h),
                ).clip(frame_w, frame_h)
                if box.is_valid:
                    detections.append(
                        PersonDetection(
                            box=box,
                            score=score,
                            source=self._backend,
                        )
                    )
        return detections

    def detect(
        self, frame: np.ndarray, rois: Sequence[BoundingBox] = ()
    ) -> list[PersonDetection]:
        """Detecta personas erguidas en el frame completo o dentro de ROIs."""
        if frame is None or frame.size == 0 or self._backend == "none":
            return []

        frame_h, frame_w = frame.shape[:2]
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        regions = self._search_regions(frame.shape, rois)

        if self._backend == "custom-hog-svm":
            raw = self._detect_custom(gray, regions)
        elif self._backend == "opencv-hog-default":
            raw = self._detect_opencv_default(gray, regions)
        else:
            raw = []

        min_height = max(
            20, int(round(self._config.min_height_ratio * frame_h))
        )
        filtered = [
            PersonDetection(
                box=detection.box.clip(frame_w, frame_h),
                score=detection.score,
                source=detection.source,
            )
            for detection in raw
            if detection.box.h >= min_height
        ]
        return _nms(filtered, self._config.nms_iou)
