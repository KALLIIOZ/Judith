"""Deteccion de movimiento y presencia con MOG2.

MOG2 modela el fondo pixel a pixel. La mascara resultante se limpia con
morfologia, se filtran sombras y se agrupan blobs cercanos. La presencia no se
dispara con un solo frame: exige varios frames activos y solo se pierde tras
un tiempo sin movimiento, lo que evita parpadeos por ruido.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from config import MotionConfig
from src.domain import BoundingBox, MotionResult


def _boxes_are_near(a: BoundingBox, b: BoundingBox, gap: int) -> bool:
    """True si dos cajas se tocan o estan separadas por menos de ``gap`` px."""
    return not (
        a.x - gap >= b.x2
        or b.x - gap >= a.x2
        or a.y - gap >= b.y2
        or b.y - gap >= a.y2
    )


def _merge_nearby_boxes(
    boxes: Sequence[BoundingBox], gap: int, frame_width: int, frame_height: int
) -> list[BoundingBox]:
    """Une blobs fragmentados (torso, piernas, brazos) en una sola region.

    Un mismo cuerpo puede generar varios contornos por sombras o por ropa con
    poco contraste. Para buscar personas conviene una region que los englobe.
    """
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if not _boxes_are_near(merged[i], merged[j], gap):
                    continue
                a, b = merged[i], merged[j]
                x1, y1 = min(a.x, b.x), min(a.y, b.y)
                x2, y2 = max(a.x2, b.x2), max(a.y2, b.y2)
                merged[i] = BoundingBox(x1, y1, x2 - x1, y2 - y1).clip(
                    frame_width, frame_height
                )
                del merged[j]
                changed = True
                break
            if changed:
                break
    return merged


class MotionDetector:
    """Envoltorio con estado alrededor de ``cv2.createBackgroundSubtractorMOG2``."""

    def __init__(self, config: MotionConfig) -> None:
        self._config = config
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.kernel_size, config.kernel_size)
        )
        self._background: cv2.BackgroundSubtractor | None = None
        self._frames_seen = 0
        self._present = False
        self._active_streak = 0
        self._last_motion_ts: float | None = None
        self._reset_background()

    def _reset_background(self) -> None:
        self._background = cv2.createBackgroundSubtractorMOG2(
            history=self._config.history,
            varThreshold=self._config.var_threshold,
            detectShadows=self._config.detect_shadows,
        )

    def reset(self) -> None:
        """Reinicia el modelo de fondo (util si cambia la iluminacion/escena)."""
        self._frames_seen = 0
        self._present = False
        self._active_streak = 0
        self._last_motion_ts = None
        self._reset_background()

    def update(self, frame: np.ndarray, timestamp: float) -> MotionResult:
        """Procesa un frame BGR y devuelve movimiento/presencia.

        ``timestamp`` debe ser el tiempo del video (segundos), no el tiempo de
        procesamiento: asi los umbrales funcionan igual en vivo y en archivos.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Frame vacio en MotionDetector")

        frame_h, frame_w = frame.shape[:2]
        frame_area = max(1, frame_h * frame_w)
        self._frames_seen += 1

        assert self._background is not None
        foreground = self._background.apply(frame, learningRate=self._config.learning_rate)

        # MOG2 marca las sombras con 127 cuando detect_shadows=True.
        foreground[foreground == 127] = 0
        _, mask = cv2.threshold(foreground, 200, 255, cv2.THRESH_BINARY)

        # Abrir elimina ruido aislado; cerrar y dilatar unen partes de la persona.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)
        mask = cv2.dilate(mask, self._kernel, iterations=1)

        foreground_area = int(cv2.countNonZero(mask))
        min_area = max(
            self._config.min_area_px,
            int(round(self._config.min_area_ratio * frame_area)),
        )
        min_contour_area = max(30.0, min_area * 0.20)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes: list[BoundingBox] = []
        for contour in contours:
            if cv2.contourArea(contour) < min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            raw_boxes.append(BoundingBox(x, y, w, h))

        merged_boxes = _merge_nearby_boxes(
            raw_boxes,
            self._config.merge_gap_px,
            frame_w,
            frame_h,
        )
        merged_boxes.sort(key=lambda box: box.area, reverse=True)
        boxes = tuple(merged_boxes[: self._config.max_boxes])
        primary_box = boxes[0] if boxes else None
        active = foreground_area >= min_area

        seconds_since_motion = (
            math.inf
            if self._last_motion_ts is None
            else max(0.0, timestamp - self._last_motion_ts)
        )

        warmup = self._frames_seen <= self._config.warmup_frames
        just_entered = False
        just_left = False

        if warmup:
            # Durante el calentamiento MOG2 aprende el fondo, pero no se reporta
            # presencia para no generar una falsa entrada al arrancar.
            self._active_streak = 0
            self._present = False
        else:
            if active:
                self._last_motion_ts = timestamp
                self._active_streak += 1
                if (
                    not self._present
                    and self._active_streak >= self._config.presence_frames
                ):
                    self._present = True
                    just_entered = True
            else:
                self._active_streak = 0
                if (
                    self._present
                    and self._last_motion_ts is not None
                    and timestamp - self._last_motion_ts >= self._config.absence_seconds
                ):
                    self._present = False
                    just_left = True

        return MotionResult(
            active=active,
            present=self._present,
            just_entered=just_entered,
            just_left=just_left,
            mask=mask,
            boxes=boxes,
            primary_box=primary_box,
            foreground_area=foreground_area,
            foreground_ratio=float(foreground_area) / float(frame_area),
            seconds_since_motion=seconds_since_motion,
            warmup=warmup,
        )
