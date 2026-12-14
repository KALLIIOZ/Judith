"""Geometria de la silueta: Hu, elipse, aspecto, inclinacion y centroide.

La mascara de MOG2 no es una segmentacion perfecta: puede venir partida en
varios contornos. Primero se conservan los contornos relevantes y se rellena la
silueta; despues se calculan descriptores que servirian para un clasificador de
postura/caida en una fase posterior.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from config import GeometryConfig
from src.domain import BoundingBox, SilhouetteGeometry


class GeometryExtractor:
    """Extrae caracteristicas geometricas de la silueta dentro de una caja."""

    def __init__(self, config: GeometryConfig) -> None:
        self._config = config

    def _clean_silhouette(self, crop: np.ndarray) -> np.ndarray | None:
        binary = (crop > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        areas = [cv2.contourArea(contour) for contour in contours]
        largest = max(areas) if areas else 0.0
        if largest <= 0:
            return None

        threshold = max(
            self._config.min_contour_area_px,
            self._config.keep_contour_ratio * largest,
        )
        keep = [contour for contour, area in zip(contours, areas) if area >= threshold]
        if not keep:
            keep = [contours[int(np.argmax(areas))]]

        clean = np.zeros_like(binary)
        cv2.drawContours(clean, keep, -1, 255, thickness=cv2.FILLED)
        return clean

    @staticmethod
    def _torso_angle(clean: np.ndarray, torso_fraction: float) -> float | None:
        """Inclinacion del torso respecto de la vertical, en grados.

        Se hace PCA sobre los pixeles de la parte superior de la silueta. El
        vector principal se orienta hacia abajo para que el angulo sea estable:
        0 grados = erguido; positivo = inclinado hacia la derecha de la imagen.
        """
        height = clean.shape[0]
        torso_height = max(4, int(round(height * torso_fraction)))
        torso = clean[: min(torso_height, height), :]
        points = np.column_stack(np.nonzero(torso))
        if points.shape[0] < 20:
            points = np.column_stack(np.nonzero(clean))
        if points.shape[0] < 20:
            return None

        points = points.astype(np.float64)  # columnas: (y, x)
        centered = points - points.mean(axis=0)
        covariance = centered.T @ centered / max(1, points.shape[0] - 1)
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError:
            return None

        direction = eigenvectors[:, int(np.argmax(eigenvalues))]
        if direction[0] < 0:  # (dy, dx): apuntar siempre hacia abajo
            direction = -direction
        if abs(direction[0]) < 1e-9 and abs(direction[1]) < 1e-9:
            return None
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        # atan2 con dy >= 0 ya queda en [-90, 90].
        return float(angle)

    def extract(
        self, mask: np.ndarray, box: BoundingBox
    ) -> SilhouetteGeometry | None:
        """Calcula la geometria de la silueta contenida en ``box``."""
        if mask is None or mask.size == 0 or not box.is_valid:
            return None
        frame_h, frame_w = mask.shape[:2]
        clipped = box.clip(frame_w, frame_h)
        if not clipped.is_valid:
            return None

        crop = mask[clipped.y : clipped.y2, clipped.x : clipped.x2]
        clean = self._clean_silhouette(crop)
        if clean is None:
            return None

        area = int(cv2.countNonZero(clean))
        if area < self._config.min_area_px:
            return None

        moments = cv2.moments(clean, binaryImage=True)
        if moments["m00"] <= 0:
            return None

        local_cx = moments["m10"] / moments["m00"]
        local_cy = moments["m01"] / moments["m00"]

        x, y, w, h = cv2.boundingRect(clean)
        if w < 3 or h < 3:
            return None
        silhouette_box = BoundingBox(clipped.x + x, clipped.y + y, w, h)
        aspect_ratio = float(w) / float(h)

        torso_angle = self._torso_angle(clean, self._config.torso_fraction)

        hu = cv2.HuMoments(moments).reshape(-1).astype(np.float64)
        # Transformacion logaritmica con signo: los momentos de Hu abarcan
        # ordenes de magnitud muy distintos y asi son utiles como features.
        hu_log = np.where(
            hu != 0.0,
            -np.sign(hu) * np.log10(np.abs(hu) + 1e-30),
            0.0,
        )

        ellipse_center: tuple[float, float] | None = None
        ellipse_axes: tuple[float, float] | None = None
        ellipse_angle: float | None = None
        points = cv2.findNonZero(clean)
        if points is not None and len(points) >= 5:
            # OpenCV 4 devuelve (N, 1, 2) y OpenCV 5 puede devolver (N, 2).
            # fitEllipse espera una matriz de puntos (N, 1, 2) de tipo entero o
            # float32; se normaliza la forma para que funcione en ambas.
            points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            step = max(1, len(points) // self._config.max_ellipse_points)
            # El slice no es contiguo en memoria; OpenCV 5 necesita una copia
            # contigua para interpretar bien la matriz de puntos.
            sampled = np.ascontiguousarray(points[::step]).reshape(-1, 1, 2)
            try:
                (ex, ey), (axis_a, axis_b), angle = cv2.fitEllipse(sampled)
                if axis_a > 0 and axis_b > 0:
                    ellipse_center = (clipped.x + float(ex), clipped.y + float(ey))
                    ellipse_axes = (float(axis_a), float(axis_b))
                    ellipse_angle = float(angle)
            except cv2.error:
                # Siluetas colineales o demasiado raras no admiten elipse.
                pass

        return SilhouetteGeometry(
            bbox=silhouette_box,
            area=area,
            fill_ratio=float(area) / float(max(1, w * h)),
            centroid=(clipped.x + float(local_cx), clipped.y + float(local_cy)),
            aspect_ratio=aspect_ratio,
            torso_angle_deg=torso_angle,
            hu_moments=hu,
            hu_moments_log=hu_log,
            ellipse_center=ellipse_center,
            ellipse_axes=ellipse_axes,
            ellipse_angle_deg=ellipse_angle,
        )
