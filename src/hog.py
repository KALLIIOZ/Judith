"""HOG (Histogram of Oriented Gradients) implementado con NumPy/OpenCV.

Se implementa aqui, en lugar de depender de ``cv2.HOGDescriptor``, porque
OpenCV 5 ya no expone el detector HOG historico. Asi el entrenamiento y la
inferencia usan exactamente el mismo descriptor en OpenCV 4 y 5.

Diseno clasico Dalal-Triggs simplificado:
- ventana 64x128 px;
- celdas de 8x8 px con 9 bins de orientacion (0-180 grados);
- bloques de 2x2 celdas con paso de 1 celda;
- normalizacion L2-Hys por bloque;
- vector final de 7*15*36 = 3780 valores.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HOGConfig:
    """Parametros que deben coincidir entre entrenamiento e inferencia."""

    win_size: tuple[int, int] = (64, 128)
    cell_size: int = 8
    block_cells: int = 2
    nbins: int = 9
    gamma_correction: bool = True

    def __post_init__(self) -> None:
        win_w, win_h = self.win_size
        if win_w <= 0 or win_h <= 0:
            raise ValueError("win_size debe ser positivo")
        if self.cell_size <= 0:
            raise ValueError("cell_size debe ser positivo")
        if win_w % self.cell_size or win_h % self.cell_size:
            raise ValueError("win_size debe ser multiplo de cell_size")
        if self.block_cells < 1:
            raise ValueError("block_cells debe ser >= 1")
        if self.nbins <= 0:
            raise ValueError("nbins debe ser positivo")
        win_cells_x = win_w // self.cell_size
        win_cells_y = win_h // self.cell_size
        if win_cells_x < self.block_cells or win_cells_y < self.block_cells:
            raise ValueError("La ventana es mas pequena que un bloque")

    @property
    def window_cells(self) -> tuple[int, int]:
        """Numero de celdas (x, y) de la ventana."""
        return (
            self.win_size[0] // self.cell_size,
            self.win_size[1] // self.cell_size,
        )

    @property
    def block_rows(self) -> int:
        return self.window_cells[1] - self.block_cells + 1

    @property
    def block_cols(self) -> int:
        return self.window_cells[0] - self.block_cells + 1

    @property
    def feature_length(self) -> int:
        return (
            self.block_rows
            * self.block_cols
            * self.block_cells
            * self.block_cells
            * self.nbins
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "win_size": list(self.win_size),
            "cell_size": self.cell_size,
            "block_cells": self.block_cells,
            "nbins": self.nbins,
            "gamma_correction": self.gamma_correction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "HOGConfig":
        return cls(
            win_size=tuple(data.get("win_size", (64, 128))),  # type: ignore[arg-type]
            cell_size=int(data.get("cell_size", 8)),
            block_cells=int(data.get("block_cells", 2)),
            nbins=int(data.get("nbins", 9)),
            gamma_correction=bool(data.get("gamma_correction", True)),
        )


class HOGFeatureExtractor:
    """Calcula HOG para un recorte o para todas las ventanas de una region."""

    def __init__(self, config: HOGConfig | None = None) -> None:
        self.config = config or HOGConfig()
        self._win_w, self._win_h = self.config.win_size
        self._win_cells_x, self._win_cells_y = self.config.window_cells
        self._cell = self.config.cell_size
        self._nbins = self.config.nbins
        self._block_cells = self.config.block_cells

    @property
    def feature_length(self) -> int:
        return self.config.feature_length

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Imagen vacia para HOG")
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.ndim == 3 and image.shape[2] == 1:
            gray = image[:, :, 0]
        else:
            raise ValueError(f"Formato de imagen no soportado: {image.shape}")
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return gray

    def _cell_histograms(self, gray: np.ndarray) -> np.ndarray:
        """Histogramas por celda con interpolacion bilineal de orientacion.

        Se asignan los pixeles a la celda que los contiene (sin interpolacion
        espacial, para mantener el calculo vectorizado) y se reparte la
        magnitud entre los dos bins de orientacion mas cercanos.
        """
        h, w = gray.shape[:2]
        cells_y, cells_x = h // self._cell, w // self._cell
        if cells_y <= 0 or cells_x <= 0:
            raise ValueError("Region demasiado pequena para una celda HOG")

        work = gray[: cells_y * self._cell, : cells_x * self._cell].astype(
            np.float32
        )
        if self.config.gamma_correction:
            # Compresion de gamma suave: reduce el peso de sombras muy oscuras.
            work = np.sqrt(work)

        gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=1)
        magnitude = np.sqrt(gx * gx + gy * gy)

        # Orientacion no firmada: 0-180 grados.
        angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
        oriented = angle * (self._nbins / 180.0)

        lower = np.floor(oriented).astype(np.int32) % self._nbins
        fraction = oriented - np.floor(oriented)
        upper = (lower + 1) % self._nbins

        ys = np.arange(cells_y * self._cell) // self._cell
        xs = np.arange(cells_x * self._cell) // self._cell
        cell_index = (ys[:, None] * cells_x + xs[None, :]).astype(np.int32)
        base = cell_index * self._nbins

        length = cells_y * cells_x * self._nbins
        hist = np.bincount(
            (base + lower).ravel(),
            weights=(magnitude * (1.0 - fraction)).ravel(),
            minlength=length,
        )
        hist += np.bincount(
            (base + upper).ravel(),
            weights=(magnitude * fraction).ravel(),
            minlength=length,
        )
        return hist.reshape(cells_y, cells_x, self._nbins).astype(np.float32)

    def _block_descriptors(self, cell_histograms: np.ndarray) -> np.ndarray:
        """Concatena celdas por bloque y aplica normalizacion L2-Hys."""
        cells_y, cells_x, _ = cell_histograms.shape
        block_cells = self._block_cells
        rows = cells_y - block_cells + 1
        cols = cells_x - block_cells + 1
        if rows <= 0 or cols <= 0:
            raise ValueError("La region no contiene ningun bloque HOG")

        blocks = np.empty(
            (rows, cols, block_cells * block_cells * self._nbins),
            dtype=np.float32,
        )
        for dy in range(block_cells):
            for dx in range(block_cells):
                offset = (dy * block_cells + dx) * self._nbins
                blocks[:, :, offset : offset + self._nbins] = cell_histograms[
                    dy : dy + rows, dx : dx + cols, :
                ]

        # L2-Hys: normalizar, recortar valores altos y volver a normalizar.
        norm = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + 1e-6)
        blocks = np.clip(blocks / norm, 0.0, 0.2)
        norm = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + 1e-6)
        blocks /= norm
        return blocks

    def describe(self, image: np.ndarray) -> np.ndarray:
        """Devuelve el descriptor 1D de una imagen recortada de persona."""
        gray = self._to_gray(image)
        if gray.shape[:2] != (self._win_h, self._win_w):
            interpolation = (
                cv2.INTER_AREA
                if gray.shape[0] > self._win_h or gray.shape[1] > self._win_w
                else cv2.INTER_LINEAR
            )
            gray = cv2.resize(
                gray, (self._win_w, self._win_h), interpolation=interpolation
            )

        cell_histograms = self._cell_histograms(gray)
        blocks = self._block_descriptors(cell_histograms)

        expected = (self.config.block_rows, self.config.block_cols)
        if blocks.shape[:2] != expected:
            raise RuntimeError(
                f"Geometria HOG inesperada: {blocks.shape[:2]} != {expected}"
            )
        return np.ascontiguousarray(blocks.reshape(-1), dtype=np.float32)

    def describe_windows(
        self, image: np.ndarray, stride_cells: int = 2
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Calcula descriptores para todas las ventanas de una region.

        Retorna ``(features, posiciones)`` donde cada posicion es la esquina
        superior izquierda de la ventana en pixeles de la imagen de entrada.
        Los bloques se calculan una sola vez por region y luego se reutilizan,
        lo que hace viable la busqueda multiescala en Python.
        """
        if stride_cells < 1:
            raise ValueError("stride_cells debe ser >= 1")
        gray = self._to_gray(image)
        cells_y, cells_x = gray.shape[0] // self._cell, gray.shape[1] // self._cell
        if cells_y < self._win_cells_y or cells_x < self._win_cells_x:
            raise ValueError("La region es mas pequena que la ventana HOG")

        cell_histograms = self._cell_histograms(gray)
        blocks = self._block_descriptors(cell_histograms)

        max_cy = cells_y - self._win_cells_y
        max_cx = cells_x - self._win_cells_x
        pos_y = list(range(0, max_cy + 1, stride_cells))
        pos_x = list(range(0, max_cx + 1, stride_cells))
        if pos_y[-1] != max_cy:
            pos_y.append(max_cy)
        if pos_x[-1] != max_cx:
            pos_x.append(max_cx)

        n_windows = len(pos_y) * len(pos_x)
        features = np.empty((n_windows, self.feature_length), dtype=np.float32)
        positions: list[tuple[int, int]] = []
        index = 0
        block_rows = self.config.block_rows
        block_cols = self.config.block_cols
        for cy in pos_y:
            for cx in pos_x:
                features[index] = blocks[
                    cy : cy + block_rows, cx : cx + block_cols
                ].reshape(-1)
                positions.append((cx * self._cell, cy * self._cell))
                index += 1
        return features, positions
