"""Fuente de video y escritor de video anotado."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


class VideoSource:
    """Camara, archivo o URL con timestamps adecuados para cada caso."""

    def __init__(
        self,
        source: str | int,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> None:
        self._source = source
        self._is_live = isinstance(source, int) or (
            isinstance(source, str)
            and source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        self._requested_fps = fps
        self._start_time = time.monotonic()
        self._frame_index = 0
        self._cap = self._open_capture(source)

        if width and height and not self._is_file():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        if fps is not None and not self._is_file():
            self._cap.set(cv2.CAP_PROP_FPS, float(fps))

        detected_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if not (detected_fps > 0 and detected_fps < 240):
            detected_fps = self._requested_fps or 30.0
        self._fps = detected_fps

    def _is_file(self) -> bool:
        return isinstance(self._source, str) and not self._source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )

    def _open_capture(self, source: str | int) -> cv2.VideoCapture:
        if isinstance(source, int):
            # DirectShow abre mas rapido la camara en Windows; si falla se
            # intenta el backend por defecto.
            if os.name == "nt":
                cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                if cap.isOpened():
                    return cap
                cap.release()
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            cap.release()
            if isinstance(source, int):
                raise RuntimeError(
                    f"No se pudo abrir la camara {source}. Revisa permisos, "
                    "que no este en uso y prueba otro indice (1, 2...)."
                )
            raise RuntimeError(
                f"No se pudo abrir la fuente de video: {source}. Revisa la ruta "
                "y el codec."
            )
        return cap

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def source_label(self) -> str:
        return f"camara {self._source}" if isinstance(self._source, int) else str(self._source)

    def frames(self) -> Iterator[tuple[np.ndarray, float, int]]:
        """Genera ``(frame, timestamp_s, indice)`` hasta que el video termina."""
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            if self._is_live:
                timestamp = time.monotonic() - self._start_time
            else:
                timestamp = self._frame_index / max(1e-6, self._fps)
            yield frame, timestamp, self._frame_index
            self._frame_index += 1

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def create_video_writer(
    path: str | Path, fps: float, frame_size: tuple[int, int]
) -> cv2.VideoWriter:
    """Crea un VideoWriter validando que el codec este disponible."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    codec = "MJPG" if suffix == ".avi" else "mp4v"
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        str(output),
        fourcc,
        max(1.0, float(fps)),
        (int(frame_size[0]), int(frame_size[1])),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"No se pudo crear el video de salida {output}. Prueba con extension .avi."
        )
    return writer
