"""Dibujo de cajas, geometria y HUD sobre el video."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from src.domain import Activity, FrameAnalysis, Posture

# BGR
_COLOR_WHITE = (245, 245, 245)
_COLOR_GRAY = (185, 185, 185)
_COLOR_GREEN = (80, 220, 80)
_COLOR_CYAN = (230, 200, 40)
_COLOR_BLUE = (230, 140, 40)
_COLOR_ORANGE = (40, 165, 255)
_COLOR_RED = (50, 50, 235)
_COLOR_MAGENTA = (220, 80, 220)
_COLOR_YELLOW = (60, 220, 220)

_ACTIVITY_TEXT = {
    Activity.ABSENT: "Sin presencia",
    Activity.UNKNOWN: "No confirmada",
    Activity.STANDING: "De pie",
    Activity.WALKING: "Caminando",
    Activity.HORIZONTAL: "Postura horizontal",
}

_ACTIVITY_COLOR = {
    Activity.ABSENT: _COLOR_GRAY,
    Activity.UNKNOWN: _COLOR_ORANGE,
    Activity.STANDING: _COLOR_GREEN,
    Activity.WALKING: _COLOR_CYAN,
    Activity.HORIZONTAL: _COLOR_RED,
}

_POSTURE_TEXT = {
    Posture.UNKNOWN: "No determinada",
    Posture.STANDING: "De pie",
    Posture.SITTING: "Sentada",
    Posture.LYING: "Acostada",
}

_POSTURE_COLOR = {
    Posture.UNKNOWN: _COLOR_ORANGE,
    Posture.STANDING: _COLOR_GREEN,
    Posture.SITTING: _COLOR_YELLOW,
    Posture.LYING: _COLOR_RED,
}

_POSTURE_SOURCE_TEXT = {
    "custom-svm": "SVM",
    "custom-random-forest": "RandomForest",
    "heuristic": "heuristica",
    "none": "sin modelo",
}

_BACKEND_TEXT = {
    "custom-hog-svm": "SVM propio",
    "opencv-hog-default": "OpenCV",
    "none": "SIN MODELO",
}


class Visualizer:
    """Anotador con estado minimo para FPS y el ultimo aviso."""

    def __init__(self) -> None:
        self._last_render_time: float | None = None
        self._fps_ema: float | None = None
        self._banner_text: str | None = None
        self._banner_until = 0.0

    def _update_fps(self) -> float:
        now = time.perf_counter()
        if self._last_render_time is not None:
            delta = now - self._last_render_time
            if delta > 1e-6:
                instant = 1.0 / delta
                self._fps_ema = (
                    instant
                    if self._fps_ema is None
                    else 0.90 * self._fps_ema + 0.10 * instant
                )
        self._last_render_time = now
        return self._fps_ema or 0.0

    def _remember_event(self, analysis: FrameAnalysis) -> None:
        if not analysis.events:
            return
        event = analysis.events[-1]
        text = {
            "session_start": "Entrada detectada",
            "session_end": "Salida detectada",
            "activity_change": f"Actividad: {_ACTIVITY_TEXT[analysis.activity.label]}",
            "posture_change": f"Postura: {_POSTURE_TEXT[analysis.posture.label]}",
            "horizontal_alert": "POSTURA HORIZONTAL SOSTENIDA - REVISAR",
            "fall_alert": "POSIBLE CAIDA POR FLUJO - REVISAR",
        }.get(event.name, "")
        if text:
            self._banner_text = text
            self._banner_until = time.monotonic() + 3.0

    def _draw_panel(
        self, image: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]
    ) -> int:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.50
        thickness = 1
        line_height = 22
        pad = 10
        max_width = 0
        for text, _ in lines:
            (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
            max_width = max(max_width, text_w)
        panel_w = min(image.shape[1] - 16, max_width + 2 * pad)
        panel_h = len(lines) * line_height + 2 * pad
        overlay = image.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.62, image, 0.38, 0.0, image)
        for index, (text, color) in enumerate(lines):
            y = 8 + pad + (index + 1) * line_height - 6
            cv2.putText(
                image,
                text,
                (8 + pad, y),
                font,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        return 8 + panel_h

    def _draw_banner(
        self,
        image: np.ndarray,
        text: str,
        y: int,
        background: tuple[int, int, int],
        color: tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 1
        (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
        width = min(image.shape[1] - 20, text_w + 28)
        x1 = max(10, (image.shape[1] - width) // 2)
        y1 = max(10, y - text_h - 18)
        cv2.rectangle(image, (x1, y1), (x1 + width, y1 + text_h + 14), background, -1)
        cv2.putText(
            image,
            text,
            (x1 + 14, y1 + text_h + 5),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _draw_geometry(self, image: np.ndarray, analysis: FrameAnalysis) -> None:
        geometry = analysis.geometry
        if geometry is None:
            return

        gb = geometry.bbox
        cv2.rectangle(
            image,
            (gb.x, gb.y),
            (gb.x2, gb.y2),
            _COLOR_YELLOW,
            1,
            cv2.LINE_AA,
        )

        if geometry.ellipse_center and geometry.ellipse_axes:
            center = (
                int(round(geometry.ellipse_center[0])),
                int(round(geometry.ellipse_center[1])),
            )
            axes = (
                max(1, int(round(geometry.ellipse_axes[0] / 2.0))),
                max(1, int(round(geometry.ellipse_axes[1] / 2.0))),
            )
            cv2.ellipse(
                image,
                center,
                axes,
                geometry.ellipse_angle_deg or 0.0,
                0.0,
                360.0,
                _COLOR_MAGENTA,
                2,
                cv2.LINE_AA,
            )

        cx, cy = geometry.centroid
        center_int = (int(round(cx)), int(round(cy)))
        cv2.circle(image, center_int, 5, _COLOR_RED, -1, cv2.LINE_AA)
        cv2.circle(image, center_int, 7, _COLOR_WHITE, 1, cv2.LINE_AA)

        if geometry.torso_angle_deg is not None:
            angle = math.radians(geometry.torso_angle_deg)
            dx, dy = math.sin(angle), math.cos(angle)
            length = max(24.0, geometry.bbox.h * 0.42)
            start = (
                int(round(cx - dx * length * 0.35)),
                int(round(cy - dy * length * 0.35)),
            )
            end = (
                int(round(cx + dx * length * 0.65)),
                int(round(cy + dy * length * 0.65)),
            )
            cv2.line(image, start, end, _COLOR_CYAN, 2, cv2.LINE_AA)

    def _draw_flow(self, image: np.ndarray, analysis: FrameAnalysis) -> None:
        """Dibuja una flecha con la direccion del flujo medio del sujeto."""
        flow = analysis.flow
        box = analysis.subject_box
        if not flow.valid or box is None:
            return
        if flow.mean_dx_px is None or flow.mean_dy_px is None:
            return

        cx, cy = box.center
        dx = float(flow.mean_dx_px) * 3.0
        dy = float(flow.mean_dy_px) * 3.0
        length = math.hypot(dx, dy)
        max_length = max(24.0, box.h * 0.55)
        if length > max_length and length > 1e-6:
            factor = max_length / length
            dx *= factor
            dy *= factor
        if length < 2.0:
            return
        color = _COLOR_RED if flow.fall_pattern else _COLOR_CYAN
        start = (int(round(cx)), int(round(cy)))
        end = (int(round(cx + dx)), int(round(cy + dy)))
        cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, tipLength=0.25)
        if flow.vertical_speed_body_heights_s is not None:
            cv2.putText(
                image,
                f"{flow.vertical_speed_body_heights_s:+.2f} alt/s",
                (end[0] + 4, max(14, end[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color,
                1,
                cv2.LINE_AA,
            )

    def render(self, frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
        """Devuelve una copia anotada del frame."""
        image = frame.copy()
        fps = self._update_fps()
        self._remember_event(analysis)
        activity = analysis.activity
        activity_color = _ACTIVITY_COLOR[activity.label]

        # Cajas de movimiento.
        for box in analysis.motion.boxes:
            cv2.rectangle(
                image,
                (box.x, box.y),
                (box.x2, box.y2),
                _COLOR_BLUE,
                1,
                cv2.LINE_AA,
            )

        # Detecciones HOG; el sujeto elegido se remarca.
        for detection in analysis.detections:
            box = detection.box
            cv2.rectangle(
                image,
                (box.x, box.y),
                (box.x2, box.y2),
                _COLOR_GREEN,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                f"{detection.score:.2f}",
                (box.x + 2, max(12, box.y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                _COLOR_GREEN,
                1,
                cv2.LINE_AA,
            )

        if analysis.subject_box is not None:
            subject = analysis.subject_box
            subject_color = (
                _COLOR_GREEN if analysis.subject_source == "hog-svm" else _COLOR_ORANGE
            )
            if analysis.flow.fall_pattern:
                subject_color = _COLOR_RED
            cv2.rectangle(
                image,
                (subject.x, subject.y),
                (subject.x2, subject.y2),
                subject_color,
                3 if analysis.flow.fall_pattern else 2,
                cv2.LINE_AA,
            )

        self._draw_geometry(image, analysis)
        self._draw_flow(image, analysis)

        # Panel de estado.
        backend_text = _BACKEND_TEXT.get(
            analysis.person_backend, analysis.person_backend
        )
        if analysis.person_backend == "none":
            backend_color = _COLOR_ORANGE
        else:
            backend_color = _COLOR_GREEN
        geometry_text = "--"
        if analysis.geometry is not None:
            aspect = analysis.geometry.aspect_ratio
            torso = analysis.geometry.torso_angle_deg
            torso_text = "--" if torso is None else f"{torso:.1f} deg"
            geometry_text = f"Aspecto: {aspect:.2f}   Torso: {torso_text}"
            if analysis.geometry_stale:
                geometry_text += " (stale)"
        speed_text = (
            "--"
            if activity.speed_body_heights_s is None
            else f"{activity.speed_body_heights_s:.2f} alt/s"
        )
        flow = analysis.flow
        if not flow.available:
            flow_text = "apagado"
        elif not flow.valid or flow.vertical_speed_body_heights_s is None:
            flow_text = "--"
        else:
            flow_text = f"{flow.vertical_speed_body_heights_s:+.2f} alt/s"
            if flow.peak_vertical_speed is not None:
                flow_text += f" (pico {flow.peak_vertical_speed:.2f})"
        posture = analysis.posture
        posture_text = _POSTURE_TEXT[posture.label]
        if posture.confidence is not None:
            posture_text += f" ({posture.confidence:.2f})"
        posture_source = _POSTURE_SOURCE_TEXT.get(posture.source, posture.source)
        hu_text = "--"
        if analysis.geometry is not None:
            hu = analysis.geometry.hu_moments_log
            hu_text = f"Hu1: {hu[0]:.2f}   Hu2: {hu[1]:.2f}   Hu3: {hu[2]:.2f}"

        lines = [
            ("Monitor de presencia y postura - fase 1", _COLOR_WHITE),
            (
                f"FPS proc: {fps:4.1f}   Presencia: "
                f"{'SI' if analysis.session_active else 'NO'}",
                _COLOR_WHITE,
            ),
            (f"Actividad: {_ACTIVITY_TEXT[activity.label]}", activity_color),
            (f"HOG: {backend_text}", backend_color),
            (f"Velocidad: {speed_text}   Flujo Y: {flow_text}", _COLOR_WHITE),
            (
                f"Postura: {posture_text}   Fuente: {posture_source}",
                _POSTURE_COLOR[posture.label],
            ),
            (geometry_text, _COLOR_WHITE),
            (hu_text, _COLOR_WHITE),
        ]
        panel_bottom = self._draw_panel(image, lines)

        # Aviso de caida por patron de flujo (prioritario).
        if flow.fall_pattern:
            self._draw_banner(
                image,
                "POSIBLE CAIDA POR FLUJO - REVISAR",
                y=image.shape[0] - 56,
                background=(20, 20, 190),
                color=_COLOR_WHITE,
            )
        elif activity.horizontal_alert:
            self._draw_banner(
                image,
                "POSTURA HORIZONTAL SOSTENIDA - REVISAR",
                y=image.shape[0] - 56,
                background=(20, 20, 190),
                color=_COLOR_WHITE,
            )

        # Ultimo evento, durante 3 segundos de reloj.
        if self._banner_text and time.monotonic() <= self._banner_until:
            banner_color = (
                (20, 20, 190)
                if ("HORIZONTAL" in self._banner_text or "CAIDA" in self._banner_text)
                else (40, 50, 40)
            )
            self._draw_banner(
                image,
                self._banner_text,
                y=image.shape[0] - 12,
                background=banner_color,
                color=_COLOR_WHITE,
            )

        # Pequena marca de referencia del panel.
        cv2.line(
            image,
            (8, panel_bottom + 4),
            (8 + min(260, image.shape[1] - 16), panel_bottom + 4),
            _COLOR_GRAY,
            1,
            cv2.LINE_AA,
        )
        return image
