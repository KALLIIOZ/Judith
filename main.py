"""Punto de entrada del monitor.

Ejemplos:
    python main.py --source 0
    python main.py --source video.mp4 --no-display --output output/anotado.mp4
    python main.py --source 0 --features-csv logs/features.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from config import AppConfig
from src.pipeline import MonitoringPipeline
from src.video import VideoSource, create_video_writer
from src.visualization import Visualizer

WINDOW_NAME = "Monitor de presencia y postura - fase 1"
LOGGER = logging.getLogger("main")


def _parse_source(value: str) -> str | int:
    value = value.strip()
    if value.isdigit():
        return int(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fase 1 del monitor: MOG2 + HOG/SVM + geometria de silueta + "
            "flujo optico para caidas + clasificador de postura."
        )
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Indice de camara (0, 1...), archivo de video o URL RTSP.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Ruta del modelo HOG+SVM entrenado (.joblib).",
    )
    parser.add_argument(
        "--no-custom-model",
        action="store_true",
        help="No cargar el modelo propio; permite usar el HOG de OpenCV 4.",
    )
    parser.add_argument(
        "--posture-model",
        type=Path,
        default=None,
        help=(
            "Ruta del clasificador de postura .joblib (SVM o RandomForest). "
            "Por defecto models/posture_classifier.joblib."
        ),
    )
    parser.add_argument(
        "--no-posture-model",
        action="store_true",
        help="No cargar el modelo de postura; usar la regla geometrica.",
    )
    parser.add_argument(
        "--flow-method",
        choices=["farneback", "lk", "none"],
        default=None,
        help=(
            "Flujo optico: farneback (denso), lk (Lucas-Kanade disperso) o "
            "none. Por defecto farneback."
        ),
    )
    parser.add_argument(
        "--no-flow",
        action="store_true",
        help="Desactiva el analisis de flujo optico y de caidas.",
    )
    parser.add_argument(
        "--fall-peak-speed",
        type=float,
        default=None,
        help="Umbral de pico descendente en alturas de cuerpo/s (por defecto 1.60).",
    )
    parser.add_argument(
        "--fall-stop-speed",
        type=float,
        default=None,
        help="Umbral de detencion tras el pico en alturas de cuerpo/s (por defecto 0.35).",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=None,
        help="CSV de eventos. Por defecto logs/events.csv.",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=None,
        help="CSV opcional con una fila de features por frame.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Video anotado de salida (.mp4 o .avi).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Procesar sin abrir la ventana de OpenCV.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Detener despues de N frames (0 = sin limite).",
    )
    parser.add_argument(
        "--width", type=int, default=None, help="Ancho pedido a la camara."
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Alto pedido a la camara."
    )
    parser.add_argument(
        "--fps", type=float, default=None, help="FPS pedidos a la camara."
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de logging de consola.",
    )
    return parser


def build_config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig()
    person = config.person
    if args.model is not None:
        person = replace(person, custom_model_path=args.model.expanduser().resolve())
    if args.no_custom_model:
        person = replace(person, use_custom_model=False)
    config = replace(config, person=person)

    posture = config.posture
    if args.posture_model is not None:
        posture = replace(
            posture, custom_model_path=args.posture_model.expanduser().resolve()
        )
    if args.no_posture_model:
        posture = replace(posture, use_custom_model=False)
    config = replace(config, posture=posture)

    flow = config.optical_flow
    if args.flow_method is not None:
        flow = replace(flow, method=args.flow_method)
    if args.no_flow:
        flow = replace(flow, enabled=False)
    if args.fall_peak_speed is not None:
        flow = replace(flow, fall_peak_speed=float(args.fall_peak_speed))
    if args.fall_stop_speed is not None:
        flow = replace(flow, fall_stop_speed=float(args.fall_stop_speed))
    config = replace(config, optical_flow=flow)

    logging_config = config.logging
    if args.events_csv is not None:
        logging_config = replace(
            logging_config,
            events_path=args.events_csv.expanduser().resolve(),
        )
    if args.features_csv is not None:
        logging_config = replace(
            logging_config,
            features_path=args.features_csv.expanduser().resolve(),
        )
    config = replace(config, logging=logging_config)
    return config


def _print_summary(pipeline: MonitoringPipeline, output: Path | None) -> None:
    stats = pipeline.stats
    print("\nResumen de la sesion")
    print(f"  Frames procesados : {stats.frames}")
    print(f"  Sesiones abiertas : {stats.sessions_started}")
    print(f"  Sesiones cerradas : {stats.sessions_closed}")
    print(f"  Eventos detectados: {stats.events}")
    print(f"  Cambios actividad : {stats.activity_changes}")
    print(f"  Cambios postura   : {stats.posture_changes}")
    print(f"  Alertas horizont. : {stats.horizontal_alerts}")
    print(f"  Alertas de caida  : {stats.fall_alerts}")
    print(f"  Frames con flujo  : {stats.flow_runs}")
    print(f"  Ejecuciones HOG   : {stats.hog_runs}")
    print(f"  Backend HOG       : {stats.backend}")
    print(f"  Backend postura   : {stats.posture_backend}")
    print(f"  Metodo flujo      : {stats.flow_method}")
    print(f"  Filas de eventos  : {pipeline.logger.event_count}")
    print(f"  Filas features    : {pipeline.logger.feature_count}")
    if output is not None:
        print(f"  Video anotado     : {output}")


def run(args: argparse.Namespace) -> int:
    config = build_config(args)
    source = None
    pipeline = None
    writer = None
    processed = 0
    no_display = args.no_display
    try:
        source = VideoSource(
            _parse_source(args.source),
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        pipeline = MonitoringPipeline(config)

        print("=" * 72)
        print("Monitor de presencia y postura - fase 1")
        print(f"Fuente           : {source.source_label}")
        print(f"Backend HOG+SVM  : {pipeline.stats.backend}")
        print(f"Backend postura  : {pipeline.stats.posture_backend}")
        flow_enabled = (
            config.optical_flow.enabled
            and config.optical_flow.method.strip().lower() != "none"
        )
        flow_status = (
            config.optical_flow.method if flow_enabled else "deshabilitado"
        )
        print(f"Flujo optico     : {flow_status}")
        print(
            "Umbral caida     : pico >= "
            f"{config.optical_flow.fall_peak_speed:.2f} alt/s, "
            f"detencion <= {config.optical_flow.fall_stop_speed:.2f} alt/s"
        )
        print(f"Eventos CSV      : {config.logging.events_path}")
        print(f"Features CSV     : {config.logging.features_path}")
        print(f"Modelo HOG       : {config.person.custom_model_path}")
        print(f"Modelo postura   : {config.posture.custom_model_path}")
        print("=" * 72)
        if pipeline.stats.backend == "none":
            print(
                "Aviso: HOG+SVM sin modelo. MOG2 y geometria siguen activos; "
                "la actividad quedara como 'No confirmada'.\n"
                "       Entrena una vez siguiendo training/README_TRAINING.md "
                "o usa OpenCV 4."
            )
        if (
            config.posture.use_custom_model
            and not config.posture.custom_model_path.exists()
        ):
            print(
                "Aviso: no hay modelo de postura entrenado; se usara la regla "
                "geometrica.\n"
                "       Entrena con training/train_posture_classifier.py."
            )
        if not flow_enabled:
            print("Aviso: flujo optico desactivado; no habra alertas de caida.")

        visualizer = Visualizer()
        if not no_display:
            try:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            except cv2.error:
                LOGGER.warning(
                    "No se pudo crear la ventana de OpenCV; se procesara sin display."
                )
                no_display = True

        for frame, timestamp, frame_index in source.frames():
            analysis = pipeline.process(frame, timestamp, frame_index)
            # Si no hay ventana ni video de salida, dibujar seria trabajo
            # desperdiciado; en ese caso se procesa solo el analisis.
            if args.output is not None or not no_display:
                rendered = visualizer.render(frame, analysis)
            else:
                rendered = frame

            if args.output is not None:
                if writer is None:
                    writer = create_video_writer(
                        args.output,
                        source.fps,
                        (rendered.shape[1], rendered.shape[0]),
                    )
                writer.write(rendered)

            if not no_display:
                try:
                    cv2.imshow(WINDOW_NAME, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                except cv2.error:
                    LOGGER.warning(
                        "Fallo la ventana de OpenCV; se continua sin display."
                    )
                    no_display = True

            processed += 1
            if args.max_frames > 0 and processed >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 2
    finally:
        if pipeline is not None:
            pipeline.close()
        if source is not None:
            source.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if pipeline is not None:
        _print_summary(
            pipeline,
            args.output.expanduser().resolve() if args.output is not None else None,
        )
        if processed == 0:
            print("Aviso: no se proceso ningun frame.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
