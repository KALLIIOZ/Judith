"""Entrena el clasificador de postura (SVM o RandomForest).

Entrada recomendada: un ``features.csv`` generado por ``main.py`` al que se le
agrega una columna ``posture_label`` con valores ``standing``, ``sitting`` o
``lying``. Tambien se puede pasar un CSV de etiquetas separado con
``frame_index`` (y opcionalmente ``session_id``).

El script usa exactamente las mismas features que la inferencia
(``src.posture.POSTURE_FEATURE_NAMES``) y guarda un bundle versionado con
joblib. No requiere GPU ni CUDA.

Ejemplo:
    python training/train_posture_classifier.py ^
      --csv logs/features.csv ^
      --labels-csv dataset/labels.csv ^
      --model-type svm ^
      --output models/posture_classifier.joblib

Para una prueba rapida sin datos reales:
    python training/train_posture_classifier.py --demo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.posture import (  # noqa: E402
    POSTURE_CLASSES,
    POSTURE_FEATURE_NAMES,
    POSTURE_FEATURE_SCHEMA_VERSION,
    normalize_posture_label,
    posture_features_from_row,
)

DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "posture_classifier.joblib"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena un clasificador de postura (SVM RBF o RandomForest) a "
            "partir de features.csv etiquetado."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="features.csv con una fila por frame.",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help=(
            "CSV opcional con frame_index, posture_label y, si aplica, "
            "session_id. Se une al features.csv."
        ),
    )
    parser.add_argument(
        "--label-column",
        default="posture_label",
        help="Nombre de la columna de etiqueta (por defecto posture_label).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Ruta del modelo de salida (.joblib).",
    )
    parser.add_argument(
        "--model-type",
        choices=("svm", "random_forest"),
        default="svm",
        help="Clasificador a entrenar.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraccion de validacion (0.1-0.5).",
    )
    parser.add_argument(
        "--group-column",
        default="session_id",
        help=(
            "Columna para separar train/validacion sin fuga entre sesiones. "
            "Usa 'none' para desactivarlo."
        ),
    )
    parser.add_argument(
        "--random-split",
        action="store_true",
        help="Fuerza separacion aleatoria estratificada (ignora grupos).",
    )
    parser.add_argument(
        "--include-stale",
        action="store_true",
        help="Incluye frames con geometry_stale=1 (por defecto se descartan).",
    )
    parser.add_argument(
        "--min-samples-per-class",
        type=int,
        default=2,
        help="Minimo de muestras por clase para entrenar.",
    )
    parser.add_argument("--C", type=float, default=1.0, help="C del SVM RBF.")
    parser.add_argument(
        "--gamma", default="scale", help="Gamma del SVM RBF ('scale' o numero)."
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=300,
        help="Arboles del RandomForest.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=0,
        help="Profundidad maxima del RandomForest (0 = sin limite).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Genera un dataset sintetico y entrena un modelo de DEMOSTRACION. "
            "No usar para decisiones reales."
        ),
    )
    parser.add_argument(
        "--demo-samples",
        type=int,
        default=250,
        help="Muestras por clase para --demo.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.demo and args.csv is not None:
        raise SystemExit("Usa --demo o --csv, no ambos.")
    if not args.demo and args.csv is None:
        raise SystemExit(
            "Falta --csv. Genera features.csv con main.py y etiquetalo, o usa "
            "--demo para una prueba sintetica."
        )
    if not 0.05 <= args.test_size <= 0.5:
        raise SystemExit("--test-size debe estar entre 0.05 y 0.5.")
    if args.min_samples_per_class < 2:
        raise SystemExit("--min-samples-per-class debe ser >= 2.")
    if args.model_type == "random_forest" and args.n_estimators < 10:
        raise SystemExit("--n-estimators debe ser >= 10.")


def _demo_dataframe(samples_per_class: int, seed: int) -> pd.DataFrame:
    """Datos sinteticos con una separacion aproximada de las tres posturas."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    frame_width = 1280.0
    frame_height = 720.0
    frame_index = 0

    for class_index, posture in enumerate(POSTURE_CLASSES):
        for sample_index in range(max(1, samples_per_class)):
            if posture.value == "standing":
                aspect = float(np.clip(rng.normal(0.42, 0.08), 0.22, 0.75))
                torso = float(np.clip(rng.normal(3.0, 5.0), -20.0, 25.0))
                speed = float(abs(rng.normal(0.15, 0.14)))
                flow_vertical = float(np.clip(rng.normal(-0.04, 0.10), -0.35, 0.30))
                fill = float(np.clip(rng.normal(0.62, 0.08), 0.35, 0.90))
            elif posture.value == "sitting":
                aspect = float(np.clip(rng.normal(0.92, 0.15), 0.55, 1.25))
                torso = float(np.clip(rng.normal(28.0, 12.0), -5.0, 58.0))
                speed = float(abs(rng.normal(0.03, 0.04)))
                flow_vertical = float(np.clip(rng.normal(0.0, 0.06), -0.25, 0.25))
                fill = float(np.clip(rng.normal(0.66, 0.09), 0.35, 0.92))
            else:
                aspect = float(np.clip(rng.normal(2.15, 0.50), 1.20, 4.20))
                torso = float(np.clip(rng.normal(78.0, 10.0), 50.0, 90.0))
                speed = float(abs(rng.normal(0.04, 0.05)))
                flow_vertical = float(np.clip(rng.normal(0.0, 0.07), -0.25, 0.25))
                fill = float(np.clip(rng.normal(0.58, 0.10), 0.30, 0.88))

            body_height = float(rng.uniform(90.0, 230.0))
            body_width = float(np.clip(aspect * body_height, 8.0, frame_width))
            axis_a = max(body_width, body_height) * float(rng.uniform(0.70, 0.95))
            axis_b = axis_a * float(
                np.clip(0.75 / max(aspect, 1e-3), 0.12, 0.95)
            )
            hu_values = rng.normal(4.0, 1.0, 7)
            flow_magnitude = abs(flow_vertical) + float(abs(rng.normal(0.03, 0.03)))

            rows.append(
                {
                    "session_id": (frame_index % 8) + 1,
                    "frame_index": frame_index,
                    "session_active": 1,
                    "geometry_stale": 0,
                    "aspect_ratio": aspect,
                    "torso_angle_deg": torso,
                    "fill_ratio": fill,
                    "ellipse_axis_a": axis_a,
                    "ellipse_axis_b": axis_b,
                    "w": body_width,
                    "h": body_height,
                    "frame_width": frame_width,
                    "frame_height": frame_height,
                    "speed_body_heights_s": speed,
                    "flow_vertical_body_heights_s": flow_vertical,
                    "flow_magnitude_body_heights_s": flow_magnitude,
                    **{f"hu_{index}": float(hu_values[index - 1]) for index in range(1, 8)},
                    "posture_label": posture.value,
                    "_demo_class": class_index,
                }
            )
            frame_index += 1
    return pd.DataFrame(rows)


def _merge_labels(
    features: pd.DataFrame, labels: pd.DataFrame, label_column: str
) -> pd.DataFrame:
    if label_column not in labels.columns:
        raise SystemExit(
            f"El CSV de etiquetas no tiene la columna '{label_column}'."
        )
    if "frame_index" not in features.columns or "frame_index" not in labels.columns:
        raise SystemExit("features.csv y labels.csv deben tener frame_index.")

    if "session_id" in features.columns and "session_id" in labels.columns:
        keys = ["session_id", "frame_index"]
    else:
        keys = ["frame_index"]

    labels = labels[keys + [label_column]].copy()
    if labels.duplicated(subset=keys).any():
        raise SystemExit(
            "Hay etiquetas duplicadas para la misma clave "
            f"{keys}; revisa labels.csv."
        )
    if features.duplicated(subset=keys).any():
        raise SystemExit(
            "features.csv tiene claves repetidas "
            f"{keys}. Usa un CSV por video o incluye session_id en las etiquetas."
        )

    features = features.drop(columns=[label_column], errors="ignore")
    merged = features.merge(labels, on=keys, how="left", validate="many_to_one")
    matched = int(merged[label_column].notna().sum())
    print(f"  Etiquetas unidas: {matched}/{len(merged)} filas")
    return merged


def load_dataset(
    csv_path: Path | None,
    labels_path: Path | None,
    label_column: str,
    include_stale: bool,
) -> pd.DataFrame:
    if csv_path is None:
        raise SystemExit("Falta --csv.")
    if not csv_path.exists():
        raise SystemExit(f"No existe el CSV: {csv_path}")
    features = pd.read_csv(csv_path, encoding="utf-8-sig")
    if features.empty:
        raise SystemExit(f"El CSV esta vacio: {csv_path}")

    if labels_path is not None:
        if not labels_path.exists():
            raise SystemExit(f"No existe el CSV de etiquetas: {labels_path}")
        labels = pd.read_csv(labels_path, encoding="utf-8-sig")
        features = _merge_labels(features, labels, label_column)

    if label_column not in features.columns:
        raise SystemExit(
            f"El CSV no tiene la columna '{label_column}'. Agrega etiquetas "
            "(standing/sitting/lying) o usa --labels-csv."
        )

    if "session_active" in features.columns:
        active = pd.to_numeric(features["session_active"], errors="coerce").fillna(0)
        before = len(features)
        features = features[active > 0].copy()
        print(f"  Filas sin sesion activa descartadas: {before - len(features)}")

    if not include_stale and "geometry_stale" in features.columns:
        stale = pd.to_numeric(features["geometry_stale"], errors="coerce").fillna(0)
        before = len(features)
        features = features[stale <= 0].copy()
        print(f"  Filas con geometria stale descartadas: {before - len(features)}")

    if features.empty:
        raise SystemExit("No quedaron filas utiles despues de filtrar.")

    normalized = features[label_column].map(normalize_posture_label)
    invalid = features[normalized.isna()]
    if not invalid.empty:
        print(
            "  Filas con etiqueta vacia/desconocida descartadas: "
            f"{len(invalid)}"
        )
    features = features[normalized.notna()].copy()
    features[label_column] = normalized[normalized.notna()].map(
        lambda posture: posture.value
    )
    if features.empty:
        raise SystemExit(
            "No hay etiquetas validas. Usa standing, sitting o lying."
        )
    return features


def build_xy(
    dataframe: pd.DataFrame, label_column: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    positions: list[int] = []
    skipped = 0
    for position, (_, row) in enumerate(dataframe.iterrows()):
        vector = posture_features_from_row(row)
        if vector is None:
            skipped += 1
            continue
        label = normalize_posture_label(row[label_column])
        if label is None:
            skipped += 1
            continue
        vectors.append(vector)
        labels.append(label.value)
        positions.append(position)
    if skipped:
        print(f"  Filas sin geometria utilizable descartadas: {skipped}")
    if not vectors:
        raise SystemExit("No se pudieron construir features de postura.")
    x = np.vstack(vectors)
    y = np.asarray(labels, dtype=object)
    return x, y, np.asarray(positions, dtype=int), dataframe.reset_index(drop=True)


def _split_indices(
    x: np.ndarray,
    y: np.ndarray,
    dataframe: pd.DataFrame,
    positions: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, str]:
    all_indices = np.arange(len(y))
    group_column = None if args.group_column.lower() == "none" else args.group_column
    if (
        not args.random_split
        and group_column
        and group_column in dataframe.columns
    ):
        groups = (
            dataframe.iloc[positions][group_column].astype(str).fillna("sin_grupo").values
        )
        if len(np.unique(groups)) >= 2:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=args.test_size, random_state=args.seed
            )
            for seed_offset in range(10):
                splitter = GroupShuffleSplit(
                    n_splits=1,
                    test_size=args.test_size,
                    random_state=args.seed + seed_offset,
                )
                train_idx, val_idx = next(splitter.split(x, y, groups))
                if (
                    len(np.unique(y[train_idx])) >= 2
                    and len(np.unique(y[val_idx])) >= 2
                ):
                    return (
                        train_idx,
                        val_idx,
                        f"GroupShuffleSplit por '{group_column}'",
                    )
            print(
                "  Aviso: el split por grupos no conserva 2 clases en ambos "
                "lados; se usa split estratificado aleatorio."
            )
        else:
            print(
                "  Aviso: hay menos de 2 grupos; se usa split estratificado "
                "aleatorio."
            )

    train_idx, val_idx = train_test_split(
        all_indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    return train_idx, val_idx, "train_test_split estratificado"


def _build_model(args: argparse.Namespace, min_train_class_count: int) -> tuple[Any, str]:
    if args.model_type == "svm":
        gamma: str | float = args.gamma
        if isinstance(gamma, str) and gamma != "scale":
            gamma = float(gamma)
        # SVC(probability=True) quedo deprecado en scikit-learn 1.10. Se usa
        # calibracion sigmoide para obtener predict_proba de forma estable.
        folds = 3 if min_train_class_count >= 3 else 2
        calibrated = CalibratedClassifierCV(
            SVC(
                C=float(args.C),
                kernel="rbf",
                gamma=gamma,
                class_weight="balanced",
                random_state=int(args.seed),
            ),
            method="sigmoid",
            cv=folds,
            ensemble=False,
        )
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", calibrated),
            ]
        )
        return model, f"SVM RBF calibrado (cv={folds})"

    max_depth = None if args.max_depth <= 0 else int(args.max_depth)
    model = RandomForestClassifier(
        n_estimators=int(args.n_estimators),
        max_depth=max_depth,
        class_weight="balanced_subsample",
        random_state=int(args.seed),
        n_jobs=-1,
    )
    return model, f"RandomForest ({args.n_estimators} arboles)"


def _evaluate(
    model: Any, x: np.ndarray, y: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    predictions = model.predict(x)
    report = classification_report(
        y,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y, predictions, labels=labels)
    return {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(
            f1_score(y, predictions, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y,
                predictions,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    started = time.perf_counter()

    print("Clasificador de postura - entrenamiento")
    if args.demo:
        print(
            "  MODO DEMO: datos sinteticos. El modelo resultante NO sirve para "
            "decisiones reales."
        )
        dataframe = _demo_dataframe(args.demo_samples, args.seed)
        source_label = "dataset sintetico de demostracion"
    else:
        dataframe = load_dataset(
            args.csv,
            args.labels_csv,
            args.label_column,
            args.include_stale,
        )
        source_label = str(args.csv)

    x, y, positions, dataframe = build_xy(dataframe, args.label_column)
    classes, counts = np.unique(y, return_counts=True)
    print(f"  Fuente: {source_label}")
    print(f"  Muestras utiles: {x.shape[0]}  features: {x.shape[1]}")
    print(
        "  Clases: "
        + ", ".join(f"{name}={int(count)}" for name, count in zip(classes, counts))
    )
    if len(classes) < 2:
        raise SystemExit("Se necesitan al menos 2 clases para entrenar.")
    low = [
        f"{name}={int(count)}"
        for name, count in zip(classes, counts)
        if count < args.min_samples_per_class
    ]
    if low:
        raise SystemExit(
            "Muy pocas muestras por clase ("
            + ", ".join(low)
            + f"); minimo {args.min_samples_per_class}."
        )

    train_idx, val_idx, split_note = _split_indices(x, y, dataframe, positions, args)
    x_train, x_val = x[train_idx], x[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    print(f"  Split: {split_note}")
    print(f"  Train: {len(y_train)}   Validacion: {len(y_val)}")
    if len(np.unique(y_val)) < 2:
        print(
            "  Aviso: la validacion tiene una sola clase; las metricas seran "
            "poco informativas."
        )

    model, model_label = _build_model(
        args, int(np.min(np.unique(y_train, return_counts=True)[1]))
    )
    print(f"  Modelo: {model_label}")
    model.fit(x_train, y_train)

    train_metrics = _evaluate(model, x_train, y_train, list(classes))
    val_metrics = _evaluate(model, x_val, y_val, list(classes))
    print(
        "\nValidacion\n"
        f"  accuracy={val_metrics['accuracy']:.4f}  "
        f"macro_f1={val_metrics['macro_f1']:.4f}  "
        f"weighted_f1={val_metrics['weighted_f1']:.4f}"
    )
    print(
        classification_report(
            y_val,
            model.predict(x_val),
            labels=list(classes),
            zero_division=0,
            digits=3,
        )
    )
    print(f"  Matriz de confusion ({list(classes)}):")
    print(f"  {val_metrics['confusion_matrix']}")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "format_version": 1,
        "kind": "posture_classifier",
        "created_at": created_at,
        "feature_schema_version": POSTURE_FEATURE_SCHEMA_VERSION,
        "feature_names": list(POSTURE_FEATURE_NAMES),
        "model_type": args.model_type,
        "classes": [str(value) for value in model.classes_],
        "synthetic_demo": bool(args.demo),
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
        },
        "training": {
            "source": source_label,
            "samples": int(x.shape[0]),
            "features": int(x.shape[1]),
            "split": split_note,
            "test_size": float(args.test_size),
            "seed": int(args.seed),
            "model_label": model_label,
            "labels_csv": (
                None
                if args.labels_csv is None
                else str(args.labels_csv.expanduser().resolve())
            ),
            "class_counts": {
                str(name): int(count) for name, count in zip(classes, counts)
            },
        },
        "model": model,
    }

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "created_at": created_at,
                "synthetic_demo": bool(args.demo),
                "training": bundle["training"],
                "metrics": bundle["metrics"],
            },
            indent=2,
            ensure_ascii=False,
            default=float,
        ),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - started
    print(f"\nModelo guardado en: {output}")
    print(f"Metricas guardadas en: {metrics_path}")
    print(f"Tiempo total: {elapsed:.1f}s")
    if args.demo:
        print(
            "\nADVERTENCIA: este modelo es un demo sintetico. Vuelve a entrenar "
            "con features.csv etiquetado de la habitacion real."
        )
    print(
        "\nSiguiente paso:\n"
        f'  python main.py --source 0 --posture-model "{output}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
