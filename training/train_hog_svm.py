"""Entrena el clasificador HOG + SVM de personas erguidas.

El script:
1. carga imagenes positivas (personas completas) y negativas (fondos);
2. extrae HOG con ``src.hog`` (mismo descriptor que usa la inferencia);
3. entrena un SVM lineal con scikit-learn;
4. elige un umbral de decision priorizando recall en validacion;
5. guarda el modelo, metadatos y metricas con joblib/JSON.

Ejemplo con el dataset INRIA normalizado (ventanas de 64x128 centradas):
    python training/train_hog_svm.py ^
      --positives "INRIAPerson/96X160H96/Train/pos" ^
      --negatives "INRIAPerson/Train/neg" ^
      --val-positives "INRIAPerson/70X134H96/Test/pos" ^
      --val-negatives "INRIAPerson/Test/neg" ^
      --positive-mode center --no-flip ^
      --output models/hog_svm.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hog import HOGConfig, HOGFeatureExtractor  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrena HOG + SVM lineal para detectar personas erguidas."
    )
    parser.add_argument(
        "--positives", type=Path, required=True, help="Carpeta de recortes de personas."
    )
    parser.add_argument(
        "--negatives", type=Path, required=True, help="Carpeta de imagenes sin personas."
    )
    parser.add_argument(
        "--val-positives",
        type=Path,
        default=None,
        help="Carpeta de validacion de personas (opcional).",
    )
    parser.add_argument(
        "--val-negatives",
        type=Path,
        default=None,
        help="Carpeta de validacion de fondos (opcional).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "hog_svm.joblib",
        help="Ruta del modelo de salida.",
    )
    parser.add_argument(
        "--positive-mode",
        choices=("resize", "center"),
        default="resize",
        help=(
            "resize: escala el recorte completo a 64x128. center: recorta el "
            "centro 64x128 (para imagenes INRIA de 96x160 o 70x134)."
        ),
    )
    parser.add_argument(
        "--samples-per-negative",
        type=int,
        default=6,
        help="Ventanas aleatorias extraidas de cada imagen negativa de train.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraccion de validacion cuando no se pasan carpetas val.",
    )
    parser.add_argument("--C", type=float, default=0.1, help="Parametro C de SVM.")
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.90,
        help="Recall minimo deseado al elegir el umbral de decision.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="No aumentar positivos/negativos con espejo horizontal.",
    )
    return parser


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"No existe la carpeta: {directory}")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No se encontraron imagenes en {directory}")
    return paths


def load_gray(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"  Aviso: no se pudo leer {path.name}; se omite.")
    return image


def center_crop(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Recorte central exacto; si hace falta, primero agranda la imagen."""
    h, w = image.shape[:2]
    if h < height or w < width:
        scale = max(width / max(1, w), height / max(1, h))
        image = cv2.resize(
            image,
            (max(width, int(round(w * scale))), max(height, int(round(h * scale)))),
            interpolation=cv2.INTER_LINEAR,
        )
        h, w = image.shape[:2]
    x = max(0, (w - width) // 2)
    y = max(0, (h - height) // 2)
    return image[y : y + height, x : x + width]


def random_negative_window(
    image: np.ndarray, width: int, height: int, rng: np.random.Generator
) -> np.ndarray:
    """Ventana aleatoria con la misma relacion de aspecto que HOG."""
    h, w = image.shape[:2]
    if h < height or w < width:
        scale = max(width / max(1, w), height / max(1, h))
        image = cv2.resize(
            image,
            (max(width, int(round(w * scale))), max(height, int(round(h * scale)))),
            interpolation=cv2.INTER_LINEAR,
        )
        h, w = image.shape[:2]

    max_crop_h = min(h, int(height * 3))
    max_crop_h = max(height, max_crop_h)
    crop_h = int(rng.integers(height, max_crop_h + 1))
    crop_w = int(round(crop_h * width / height))
    if crop_w > w:
        crop_h = max(height, int(np.floor(w * height / width)))
        crop_h = min(crop_h, h)
        crop_w = min(w, int(round(crop_h * width / height)))
    crop_w = max(width, min(crop_w, w))
    crop_h = max(height, min(crop_h, h))

    x = int(rng.integers(0, max(0, w - crop_w) + 1))
    y = int(rng.integers(0, max(0, h - crop_h) + 1))
    crop = image[y : y + crop_h, x : x + crop_w]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)


def split_paths(
    paths: list[Path], test_size: float, seed: int
) -> tuple[list[Path], list[Path]]:
    if len(paths) < 2:
        raise ValueError(
            "Se necesitan al menos 2 imagenes por clase para separar validacion."
        )
    n_val = int(round(len(paths) * test_size))
    n_val = min(len(paths) - 1, max(1, n_val))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    val = [paths[int(index)] for index in order[:n_val]]
    train = [paths[int(index)] for index in order[n_val:]]
    return train, val


def add_positive_features(
    paths: list[Path],
    extractor: HOGFeatureExtractor,
    positive_mode: str,
    flip: bool,
) -> list[np.ndarray]:
    win_w, win_h = extractor.config.win_size
    features: list[np.ndarray] = []
    for index, path in enumerate(paths, start=1):
        image = load_gray(path)
        if image is None:
            continue
        if positive_mode == "center":
            image = center_crop(image, win_w, win_h)
        features.append(extractor.describe(image))
        if flip:
            features.append(extractor.describe(cv2.flip(image, 1)))
        if index % 200 == 0:
            print(f"  positivos: {index}/{len(paths)}", flush=True)
    return features


def add_negative_features(
    paths: list[Path],
    extractor: HOGFeatureExtractor,
    samples_per_image: int,
    flip: bool,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    win_w, win_h = extractor.config.win_size
    features: list[np.ndarray] = []
    for index, path in enumerate(paths, start=1):
        image = load_gray(path)
        if image is None:
            continue
        for _ in range(max(1, samples_per_image)):
            crop = random_negative_window(image, win_w, win_h, rng)
            features.append(extractor.describe(crop))
            if flip:
                features.append(extractor.describe(cv2.flip(crop, 1)))
        if index % 200 == 0:
            print(f"  negativos: {index}/{len(paths)}", flush=True)
    return features


def metrics_at(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, object]:
    predictions = (scores >= threshold).astype(np.int32)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }


def choose_threshold(
    labels: np.ndarray, scores: np.ndarray, target_recall: float
) -> tuple[float, str]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    valid = recall >= target_recall
    if np.any(valid):
        # El umbral mas alto que aun cumple el recall objetivo suele dar la
        # mejor precision dentro de esa restriccion.
        threshold = float(np.max(thresholds[valid]))
        return threshold, "mayor umbral con recall >= objetivo"
    f1 = 2.0 * precision * recall / np.maximum(1e-12, precision + recall)
    best = int(np.argmax(f1))
    return float(thresholds[best]), "umbral con mejor F1 (no se alcanzo el recall objetivo)"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.val_positives is None) != (args.val_negatives is None):
        raise SystemExit(
            "Debes pasar --val-positives y --val-negatives juntos, o ninguno."
        )
    if args.samples_per_negative < 1:
        raise SystemExit("--samples-per-negative debe ser >= 1")

    print("HOG + SVM - entrenamiento de personas erguidas")
    positive_paths = list_images(args.positives)
    negative_paths = list_images(args.negatives)
    if args.val_positives is not None:
        train_pos = positive_paths
        train_neg = negative_paths
        val_pos = list_images(args.val_positives)
        val_neg = list_images(args.val_negatives)  # type: ignore[arg-type]
        split_note = "validacion explicita"
    else:
        train_pos, val_pos = split_paths(positive_paths, args.test_size, args.seed)
        train_neg, val_neg = split_paths(
            negative_paths, args.test_size, args.seed + 1
        )
        split_note = f"split aleatorio test_size={args.test_size}"

    print(
        f"  Positivos: train={len(train_pos)}  val={len(val_pos)}\n"
        f"  Negativos: train={len(train_neg)}  val={len(val_neg)}\n"
        f"  Split: {split_note}"
    )

    config = HOGConfig()
    extractor = HOGFeatureExtractor(config)
    print(f"  HOG: ventana={config.win_size} features={extractor.feature_length}")

    rng = np.random.default_rng(args.seed)
    flip = not args.no_flip
    started = time.perf_counter()

    print("Extrayendo HOG de train...")
    pos_train = add_positive_features(
        train_pos, extractor, args.positive_mode, flip
    )
    neg_train = add_negative_features(
        train_neg,
        extractor,
        samples_per_image=args.samples_per_negative,
        flip=flip,
        rng=rng,
    )
    if not pos_train or not neg_train:
        raise SystemExit("No hay features de train; revisa el dataset.")

    x_train = np.vstack(pos_train + neg_train)
    y_train = np.concatenate(
        [
            np.ones(len(pos_train), dtype=np.int32),
            np.zeros(len(neg_train), dtype=np.int32),
        ]
    )
    print(
        f"  Train: {x_train.shape[0]} muestras "
        f"({len(pos_train)} pos / {len(neg_train)} neg)"
    )

    print("Extrayendo HOG de validacion...")
    pos_val = add_positive_features(
        val_pos, extractor, args.positive_mode, flip=False
    )
    val_rng = np.random.default_rng(args.seed + 1000)
    neg_val = add_negative_features(
        val_neg,
        extractor,
        samples_per_image=1,
        flip=False,
        rng=val_rng,
    )
    if not pos_val or not neg_val:
        raise SystemExit("No hay features de validacion; revisa el dataset.")
    x_val = np.vstack(pos_val + neg_val)
    y_val = np.concatenate(
        [
            np.ones(len(pos_val), dtype=np.int32),
            np.zeros(len(neg_val), dtype=np.int32),
        ]
    )
    print(
        f"  Validacion: {x_val.shape[0]} muestras "
        f"({len(pos_val)} pos / {len(neg_val)} neg)\n"
    )

    print("Entrenando LinearSVC...")
    model = LinearSVC(
        C=float(args.C),
        class_weight="balanced",
        dual=False,
        max_iter=int(args.max_iter),
        random_state=int(args.seed),
    )
    model.fit(x_train, y_train)

    scores = np.asarray(model.decision_function(x_val), dtype=np.float64).ravel()
    threshold, threshold_note = choose_threshold(
        y_val, scores, args.target_recall
    )
    metrics = metrics_at(y_val, scores, threshold)
    baseline = metrics_at(y_val, scores, 0.0)
    try:
        auc = float(roc_auc_score(y_val, scores))
    except ValueError:
        auc = None
    metrics["roc_auc"] = auc
    metrics["threshold_selection"] = threshold_note
    metrics["target_recall"] = float(args.target_recall)

    print(f"Umbral elegido: {threshold:.4f} ({threshold_note})")
    print(
        "  accuracy={accuracy:.4f} precision={precision:.4f} "
        "recall={recall:.4f} f1={f1:.4f} roc_auc={auc}".format(
            **metrics, auc="n/a" if auc is None else f"{auc:.4f}"
        )
    )
    print(f"  matriz [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}")
    print(
        "  referencia con umbral 0.0: "
        f"precision={baseline['precision']:.4f} "
        f"recall={baseline['recall']:.4f} "
        f"f1={baseline['f1']:.4f}"
    )

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "format_version": 1,
        "kind": "hog_linear_svm_person",
        "created_at": created_at,
        "hog_config": config.to_dict(),
        "window": list(config.win_size),
        "threshold": float(threshold),
        "metrics": metrics,
        "training": {
            "positive_mode": args.positive_mode,
            "samples_per_negative": args.samples_per_negative,
            "flip_augmentation": flip,
            "C": args.C,
            "seed": args.seed,
            "train_positives": len(pos_train),
            "train_negatives": len(neg_train),
            "val_positives": len(pos_val),
            "val_negatives": len(neg_val),
        },
        "model": model,
    }

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output, compress=3)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(bundle["metrics"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - started
    print(f"\nModelo guardado en: {output}")
    print(f"Metricas guardadas en: {metrics_path}")
    print(f"Tiempo total: {elapsed:.1f}s")
    print(
        "\nSiguiente paso:\n"
        f"  python main.py --source 0 --model \"{output}\""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
