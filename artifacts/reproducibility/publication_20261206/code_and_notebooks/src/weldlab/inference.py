"""Reloadable real-checkpoint inference and locked held-out evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluation import coco_metrics, detection_confusion
from .io import read_json, sha256_file
from .plots import plot_real_confusion, plot_real_precision_recall
from .training import atomic_json


def resolve_checkpoint(root: Path, cohort: str, session: str, completed: dict) -> Path:
    """Use repository-relative weights after moving or cloning the project."""
    if cohort not in {"smaw", "lohi"}:
        raise ValueError(cohort)
    candidates = [
        root / "artifacts/training" / f"{session}_{cohort}" / "weights/best.pt",
        root / "models/trained" / f"{session}_{cohort}" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            if sha256_file(path) != completed["best_sha256"]:
                raise ValueError("Checkpoint checksum changed")
            return path
    raise FileNotFoundError("Restore models/trained/<session>_<cohort>/best.pt")


def predictions(model, export: Path, split: str) -> list[dict]:
    truth = read_json(export / f"{split}.coco.json")
    found = []
    for image in truth["images"]:
        result = model.predict(
            export / "images" / split / image["file_name"],
            imgsz=640,
            conf=0.001,
            iou=0.7,
            max_det=100,
            device=0,
            verbose=False,
        )[0]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            found.append(
                {
                    "image_id": image["id"],
                    "category_id": int(box.cls.item()),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf.item()),
                }
            )
    return found


def choose_threshold(truth: dict, detections: list[dict]) -> dict:
    """One common operating threshold, chosen solely on validation micro F1."""
    choices = []
    for threshold in np.arange(0.05, 0.96, 0.05):
        matrix = np.asarray(
            detection_confusion(truth, detections, float(threshold))["matrix"]
        )
        tp = float(np.trace(matrix[:-1, :-1]))
        fp = float(matrix[:, :-1].sum() - tp)
        fn = float(matrix[:-1, :].sum() - tp)
        choices.append(
            {
                "confidence": round(float(threshold), 2),
                "micro_F1_IoU50": 2 * tp / max(2 * tp + fp + fn, 1),
            }
        )
    return {
        "selected": max(choices, key=lambda x: x["micro_F1_IoU50"]),
        "curve": choices,
        "selection_split": "val",
        "caveat": "Positive-only source dataset; no deployment false-alarm estimate",
    }


def evaluate_once(root: Path, cohort: str, completed: dict, session: str) -> dict:
    from ultralytics import YOLO

    output = root / "artifacts/evaluation" / f"{session}_{cohort}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_checkpoint(root, cohort, session, completed)
    digest = sha256_file(checkpoint)
    if digest != completed["best_sha256"]:
        raise ValueError("Recorded best checkpoint has changed")
    receipt = output / "test_receipt.json"
    if receipt.exists():
        recorded = read_json(receipt)
        if recorded["checkpoint_sha256"] != digest:
            raise ValueError(
                "Test already used with another checkpoint. Do not tune against holdout."
            )
        if recorded["status"] == "completed_once_predictions_cached":
            print(f"{cohort}: using cached final evaluation")
            return {
                s: read_json(output / s / "metrics.json")["metrics"]
                for s in ("train", "val", "test")
            }
    export = root / f"data/exports/v2/{cohort}_originals"
    model = YOLO(str(checkpoint))
    val_cache = output / "val/predictions.coco.json"
    val_predictions = (
        read_json(val_cache)
        if val_cache.exists()
        else predictions(model, export, "val")
    )
    atomic_json(val_cache, val_predictions)
    val_truth = read_json(export / "val.coco.json")
    threshold_path = output / "validation_threshold.json"
    threshold = (
        read_json(threshold_path)
        if receipt.exists()
        else choose_threshold(val_truth, val_predictions)
    )
    atomic_json(threshold_path, threshold)
    # Freeze all choices BEFORE loading final test pixels.
    atomic_json(
        receipt,
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest,
            "threshold": threshold["selected"]["confidence"],
            "imgsz": 640,
            "nms_iou": 0.7,
            "prediction_confidence": 0.001,
            "max_det": 100,
            "status": "choices_locked_before_test_inference",
        },
    )
    results = {}
    for split in ("train", "val", "test"):
        truth = read_json(export / f"{split}.coco.json")
        folder = output / split
        folder.mkdir(exist_ok=True)
        cache = folder / "predictions.coco.json"
        detected = (
            read_json(cache) if cache.exists() else predictions(model, export, split)
        )
        atomic_json(folder / "predictions.coco.json", detected)
        metrics = coco_metrics(truth, detected)
        metrics["provenance"] = {
            "checkpoint_sha256": digest,
            "split": split,
            "threshold_source": "validation only",
        }
        atomic_json(folder / "metrics.json", metrics)
        confusion = detection_confusion(
            truth, detected, threshold["selected"]["confidence"]
        )
        atomic_json(folder / "confusion.json", confusion)
        plot_real_precision_recall(
            folder / "metrics.json", folder / "precision_recall.png"
        )
        plot_real_confusion(confusion, folder / "confusion.png")
        results[split] = metrics["metrics"]
    recorded = read_json(receipt)
    recorded["status"] = "completed_once_predictions_cached"
    atomic_json(receipt, recorded)
    return results


def predict_weld(
    root: Path, image_path: str | Path, cohort: str, session="baseline_20261206"
):
    """Return an Ultralytics Results object: .plot(), .boxes, .save()."""
    from ultralytics import YOLO

    completed = read_json(
        root / "artifacts/training" / f"{session}_{cohort}" / "completed.json"
    )
    checkpoint = resolve_checkpoint(root, cohort, session, completed)
    threshold = read_json(
        root
        / "artifacts/evaluation"
        / f"{session}_{cohort}"
        / "validation_threshold.json"
    )
    return YOLO(str(checkpoint)).predict(
        str(image_path),
        imgsz=640,
        conf=threshold["selected"]["confidence"],
        iou=0.7,
        max_det=100,
        verbose=False,
        device=0,
    )[0]


def benchmark_checkpoint(
    root: Path, cohort: str, session="baseline_20261206", repeats=100
) -> dict:
    """Synchronized batch-one end-to-end inference; disk decode excluded."""
    import time

    import cv2
    import matplotlib.pyplot as plt
    import torch
    from ultralytics import YOLO

    folder = root / "artifacts/evaluation" / f"{session}_{cohort}"
    receipt = folder / "latency.json"
    if receipt.exists():
        return read_json(receipt)
    completed = read_json(
        root / "artifacts/training" / f"{session}_{cohort}" / "completed.json"
    )
    threshold = read_json(folder / "validation_threshold.json")["selected"][
        "confidence"
    ]
    paths = sorted((root / f"data/exports/v2/{cohort}_originals/images/val").glob("*"))[
        :20
    ]
    images = [cv2.imread(str(path)) for path in paths]
    model = YOLO(str(resolve_checkpoint(root, cohort, session, completed)))

    def run(index):
        return model.predict(
            images[index % len(images)],
            imgsz=640,
            conf=threshold,
            iou=0.7,
            max_det=100,
            device=0,
            verbose=False,
        )

    for index in range(20):
        run(index)
    measured = []
    torch.cuda.reset_peak_memory_stats()
    for index in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(index)
        torch.cuda.synchronize()
        measured.append((time.perf_counter() - start) * 1000)
    result = {
        "cohort": cohort,
        "checkpoint_sha256": completed["best_sha256"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "warmup": 20,
        "repeats": repeats,
        "batch": 1,
        "median_ms": float(np.median(measured)),
        "p95_ms": float(np.percentile(measured, 95)),
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "samples_ms": measured,
        "scope": "preloaded validation BGR arrays; preprocessing+GPU+NMS; excludes file decode and model load",
        "caveat": "Laptop, concurrent desktop applications, not a dedicated production benchmark",
    }
    atomic_json(receipt, result)
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.hist(measured, bins=20, color="#0b6575")
    axis.axvline(result["median_ms"], color="red", label="median")
    axis.axvline(result["p95_ms"], color="orange", label="p95")
    axis.set(
        title=cohort.upper() + " | measured batch-one latency",
        xlabel="Milliseconds",
        ylabel="Runs",
    )
    axis.legend()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder / f"latency.{suffix}", dpi=180)
    plt.close(fig)
    return result


def qualitative_examples(root: Path, cohort: str, session="baseline_20261206"):
    """Fixed groups and scale-independent overlays, including very small crops."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Patch, Rectangle
    from PIL import Image

    export = root / f"data/exports/v2/{cohort}_originals"
    folder = root / "artifacts/evaluation" / f"{session}_{cohort}"
    truth = read_json(export / "test.coco.json")
    threshold = read_json(folder / "validation_threshold.json")["selected"][
        "confidence"
    ]
    examples, seen = [], set()
    for item in truth["images"]:
        if item["group_id"] not in seen:
            examples.append(item)
            seen.add(item["group_id"])
        if len(examples) == 3:
            break
    colors = ["#e63946", "#00a6a6", "#ffb703", "#9b5de5"]
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 8 if cohort == "smaw" else 3.8), layout="constrained"
    )
    records = []
    for column, item in enumerate(examples):
        path = export / "images/test" / item["file_name"]
        pixels = Image.open(path).convert("RGB")
        reference = [a for a in truth["annotations"] if a["image_id"] == item["id"]]
        result = predict_weld(root, path, cohort, session)
        predicted = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            predicted.append(
                {
                    "category_id": int(box.cls.item()),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf.item()),
                }
            )
        for row, (role, boxes) in enumerate(
            (("Ground truth", reference), ("Prediction", predicted))
        ):
            axis = axes[row, column]
            axis.imshow(pixels)
            axis.set_title(
                f"{role} | boxes={len(boxes)}\n{item['group_id']}"
                + (f" | conf >= {threshold:.2f}" if row else ""),
                fontsize=9,
            )
            axis.axis("off")
            for box in boxes:
                x, y, w, h = box["bbox"]
                class_id = box["category_id"]
                axis.add_patch(
                    Rectangle(
                        (x, y),
                        w,
                        h,
                        fill=False,
                        edgecolor=colors[class_id],
                        linewidth=1.3,
                    )
                )
                records.append(
                    {
                        "image": item["file_name"],
                        "group": item["group_id"],
                        "role": role,
                        "class_id": class_id,
                        "score": box.get("score"),
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                    }
                )
    fig.legend(
        handles=[
            Patch(facecolor=colors[c["id"]], label=c["name"])
            for c in truth["categories"]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=len(truth["categories"]),
        frameon=False,
    )
    pd.DataFrame(records).to_csv(
        folder / "test/qualitative_examples_boxes.csv", index=False
    )
    return fig
