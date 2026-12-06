"""Real-prediction evaluation; no placeholder scores or synthetic learning curves."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from copy import deepcopy
import io

import numpy as np


def detection_confusion(
    ground_truth: dict,
    detections: list[dict],
    confidence: float,
    iou_threshold: float = 0.5,
) -> dict:
    """Class-agnostic IoU matching for a fixed-threshold diagnostic matrix.

    Rows are ground truth; columns are predictions. The last row/column are
    unmatched predictions/ground truth. This is separate from official COCO AP.
    Select confidence on validation data before using this diagnostic on test.
    """
    categories = sorted(ground_truth["categories"], key=lambda c: c["id"])
    category_index = {category["id"]: i for i, category in enumerate(categories)}
    background = len(categories)
    matrix = np.zeros((background + 1, background + 1), dtype=int)
    for image in ground_truth["images"]:
        truth = [a for a in ground_truth["annotations"] if a["image_id"] == image["id"]]
        predicted = [
            a
            for a in detections
            if a["image_id"] == image["id"] and a["score"] >= confidence
        ]
        candidates = []
        for i, a in enumerate(truth):
            ax, ay, aw, ah = a["bbox"]
            for j, b in enumerate(predicted):
                bx, by, bw, bh = b["bbox"]
                intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
                    0, min(ay + ah, by + bh) - max(ay, by)
                )
                union = aw * ah + bw * bh - intersection
                iou = intersection / union if union > 0 else 0
                if iou >= iou_threshold:
                    candidates.append((iou, i, j))
        used_truth, used_predicted = set(), set()
        for _, i, j in sorted(candidates, reverse=True):
            if i in used_truth or j in used_predicted:
                continue
            matrix[
                category_index[truth[i]["category_id"]],
                category_index[predicted[j]["category_id"]],
            ] += 1
            used_truth.add(i)
            used_predicted.add(j)
        for i, a in enumerate(truth):
            if i not in used_truth:
                matrix[category_index[a["category_id"]], background] += 1
        for j, a in enumerate(predicted):
            if j not in used_predicted:
                matrix[background, category_index[a["category_id"]]] += 1
    return {
        "matrix": matrix.tolist(),
        "labels": [c["name"] for c in categories] + ["background"],
        "rows": "ground_truth",
        "columns": "predicted",
        "confidence": confidence,
        "iou_threshold": iou_threshold,
    }


def coco_metrics(ground_truth: dict, detections: list[dict]) -> dict:
    """Official pycocotools bbox metrics, class AP and retained PR tensor.

    Requires optional evaluation dependencies. An empty prediction list is a real
    all-missed evaluation, not a missing-results placeholder.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not ground_truth.get("annotations"):
        raise ValueError("No ground-truth objects: AP is undefined for this cohort")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        truth = COCO()
        truth.dataset = deepcopy(ground_truth)
        truth.createIndex()
        if detections:
            predicted = truth.loadRes(detections)
        else:
            predicted = COCO()
            predicted.dataset = {
                "images": deepcopy(ground_truth["images"]),
                "categories": deepcopy(ground_truth["categories"]),
                "annotations": [],
            }
            predicted.createIndex()
        evaluator = COCOeval(truth, predicted, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = [
        "AP50_95",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR1",
        "AR10",
        "AR100",
        "AR_small",
        "AR_medium",
        "AR_large",
    ]
    metrics = {
        name: (float(value) if value >= 0 else None)
        for name, value in zip(names, evaluator.stats)
    }
    per_class = {}
    precision = evaluator.eval["precision"]
    for index, category_id in enumerate(evaluator.params.catIds):
        category = next(
            category
            for category in ground_truth["categories"]
            if category["id"] == category_id
        )
        valid = precision[:, :, index, 0, -1]
        valid = valid[valid >= 0]
        per_class[category["name"]] = float(valid.mean()) if valid.size else None
    return {
        "metrics": metrics,
        "per_class_AP": per_class,
        "precision_tensor": precision.tolist(),
        "recall_thresholds": evaluator.params.recThrs.tolist(),
        "iou_thresholds": evaluator.params.iouThrs.tolist(),
        "max_detections": list(evaluator.params.maxDets),
        "summary": output.getvalue(),
    }


def group_bootstrap(
    ground_truth: dict,
    detections: list[dict],
    samples: int = 1000,
    seed: int = 42,
    scorer: Callable = coco_metrics,
) -> dict:
    """Resample source groups with replacement, remapping duplicated image identities."""
    groups = sorted({image["group_id"] for image in ground_truth["images"]})
    if len(groups) < 2:
        raise ValueError("At least two independent groups are required for an interval")
    truth_by_image = {}
    predicted_by_image = {}
    for annotation in ground_truth["annotations"]:
        truth_by_image.setdefault(annotation["image_id"], []).append(annotation)
    for detection in detections:
        predicted_by_image.setdefault(detection["image_id"], []).append(detection)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        selected = rng.choice(groups, size=len(groups), replace=True)
        sampled_truth = {
            "info": {},
            "images": [],
            "annotations": [],
            "categories": deepcopy(ground_truth["categories"]),
        }
        sampled_predictions = []
        for group in selected:
            for image in ground_truth["images"]:
                if image["group_id"] != group:
                    continue
                new_id = len(sampled_truth["images"]) + 1
                sampled_truth["images"].append({**image, "id": new_id})
                for annotation in truth_by_image.get(image["id"], []):
                    sampled_truth["annotations"].append(
                        {
                            **annotation,
                            "id": len(sampled_truth["annotations"]) + 1,
                            "image_id": new_id,
                        }
                    )
                sampled_predictions.extend(
                    {**prediction, "image_id": new_id}
                    for prediction in predicted_by_image.get(image["id"], [])
                )
        if sampled_truth["annotations"]:
            values.append(
                scorer(sampled_truth, sampled_predictions)["metrics"]["AP50_95"]
            )
    if not values:
        raise ValueError("No bootstrap draw contained ground truth")
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "metric": "AP50_95",
        "ci95": [float(low), float(high)],
        "resampling_unit": "source_group",
        "groups": len(groups),
        "draws_requested": samples,
        "draws_valid": len(values),
        "seed": seed,
        "limitation": "Bootstrap test uncertainty does not replace variation across retraining seeds or unverified specimen identities.",
    }
