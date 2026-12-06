"""Percentage detection scores from cached, validation-threshold confusion counts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import read_json
from .training import atomic_json


def scores_from_confusion(confusion: dict) -> dict:
    matrix = np.asarray(confusion["matrix"], dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or np.any(matrix < 0):
        raise ValueError("Expected a nonnegative square confusion matrix")
    names = confusion["labels"][:-1]
    if matrix.shape[0] != len(names) + 1 or matrix[-1, -1] != 0:
        raise ValueError("Detection background is unmatched boxes, not true negatives")

    def measures(tp, fp, fn):
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        return {
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "precision_percent": 100 * precision,
            "recall_percent": 100 * recall,
            "F1_percent": 100 * f1,
        }

    per_class = {}
    for i, name in enumerate(names):
        tp = int(matrix[i, i])
        per_class[name] = measures(
            tp, int(matrix[:, i].sum()) - tp, int(matrix[i, :].sum()) - tp
        )
    total_tp = sum(v["TP"] for v in per_class.values())
    total_fp = sum(v["FP"] for v in per_class.values())
    total_fn = sum(v["FN"] for v in per_class.values())
    return {
        "micro": measures(total_tp, total_fp, total_fn),
        "per_class": per_class,
        "macro_F1_percent": float(
            np.mean([v["F1_percent"] for v in per_class.values()])
        ),
        "confidence": confusion["confidence"],
        "iou_threshold": confusion["iou_threshold"],
        "accuracy": None,
        "accuracy_reason": "Object detection has no defined count of true-negative boxes",
        "matching": "Cached class-agnostic greedy IoU matching; wrong class counts as both FP and FN",
        "zero_division": 0,
    }


def build_percentage_report(root: Path, session="baseline_20261206") -> pd.DataFrame:
    output = root / "artifacts/evaluation" / session
    output.mkdir(parents=True, exist_ok=True)
    rows, class_rows = [], []
    for cohort in ("smaw", "lohi"):
        folder = root / "artifacts/evaluation" / f"{session}_{cohort}"
        threshold = read_json(folder / "validation_threshold.json")["selected"][
            "confidence"
        ]
        for split in ("train", "val", "test"):
            confusion = read_json(folder / split / "confusion.json")
            assert confusion["confidence"] == threshold
            measured = scores_from_confusion(confusion)
            atomic_json(folder / split / "percentage_scores.json", measured)
            ap = read_json(folder / split / "metrics.json")["metrics"]
            rows.append(
                {
                    "cohort": cohort,
                    "split": split,
                    **measured["micro"],
                    "macro_F1_percent": measured["macro_F1_percent"],
                    "AP50_percent": 100 * ap["AP50"],
                    "AP50_95_percent": 100 * ap["AP50_95"],
                    "confidence": threshold,
                    "IoU": measured["iou_threshold"],
                }
            )
            class_rows.extend(
                {"cohort": cohort, "split": split, "class": name, **values}
                for name, values in measured["per_class"].items()
            )
    table, classes = pd.DataFrame(rows), pd.DataFrame(class_rows)
    table.to_csv(output / "percentage_scores.csv", index=False)
    classes.to_csv(output / "per_class_percentage_scores.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for axis, cohort in zip(axes, ("smaw", "lohi")):
        selected = table[table.cohort == cohort].set_index("split")
        x = np.arange(3)
        for offset, (split, color) in enumerate(
            (("train", "#e18a34"), ("val", "#007c91"), ("test", "#9254a4"))
        ):
            values = [
                selected.loc[split, k]
                for k in ("precision_percent", "recall_percent", "F1_percent")
            ]
            bars = axis.bar(
                x + (offset - 1) * 0.25, values, width=0.25, label=split, color=color
            )
            axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        axis.set(
            xticks=x,
            xticklabels=["Precision", "Recall", "F1"],
            ylim=(0, 105),
            ylabel="Percent | diagnostic IoU 0.50",
            title=f"{cohort.upper()} | validation-selected confidence",
        )
        axis.legend()
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"percentage_scores.{extension}", dpi=180, bbox_inches="tight"
        )
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for axis, cohort in zip(axes, ("smaw", "lohi")):
        selected = classes[(classes.cohort == cohort) & (classes.split == "test")]
        bars = axis.barh(selected["class"], selected.F1_percent, color="#007c91")
        axis.bar_label(bars, fmt="%.1f%%", padding=3)
        axis.set(
            xlim=(0, 105),
            xlabel="Test F1 (%) at fixed IoU/confidence",
            title=cohort.upper(),
        )
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"per_class_F1.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    notes = [
        "معیارهای درصدی تشخیص کادر عیب — از پیش‌بینی‌های ذخیره‌شده، بدون آموزش یا تنظیم مجدد",
        table.to_string(index=False),
        "",
        "Precision: سهم کادرهای اعلام‌شده که کلاس و مکان درست دارند.",
        "Recall: سهم عیوب مرجع که با کلاس درست و IoU حداقل 0.50 یافته شده‌اند.",
        "F1 میانگین هارمونیک Precision و Recall است؛ micro از مجموع TP/FP/FN همهٔ کلاس‌ها محاسبه شده است.",
        "تشخیص کلاس اشتباه، یک FP برای کلاس پیش‌بینی و یک FN برای کلاس مرجع است.",
        "آستانه‌ها قبلاً فقط روی validation انتخاب شده‌اند: SMAW=0.45 و LoHi=0.25.",
        "این F1 تشخیصی با تطبیق greedyِ ماتریس موجود محاسبه شده است؛ AP جداگانه با COCO رسمی محاسبه می‌شود.",
        "Accuracy معمولی تعریف نشده، چون تعداد کادرهای true-negative در تشخیص شیء تعریف مشخصی ندارد.",
        "F1/Recall/AP درصد کیفیت فیزیکی جوش یا احتمال سلامت آن نیستند. دادهٔ سالم تأییدشده برای نرخ هشدار کاذب صنعتی لازم است.",
    ]
    (root / "docs/PERCENTAGE_METRICS_FA.txt").write_text(
        "\n".join(notes) + "\n", encoding="utf-8"
    )
    return table
