"""Measured baseline figures and a Persian handover, generated in notebook 07."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation import coco_metrics
from .inference import resolve_checkpoint
from .io import read_json, sha256_file
from .training import atomic_json


def build_training_report(root: Path, session="baseline_20261206") -> dict:
    output = root / "artifacts/evaluation" / session
    output.mkdir(parents=True, exist_ok=True)
    rows, runs, limits = [], {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    resource_fig, resource_axes = plt.subplots(
        2, 2, figsize=(12, 7), layout="constrained"
    )
    threshold_fig, threshold_axes = plt.subplots(
        1, 2, figsize=(12, 4), layout="constrained"
    )
    class_fig, class_axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for column, cohort in enumerate(("smaw", "lohi")):
        train = root / "artifacts/training" / f"{session}_{cohort}"
        evaluation = root / "artifacts/evaluation" / f"{session}_{cohort}"
        runs[cohort] = read_json(train / "completed.json")
        bundle = root / "models/trained" / f"{session}_{cohort}"
        bundle.mkdir(parents=True, exist_ok=True)
        source_checkpoint = resolve_checkpoint(root, cohort, session, runs[cohort])
        if source_checkpoint.resolve() != (bundle / "best.pt").resolve():
            shutil.copy2(source_checkpoint, bundle / "best.pt")
        if sha256_file(bundle / "best.pt") != runs[cohort]["best_sha256"]:
            raise RuntimeError("Model bundle checksum mismatch")
        selected = read_json(evaluation / "validation_threshold.json")["selected"]
        metadata = read_json(root / f"data/exports/v2/{cohort}_originals/export.json")
        atomic_json(
            bundle / "model_card.json",
            {
                "cohort": cohort,
                "session": session,
                "model": "YOLO11n",
                "seed": 42,
                "weights_sha256": runs[cohort]["best_sha256"],
                "source_checkpoint": runs[cohort]["best"],
                "manifest_sha256": metadata["manifest_sha256"],
                "classes_in_order": metadata["classes"],
                "imgsz": 640,
                "confidence": selected["confidence"],
                "confidence_source": "validation micro F1",
                "outputs": [
                    "defect bounding boxes",
                    "uncalibrated detector confidence",
                ],
                "not_estimated": [
                    "metal grade",
                    "welding process",
                    "mechanical integrity",
                    "quality percentage",
                ],
                "evaluation": str(evaluation),
                "limitations": "positive-only data; source groups do not certify physical specimen independence",
            },
        )
        measured = {
            s: read_json(evaluation / s / "metrics.json")
            for s in ("train", "val", "test")
        }
        for split, result in measured.items():
            rows.append({"cohort": cohort, "split": split, **result["metrics"]})
        keys = [k for k in measured["test"]["metrics"] if k in ("AP50_95", "AP50")]
        x = np.arange(3)
        for offset, key in enumerate(keys):
            values = [measured[s]["metrics"][key] for s in measured]
            axes[column].bar(x + (offset - 0.5) * 0.32, values, width=0.32, label=key)
        axes[column].set(
            xticks=x,
            xticklabels=list(measured),
            ylim=(0, 1),
            ylabel="Official COCO AP",
            title=cohort.upper() + " | identical inference settings",
        )
        axes[column].legend()
        records = [
            json.loads(line)
            for line in (train / "resources.jsonl").read_text().splitlines()
        ]
        resources = pd.DataFrame(records)
        resource_axes[0, column].plot(resources.epoch, resources.temperature_C)
        resource_axes[0, column].axhline(
            85, color="red", linestyle="--", label="stop threshold"
        )
        resource_axes[0, column].set(
            title=cohort.upper(), xlabel="Epoch", ylabel="GPU temperature (C)"
        )
        resource_axes[0, column].legend()
        resource_axes[1, column].plot(
            resources.epoch, resources.free_MiB, label="free device memory"
        )
        resource_axes[1, column].plot(
            resources.epoch, resources.reserved_MiB, label="PyTorch reserved"
        )
        resource_axes[1, column].set(xlabel="Epoch", ylabel="MiB")
        resource_axes[1, column].legend()
        limits[cohort] = {
            "maximum_epoch_end_temperature_C": int(resources.temperature_C.max()),
            "minimum_epoch_end_free_MiB": int(resources.free_MiB.min()),
            "maximum_epoch_end_reserved_MiB": int(resources.reserved_MiB.max()),
        }
        threshold = read_json(evaluation / "validation_threshold.json")
        threshold_axes[column].plot(
            [v["confidence"] for v in threshold["curve"]],
            [v["micro_F1_IoU50"] for v in threshold["curve"]],
            marker="o",
        )
        threshold_axes[column].axvline(
            threshold["selected"]["confidence"], color="red", linestyle="--"
        )
        threshold_axes[column].set(
            title=cohort.upper() + " | validation only",
            xlabel="Confidence threshold",
            ylabel="Detection micro F1 at IoU 0.50",
            ylim=(0, 1),
        )
        classes = measured["test"]["per_class_AP"]
        class_axes[column].barh(list(classes), list(classes.values()))
        class_axes[column].set(
            xlim=(0, 1), xlabel="Test COCO AP50:95", title=cohort.upper()
        )
    figures = {
        "generalization": fig,
        "resources": resource_fig,
        "validation_threshold": threshold_fig,
        "test_per_class_AP": class_fig,
    }
    for name, figure in figures.items():
        for extension in ("png", "pdf", "svg"):
            figure.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False)
    # Descriptive, pre-existing acquisition strata; no retuning from test results.
    lohi_truth = read_json(root / "data/exports/v2/lohi_originals/test.coco.json")
    lohi_predictions = read_json(
        root / "artifacts/evaluation" / f"{session}_lohi/test/predictions.coco.json"
    )
    slices = []
    for resolution in ("high", "low"):
        images = [
            im
            for im in lohi_truth["images"]
            if f"{resolution}_resolution" in im["source_id"]
        ]
        ids = {im["id"] for im in images}
        if not ids:
            continue
        annotations = [a for a in lohi_truth["annotations"] if a["image_id"] in ids]
        truth = {**lohi_truth, "images": images, "annotations": annotations}
        detected = [a for a in lohi_predictions if a["image_id"] in ids]
        metrics = coco_metrics(truth, detected)
        slices.append(
            {
                "resolution": resolution,
                "images": len(images),
                "groups": len({im["group_id"] for im in images}),
                "categories_present": len({a["category_id"] for a in annotations}),
                "AP50_95": metrics["metrics"]["AP50_95"],
                "AP50": metrics["metrics"]["AP50"],
            }
        )
        atomic_json(output / f"lohi_{resolution}_resolution_test.json", metrics)
    pd.DataFrame(slices).to_csv(output / "resolution_slices.csv", index=False)
    report = {
        "session": session,
        "model": "YOLO11n",
        "seed": 42,
        "runs": runs,
        "epoch_end_resource_samples": limits,
        "metrics": rows,
        "resolution_slices": slices,
        "limitations": [
            "one seed; no claim of best model",
            "positive-only source datasets",
            "no certified healthy cohort",
            "source groups are not certified physical specimen IDs",
            "test must not be used for further tuning",
            "confidence is not weld quality percent",
        ],
    }
    atomic_json(output / "summary.json", report)
    lines = [
        "گزارش baseline واقعی — YOLO11n / seed=42",
        "=" * 60,
        "آموزش و ارزیابی از نوت‌بوک‌های 06 و 07 اجرا شده‌اند.",
        "محیط CUDA: .venv-train؛ نسخه‌ها در requirements-training-lock.txt.",
        "تست بازیابی: توقف عمدی پس از epoch اول و ادامه با optimizer از epoch دوم موفق بوده است.",
        "train برای گرادیان؛ validation برای best.pt / early stopping و confidence؛ test پس از قفل انتخاب‌ها.",
        "بازاجرای نوت‌بوک از checkpoint ادامه می‌دهد یا نتیجهٔ ذخیره‌شده را بازمی‌خواند.",
        "",
        table.to_string(index=False),
        "",
    ]
    lines += [
        "LoHi — تفکیک توصیفی بر اساس وضوح منبع:",
        pd.DataFrame(slices).to_string(index=False),
        "توزیع کلاس و بلوک ثبت در این دو گروه متفاوت است؛ این مقایسه اثر علّی دوربین را نشان نمی‌دهد.",
        "",
    ]
    for cohort, run in runs.items():
        lines += [
            f"{cohort}: epochs={run['epochs_completed']}; batch={run['batch']}",
            "وزن منتخب: " + run["best"],
            "بازیابی: " + run["recovery"],
            "پایش انتهای epoch: " + json.dumps(limits[cohort]),
            "",
        ]
    lines += [
        "معنی نتایج و محدودیت:",
        "AP تشخیص کادر عیب را می‌سنجد؛ accuracy یا درصد خوب‌بودن جوش نیست.",
        "فاصله train و validation/test نشانهٔ تعمیم است؛ عدم حفظ‌کردن داده‌ها قابل تضمین نیست.",
        "داده‌ها positive-only هستند؛ نرخ هشدار کاذب روی جوش سالم صنعتی هنوز معلوم نیست.",
        "گروه‌های SMAW عکس مبدأ و LoHi بلوک ثبت‌اند؛ جدایی قطعهٔ فیزیکی در همهٔ منابع اثبات نشده است.",
        "این اجرای یک seed است. برای ادعای پژوهشی قوی، چند seed، دادهٔ مستقل و قطعات شناسه‌دار لازم‌اند.",
        "اعداد مقاله‌ها با split جدید و این پروتکل لزوماً قابل مقایسهٔ مستقیم نیستند.",
        "برای ادامهٔ انتخاب مدل از validation یا cross-validation گروهی استفاده شود؛ test جاری برای تنظیم مجدد نیست.",
        "برای استفادهٔ جدید سلول پایانی 07 و predict_weld را ببینید؛ دامنه smaw یا lohi باید مشخص باشد.",
        "همهٔ جزئیات checkpoint، تنظیمات، SHA256، منابع، لاگ و CSV واقعی در artifacts هستند.",
    ]
    (root / "docs/TRAINING_RESULTS_FA.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    html = (root / "START_HERE.html").read_text(encoding="utf-8")
    html = html.replace(
        "این خروجی شامل نتیجه آموزش مدل نیست.",
        "دو baseline واقعی YOLO11n آموزش دیده‌اند؛ گزارش و وزن‌ها در بخش آموزش در دسترس‌اند.",
    )
    marker = '<section id="training-baseline">'
    if marker not in html:
        section = (
            marker
            + '<h2>آموزش واقعی و استفاده از مدل</h2><p><a href="docs/TRAINING_RESULTS_FA.txt">گزارش نتایج و محدودیت‌ها</a> · <a href="notebooks/06_safe_baseline_training.ipynb">نوت‌بوک آموزش و بازیابی</a> · <a href="notebooks/07_evaluation_and_inference.ipynb">ارزیابی و عکس جدید</a></p>'
        )
        section += table.to_html(index=False, float_format=lambda x: f"{x:.4f}")
        section += (
            "<p>AP درصد کیفیت جوش نیست. test برای تنظیم مجدد مدل استفاده نشود.</p>"
        )
        for name in figures:
            section += f'<a href="artifacts/evaluation/{session}/{name}.png"><img src="artifacts/evaluation/{session}/{name}.png" alt="{name}"></a>'
        section += "</section>"
        html = html.replace("</main>", section + "</main>")
        (root / "START_HERE.html").write_text(html, encoding="utf-8")
    readme = (root / "README.rst").read_text(encoding="utf-8")
    readme = readme.replace(
        "No detector trained.",
        "Two YOLO11n baselines trained; see docs/TRAINING_RESULTS_FA.txt.",
    )
    readme = readme.replace("six executed notebooks", "eight executed notebooks")
    readme = readme.replace(
        "GPU training dependencies are optional and have not been installed or benchmarked.",
        "GPU environment: .venv-train, requirements-training-lock.txt. Run scripts/run_training_notebooks.py to resume or reuse cached results.",
    )
    (root / "README.rst").write_text(readme, encoding="utf-8")
    memory = root / "RESUME_AI.txt"
    text = memory.read_text(encoding="utf-8").replace(
        "No ML detector trained yet. Evaluation utilities verified using unit-test fixtures only.",
        f"Two real YOLO11n baselines trained in notebook06; official COCO train/val/test evaluated in notebook07. Read artifacts/evaluation/{session}/summary.json and docs/TRAINING_RESULTS_FA.txt. Do not tune against exposed test.",
    )
    text += "\nTraining environment .venv-train: local PyTorch2.5.1+cu121 and torchvision0.20.1+cu121 copied into isolated project venv; actual CUDA and NMS verified. Pip check passed. Never overwrite executed training notebooks via --build-only.\n"
    memory.write_text(text, encoding="utf-8")
    return report
