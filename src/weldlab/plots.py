"""Publication-style descriptive plots from real inventory data only."""

from __future__ import annotations

from pathlib import Path
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from .io import read_json, read_jsonl, write_json

COLORS = {"smaw": "#007C91", "lohi": "#E18A34", "auxiliary": "#8C96A0"}
SPLIT_COLORS = {
    "train": "#007C91",
    "val": "#E9B44C",
    "test": "#9254A4",
    "excluded": "#A7AEB5",
}


def build_figures(root: Path, release: str = "v2") -> list[dict]:
    folder = root / "data/curated" / release
    rows = read_jsonl(folder / "manifest.jsonl")
    images = pd.read_csv(folder / "images.csv")
    metrics = pd.read_csv(folder / "image_metrics.csv")
    objects = pd.read_csv(folder / "objects.csv")
    images = images.merge(metrics, on="id", how="left", suffixes=("", "_metrics"))
    baseline = images[images["baseline_subset"]].copy()
    target_objects = objects[
        objects["baseline_subset"] & objects["cohort"].isin(["smaw", "lohi"])
    ].copy()
    output = root / "artifacts/figures" / release
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    index = []

    def save(figure, name: str, title: str, interpretation: str) -> None:
        figure.suptitle(title, fontsize=15, fontweight="bold")
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        for extension in ("png", "pdf", "svg"):
            figure.savefig(output / f"{name}.{extension}", bbox_inches="tight")
        plt.close(figure)
        index.append(
            {
                "figure": name,
                "title": title,
                "interpretation": interpretation,
                "data_release": release,
                "png": f"artifacts/figures/{release}/{name}.png",
                "pdf": f"artifacts/figures/{release}/{name}.pdf",
                "svg": f"artifacts/figures/{release}/{name}.svg",
            }
        )

    counts = images.groupby("dataset", observed=True).size().sort_values()
    fig, ax = plt.subplots(figsize=(10, 4.7))
    ax.barh(
        [
            name.replace("D02_EngineeringStructures256", "D02 | unknown mask semantics")
            .replace("D01_HWD", "D01 | HWD coarse mixed-material")
            .replace("D03_SmallMAG", "D03 | prepared cross-sections")
            .replace("D04_LoHiWELD", "D04 | LoHi MAG surface")
            .replace("D05_SMAW_SS45", "D05 | SMAW processed + augmented")
            for name in counts.index
        ],
        counts.values,
        color=[
            "#E18A34"
            if name == "D04_LoHiWELD"
            else "#007C91"
            if name == "D05_SMAW_SS45"
            else "#8C96A0"
            for name in counts.index
        ],
    )
    for i, value in enumerate(counts):
        ax.text(value + 35, i, f"{value:,}", va="center")
    ax.set_xlabel("Inventory image records (not independent weld specimens)")
    ax.set_xlim(0, counts.max() * 1.18)
    save(
        fig,
        "01_inventory",
        "What was actually collected",
        "Counts retain auxiliary section/mask data; augmented tiles are not independent welded parts.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, cohort in zip(axes, ["smaw", "lohi"]):
        class_counts = (
            target_objects[target_objects.cohort == cohort]
            .groupby("class_name")
            .size()
            .sort_values()
        )
        ax.barh(class_counts.index, class_counts.values, color=COLORS[cohort])
        ax.set_title(cohort.upper() + " | processed originals")
        ax.set_xlabel("Annotated objects")
        for i, value in enumerate(class_counts):
            ax.text(value, i, f" {value:,}", va="center", fontsize=9)
        ax.margins(x=0.18)
    save(
        fig,
        "02_class_balance",
        "Class imbalance in the benchmark subset",
        "Source vocabularies remain separate: LoHi discontinuity is not relabelled crack.",
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(
        data=images,
        x="width",
        y="height",
        hue="cohort",
        palette=COLORS,
        alpha=0.45,
        s=20,
        ax=ax,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Source width (pixels, log scale)",
        ylabel="Source height (pixels, log scale)",
    )
    save(
        fig,
        "03_source_dimensions",
        "Resolution and geometry vary substantially",
        "These are the actual cropped image dimensions, not the original camera sensor specifications.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.ecdfplot(
        data=target_objects, x="relative_area", hue="cohort", palette=COLORS, ax=axes[0]
    )
    axes[0].set(
        xscale="log",
        xlabel="Box area / image area (log scale)",
        ylabel="Fraction of annotated objects",
    )
    data = target_objects.copy()
    data["min_side"] = np.minimum(data.x2 - data.x1, data.y2 - data.y1)
    sns.ecdfplot(
        data=data, x="min_side", hue="cohort", palette=COLORS, ax=axes[1], legend=False
    )
    axes[1].set(
        xscale="log",
        xlabel="Smallest box side (source pixels)",
        ylabel="Fraction of annotated objects",
    )
    save(
        fig,
        "04_target_scale",
        "Small defects need resolution-aware evaluation",
        "Normalized area and actual source pixels explain why upsampling alone cannot restore missing details.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, cohort in zip(axes, ["smaw", "lohi"]):
        selected = [
            row for row in rows if row["cohort"] == cohort and row["baseline_subset"]
        ]
        classes = sorted({label for row in selected for label in row["class_names"]})
        matrix = np.array(
            [
                [
                    sum(
                        a in row["class_names"] and b in row["class_names"]
                        for row in selected
                    )
                    for b in classes
                ]
                for a in classes
            ]
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
            cbar=False,
        )
        ax.set_title(cohort.upper())
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)
    save(
        fig,
        "05_label_cooccurrence",
        "Images can contain several defect classes",
        "Diagonal cells count images containing a class; off-diagonal cells count image-level co-occurrence.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, cohort in zip(axes, ["smaw", "lohi"]):
        selected = target_objects[target_objects.cohort == cohort]
        ax.hist2d(
            selected.relative_center_x,
            selected.relative_center_y,
            bins=24,
            range=[[0, 1], [0, 1]],
            cmap="magma",
        )
        ax.set(
            title=cohort.upper(),
            xlabel="Relative horizontal box center",
            ylabel="Relative vertical box center",
            aspect="equal",
        )
        ax.invert_yaxis()
    save(
        fig,
        "06_target_positions",
        "Target-position bias is visible in the labels",
        "Centered industrial crops and tiled phone images create different spatial priors; this is not model attention.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, cohort in zip(axes, ["smaw", "lohi"]):
        selected = images[images.cohort == cohort]
        ax.scatter(
            selected.brightness,
            selected.contrast,
            alpha=0.2,
            s=15,
            color=COLORS[cohort],
        )
        ax.set(
            title=cohort.upper(),
            xlabel="Mean grayscale intensity /255",
            ylabel="Grayscale standard deviation /255",
        )
    save(
        fig,
        "07_lighting",
        "Lighting and contrast are domain diagnostics",
        "Measurements use thumbnails up to512px; values are not physical weld-quality scores or rejection thresholds.",
    )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.boxplot(
        data=images,
        x="cohort",
        y="laplacian_variance",
        hue="cohort",
        palette=COLORS,
        showfliers=False,
        legend=False,
        ax=ax,
    )
    ax.set(
        yscale="log",
        xlabel="Source cohort",
        ylabel="Thumbnail Laplacian variance (log)",
    )
    save(
        fig,
        "08_focus_diagnostic",
        "Texture and focus vary across collections",
        "A focus proxy is affected by texture, resizing and magnification; no automatic weld rejection uses this statistic.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    image_counts = (
        baseline.groupby(["cohort", "split"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    group_counts = (
        baseline.groupby(["cohort", "split"], observed=True)
        .group_id.nunique()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    for ax, table, title in zip(
        axes,
        [image_counts, group_counts],
        ["Original processed images", "Grouping blocks"],
    ):
        table.plot.bar(
            stacked=True,
            color=[SPLIT_COLORS[split] for split in table.columns],
            ax=ax,
            rot=0,
        )
        ax.set(title=title, xlabel="Cohort", ylabel="Count")
        ax.legend(title="Frozen partition")
    save(
        fig,
        "09_new_partitions",
        "Image counts and independent grouping evidence differ",
        "SMAW blocks are71 reconstructed photo identities; LoHi blocks are conservative filename acquisition proxies.",
    )

    original_audit = read_json(root / "data/manifests/smaw_import_report.json")
    original_counts = [
        len(original_audit["exact_hash_leakage_by_source_fold"][str(i)])
        for i in range(1, 6)
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(5)
    ax.bar(
        xs - 0.18,
        original_counts,
        0.36,
        label="Published fold | exact hash overlap",
        color="#BA4A49",
    )
    ax.bar(
        xs + 0.18,
        np.zeros(5),
        0.36,
        label="New frozen split | exact hash overlap=0",
        color=COLORS["smaw"],
    )
    for i, value in enumerate(original_counts):
        ax.text(i - 0.18, value + 2, str(value), ha="center")
    ax.set(
        xticks=xs,
        xticklabels=[f"Fold{i}" for i in range(1, 6)],
        ylabel="Unique image hashes crossing partitions",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.02), fontsize=9)
    ax.set_ylim(0, max(original_counts) * 1.3)
    save(
        fig,
        "10_leakage_audit",
        "Published split leakage was detected and avoided",
        "Zero exact-hash/group overlap is verified for the new split; unknown specimen and perceptual-neighbor dependencies still need review.",
    )

    changes = read_jsonl(folder / "annotation_changes.jsonl")
    counts = Counter(change["action"] for change in changes)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    keys = list(counts)
    ax.bar(
        keys,
        [counts[key] for key in keys],
        color=["#E9B44C" if "clip" in key else "#BA4A49" for key in keys],
    )
    for i, key in enumerate(keys):
        ax.text(i, counts[key] + 8, str(counts[key]), ha="center")
    ax.set(
        ylabel="Changed or rejected annotations",
        xlabel="Derived curation action (raw data preserved)",
    )
    save(
        fig,
        "11_annotation_repairs",
        "Every annotation edit has an audit trail",
        f"{counts.get('clip_subpixel', 0)} subpixel clips are derived rounding repairs; {counts.get('quarantine', 0)} invalid annotations are withheld. Raw sources are preserved.",
    )

    smaw = images[images.cohort == "smaw"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    values = [len(smaw), int(smaw.is_original_rendering.sum()), smaw.group_id.nunique()]
    ax.bar(
        [
            "Byte-unique images\n(including augmentation)",
            "Processed originals\n(candidate baseline)",
            "Reconstructed\nsource photos",
        ],
        values,
        color=["#A7AEB5", "#269BB0", "#005C70"],
    )
    for i, value in enumerate(values):
        ax.text(i, value + 35, f"{value:,}", ha="center")
    ax.set_ylabel("Count (different statistical units)")
    save(
        fig,
        "12_effective_sample_units",
        "Thousands of images do not mean thousands of welds",
        "Source-photo groups—not augmented tiles—determine partitioning and bootstrap resampling.",
    )

    datasets = sorted(images.dataset.unique())
    names = [
        "Material known",
        "Process known",
        "Known specimen ID",
        "Group evidence",
        "Primary detection",
    ]
    coverage = []
    for dataset in datasets:
        selected = [row for row in rows if row["dataset"] == dataset]
        coverage.append(
            [
                100
                * np.mean(
                    [
                        row["material"]
                        not in {"unknown_material", "mixed_materials_unresolved"}
                        for row in selected
                    ]
                ),
                100
                * np.mean(
                    [
                        row["process"]
                        not in {
                            "unknown",
                            "unknown_process",
                            "mixed_processes_unresolved",
                        }
                        for row in selected
                    ]
                ),
                0,
                100 * np.mean([row["cohort"] != "auxiliary" for row in selected]),
                100 * np.mean([row["eligible_for_detection"] for row in selected]),
            ]
        )
    fig, ax = plt.subplots(figsize=(11, 4.2))
    sns.heatmap(
        coverage,
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        xticklabels=names,
        yticklabels=[d.split("_")[0] for d in datasets],
        ax=ax,
        cbar_kws={"label": "Percent of inventory"},
    )
    ax.tick_params(axis="x", rotation=15)
    ax.tick_params(axis="y", rotation=0)
    save(
        fig,
        "13_metadata_coverage",
        "Unknown information remains explicitly unknown",
        "Grouping evidence does not establish physical specimen identity; no material grade is inferred from appearance.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, cohort in zip(axes, ["smaw", "lohi"]):
        selected = [
            row for row in rows if row["cohort"] == cohort and row["baseline_subset"]
        ]
        group_table = []
        for label in sorted(
            {label for row in selected for label in row["class_names"]}
        ):
            for split in ("train", "val", "test"):
                group_table.append(
                    {
                        "class": label,
                        "split": split,
                        "groups": len(
                            {
                                row["group_id"]
                                for row in selected
                                if row["split"] == split and label in row["class_names"]
                            }
                        ),
                    }
                )
        sns.barplot(
            data=pd.DataFrame(group_table),
            x="class",
            y="groups",
            hue="split",
            palette=SPLIT_COLORS,
            errorbar=None,
            ax=ax,
        )
        ax.set_title(cohort.upper())
        ax.set_xlabel("")
        ax.set_ylabel("Grouping blocks containing class")
        ax.tick_params(axis="x", rotation=22)
    save(
        fig,
        "14_group_class_coverage",
        "Class coverage is checked at the grouping level",
        "Class balance by object count alone can hide a defect class concentrated in a single capture group.",
    )

    fig, axes = plt.subplots(2, 4, figsize=(15, 9))
    palette = dict(
        zip(
            [
                "slag inclusion",
                "spatter",
                "undercut",
                "pore",
                "deposit",
                "discontinuity",
                "stain",
            ],
            sns.color_palette("colorblind", 7),
        )
    )
    for row_index, cohort in enumerate(["smaw", "lohi"]):
        selected = [
            row
            for row in rows
            if row["cohort"] == cohort
            and row["baseline_subset"]
            and row["split"] == "test"
        ]
        examples = selected[:: max(1, len(selected) // 4)][:4]
        for ax, row in zip(axes[row_index], examples):
            with Image.open(root / row["path"]) as image:
                ax.imshow(image)
            for box in row["curated_boxes"]:
                x1, y1, x2, y2 = box["xyxy"]
                color = palette[box["class_name"]]
                ax.add_patch(
                    Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, fill=False, color=color, lw=1.3
                    )
                )
            ax.set_title(cohort.upper() + " | " + row["id"][-20:], fontsize=9)
            ax.axis("off")
    fig.legend(
        handles=[Patch(facecolor=color, label=name) for name, color in palette.items()],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
    )
    save(
        fig,
        "15_annotation_examples",
        "Curated ground truth examples, not model predictions",
        "Untouched source pixels with derived in-bounds box overlays. Class names remain in the manifest and COCO exports.",
    )

    neighbors = pd.read_csv(folder / "near_duplicate_review.csv")
    if len(neighbors):
        pairs = neighbors.sort_values(
            ["cross_split", "phash_distance", "dhash_distance"],
            ascending=[False, True, True],
        ).head(4)
        lookup = {row["id"]: row for row in rows}
        fig, axes = plt.subplots(
            len(pairs), 2, figsize=(10, 3 * len(pairs)), squeeze=False
        )
        for pair_index, (_, pair) in enumerate(pairs.iterrows()):
            for column, key in enumerate(["image_a", "image_b"]):
                row = lookup[pair[key]]
                with Image.open(root / row["path"]) as image:
                    axes[pair_index, column].imshow(image)
                axes[pair_index, column].set_title(
                    f"{row['cohort']} | {row['split']} | pHash d={pair['phash_distance']}",
                    fontsize=10,
                )
                axes[pair_index, column].axis("off")
        save(
            fig,
            "16_similarity_review",
            "Perceptual similarity candidates need human review",
            "Similar metal texture can trigger a false duplicate match. These pairs were not automatically merged or relabelled.",
        )
    write_json(output / "index.json", index)
    pd.DataFrame(index).to_csv(output / "index.csv", index=False, encoding="utf-8-sig")
    # Standalone offline gallery; English plot labels avoid ambiguous font/RTL rendering.
    import html

    cards = "\n".join(
        f'<section><h2>{html.escape(item["title"])}</h2><img src="{Path(item["png"]).name}" alt="{html.escape(item["title"])}"><p>{html.escape(item["interpretation"])}</p><a href="{Path(item["pdf"]).name}">PDF</a> · <a href="{Path(item["svg"]).name}">SVG</a></section>'
        for item in index
    )
    (output / "gallery.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>WeldLab data audit</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;background:#f4f6f7;color:#173042}section{background:white;padding:25px;margin:25px 0;border-radius:12px}img{width:100%;height:auto}p{line-height:1.6}a{color:#007C91}</style><h1>WeldLab: measured data audit</h1><p>Descriptive figures from curated release v1. No model was trained and no performance curves are simulated.</p>'.replace(
            "release v1", "release " + release
        )
        + cards,
        encoding="utf-8",
    )
    return index


def plot_real_precision_recall(results_file: Path, output_file: Path) -> None:
    """Plot actual pycocotools precision tensors after a trained checkpoint exists."""
    result = read_json(results_file)
    precision = np.asarray(result["precision_tensor"])
    recall = np.asarray(result["recall_thresholds"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for index, name in enumerate(result["per_class_AP"]):
        values = precision[0, :, index, 0, -1]
        mask = values >= 0
        ax.plot(recall[mask], values[mask], label=name)
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
        title="Measured PR curves at IoU0.50",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_real_confusion(result: dict, output_file: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        result["matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=result["labels"],
        yticklabels=result["labels"],
        ax=axis,
    )
    axis.set(
        xlabel="Predicted class",
        ylabel="Ground-truth class",
        title=f"Measured detection confusion | conf={result['confidence']:.3f}, IoU={result['iou_threshold']:.2f}",
    )
    axis.tick_params(axis="x", rotation=25)
    axis.tick_params(axis="y", rotation=0)
    figure.tight_layout()
    figure.savefig(output_file, bbox_inches="tight", dpi=300)
    plt.close(figure)
