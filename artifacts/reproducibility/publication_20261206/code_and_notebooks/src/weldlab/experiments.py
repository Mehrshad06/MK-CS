"""Evidence-linked experiment plans; no unrun results are presented as measurements."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml

from .io import read_json, write_json

PAPER_APPLICATIONS = {
    "P01": (
        "Task definition and surface inspection",
        "Separate detection/segmentation/classification; keep imaging modalities separate",
        "Abstract/metadata only; full review unavailable",
    ),
    "P02": (
        "Comparable evaluation",
        "Same frozen partitions, metrics, seeds and compute budget for each architecture",
        "Abstract/metadata only; no unseen numerical claims",
    ),
    "P03": (
        "Generalization gap",
        "Source-photo grouping, independent holdout, class recall and domain tests",
        "Validation94% versus test24% mAP50; not our expected accuracy",
    ),
    "P04": (
        "Small targets and spatial attention",
        "Single-module multiscale/attention ablation after strong baseline",
        "Pipeline-specific source dataset unavailable",
    ),
    "P05": (
        "Small-data methodology",
        "Class imbalance analysis and repeated seeds; cross-sections kept auxiliary",
        "Prepared etched sections differ from surface phone pictures",
    ),
    "P06": (
        "Industrial MAG benchmark",
        "LoHi source vocabulary and resolution domains retained; block-held-out tests",
        "Full journal PDF unavailable; author repository/data inspected",
    ),
    "P07": (
        "SMAW phone acquisition",
        "Reconstruct71 source-photo groups; baseline uses448 processed originals",
        "Full paper unavailable; dataset card and complete public files inspected",
    ),
    "P08": (
        "Semi-supervised segmentation",
        "Future segmentation branch after mask semantics/licence resolution",
        "Mask class meanings and reuse rights unresolved; abstract only",
    ),
    "P09": (
        "Multiscale fusion",
        "One-factor ablation of feature fusion, with params/latency and paired CIs",
        "Mixed good/bad and defect labels are not a universal quality standard",
    ),
    "P10": (
        "Hybrid detector and mixed sources",
        "RT-DETR comparator; track upstream overlap and class granularity",
        "HWD retrieved:9831 archived boxes versus7560 reported in paper; coarse labels and upstream provenance need reconciliation",
    ),
    "P11": (
        "Deployment trade-offs",
        "Measure mAP50:95, class AP, latency/VRAM, label-size performance",
        "Broad industrial surface review; not a new weld dataset",
    ),
    "P12": (
        "Multimodal anomaly detection",
        "Future audio/video branch, separate run-level grouping",
        "During-weld signals; no present defect-free reference cohort",
    ),
    "P13": (
        "Lightweight detection",
        "YOLO11n/s baseline and compute-budget matched comparisons",
        "No claim that YOLO-Air has been reproduced; no field-test evidence",
    ),
    "P14": (
        "Dimensional measurement",
        "Future calibrated3D branch; ordinary RGB must abstain on hidden depth",
        "Point-cloud laser method does not validate phone RGB accuracy",
    ),
}


def build_research_plan(root: Path) -> list[dict]:
    folder = root / "artifacts/research"
    folder.mkdir(parents=True, exist_ok=True)
    catalogue = read_json(root / "book/catalog.json")
    evidence = []
    for paper in catalogue:
        topic, application, limit = PAPER_APPLICATIONS[paper["id"]]
        evidence.append(
            {
                "paper_id": paper["id"],
                "title": paper["title"],
                "doi": paper["doi"],
                "pdf_downloaded": paper["pdf_downloaded"],
                "reading_scope": paper["read_status"],
                "topic": topic,
                "project_application": application,
                "limitation": limit,
                "memory_note": paper["folder"].replace("\\", "/")
                + "/summary_memory.txt",
            }
        )
    pd.DataFrame(evidence).to_csv(
        folder / "literature_to_design.csv", index=False, encoding="utf-8-sig"
    )
    write_json(folder / "literature_to_design.json", evidence)
    plan = [
        {
            "id": "E01",
            "priority": 1,
            "model": "YOLO11n",
            "purpose": "Small reproducible detection baseline",
            "ablation": "Original processed tiles only; standard train-only online augmentation",
            "sources": ["P03", "P05", "P06", "P07", "P13"],
        },
        {
            "id": "E02",
            "priority": 2,
            "model": "YOLO11s",
            "purpose": "Capacity versus compute",
            "ablation": "Same data, image size, seeds, epochs and optimizer as E01",
            "sources": ["P11", "P13"],
        },
        {
            "id": "E03",
            "priority": 3,
            "model": "RT-DETR-L",
            "purpose": "Architecture-family comparator",
            "ablation": "Budget-matched comparator; report actual convergence and memory",
            "sources": ["P02", "P09", "P10"],
        },
        {
            "id": "E04",
            "priority": 4,
            "model": "Best validation baseline",
            "purpose": "Small-object resolution",
            "ablation": "640 versus960 letterboxed input; source pixels unchanged",
            "sources": ["P04", "P06", "P09", "P11"],
        },
        {
            "id": "E05",
            "priority": 5,
            "model": "Best validation baseline",
            "purpose": "Augmentation contribution",
            "ablation": "Online only versus source offline augmentation added to train groups only",
            "sources": ["P03", "P07"],
        },
        {
            "id": "E06",
            "priority": 6,
            "model": "Best validation baseline",
            "purpose": "Class imbalance",
            "ablation": "One sampling/loss change at a time; rare-class recall and false positives",
            "sources": ["P05", "P09"],
        },
        {
            "id": "E07",
            "priority": 7,
            "model": "One module only",
            "purpose": "Explainable incremental architecture study",
            "ablation": "Add multiscale/attention only if failure analysis motivates it",
            "sources": ["P04", "P09", "P10"],
        },
        {
            "id": "E08",
            "priority": 8,
            "model": "Chosen checkpoint",
            "purpose": "Deployment robustness",
            "ablation": "Group bootstrap CIs; lighting/blur challenge; latency and VRAM",
            "sources": ["P01", "P03", "P11", "P13"],
        },
    ]
    plan.append(
        {
            "id": "E09",
            "priority": 3,
            "model": "YOLO26n/s",
            "purpose": "Current supported small-detector comparator",
            "ablation": "Same frozen data and budget; evaluate the default training recipe separately from optimizer-matched comparison",
            "sources": ["P11", "P13", "official_YOLO26_docs_2026-12-06"],
        }
    )
    for entry in plan:
        entry.update(
            status="planned_not_trained",
            seeds=[17, 42, 101],
            cohorts=["smaw", "lohi"],
            primary_metric="mAP50:95",
            threshold_selection="validation_only",
            test_usage="final_evaluation_once_after_configuration_freeze",
        )
    write_json(folder / "experiment_plan.json", plan)
    pd.DataFrame(
        [
            {
                **row,
                "sources": ",".join(row["sources"]),
                "seeds": ",".join(map(str, row["seeds"])),
                "cohorts": ",".join(row["cohorts"]),
            }
            for row in plan
        ]
    ).to_csv(folder / "experiment_plan.csv", index=False)
    config = root / "configs"
    config.mkdir(exist_ok=True)
    for cohort in ("smaw", "lohi"):
        settings = {
            "experiment_id": f"E01_{cohort}",
            "model": "yolo11n.pt",
            "cohort": cohort,
            "release": "v2",
            "epochs": 100,
            "imgsz": 640,
            "batch": 4,
            "device": 0,
            "workers": 0,
            "seed": 42,
            "deterministic": True,
            "patience": 25,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "weight_decay": 0.0005,
            "close_mosaic": 10,
            "mosaic": 0.5,
            "mixup": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.1,
            "hsv_v": 0.2,
            "fliplr": 0.5,
            "include_offline_augmented_train": False,
            "test_partition_locked": True,
        }
        (config / f"baseline_{cohort}.yaml").write_text(
            yaml.safe_dump(settings, sort_keys=False), encoding="utf-8"
        )
        modern = {**settings, "experiment_id": f"E09_{cohort}", "model": "yolo26n.pt"}
        (config / f"modern_{cohort}.yaml").write_text(
            yaml.safe_dump(modern, sort_keys=False), encoding="utf-8"
        )
    write_json(
        folder / "software_references.json",
        [
            {
                "url": "https://docs.ultralytics.com/models/yolo26/",
                "used_for": "Verify supported yolo26n/s pretrained detector names; COCO figures are not weld performance",
                "accessed": "2026-12-06",
            },
            {
                "url": "https://scikit-learn.org/stable/modules/cross_validation.html",
                "used_for": "Grouped split principles; our custom multi-label group-balancing objective is documented",
                "accessed": "2026-12-06",
            },
            {
                "url": "https://docs.ultralytics.com/modes/train/",
                "used_for": "Train API, seed/deterministic settings and output contracts; verify installed-version compatibility before training",
                "accessed": "2026-12-06",
            },
        ],
    )
    return plan
