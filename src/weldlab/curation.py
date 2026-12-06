"""Build a versioned, auditable detection release from the preserved inventory."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib
import json

import pandas as pd

from .annotations import curate_box
from .grouping import assign_groups
from .io import read_json, read_jsonl, relative, sha256_file, write_json, write_jsonl
from .splitting import assert_disjoint, balanced_group_split

COHORTS = {
    "D04_LoHiWELD": {
        "name": "lohi",
        "classes": ["pore", "deposit", "discontinuity", "stain"],
    },
    "D05_SMAW_SS45": {
        "name": "smaw",
        "classes": ["slag inclusion", "spatter", "undercut"],
    },
}


def build_release(root: Path, release: str = "v2", seed: int = 42) -> dict:
    output = root / "data/curated" / release
    output.mkdir(parents=True, exist_ok=True)
    input_path = root / "data/manifests/unified_manifest.jsonl"
    source_rows = read_jsonl(input_path)
    inputs = [{"path": relative(input_path, root), "sha256": sha256_file(input_path)}]
    supplement = root / "data/manifests/hwd_inventory.jsonl"
    if release != "v1" and supplement.exists():
        source_rows.extend(read_jsonl(supplement))
        inputs.append(
            {"path": relative(supplement, root), "sha256": sha256_file(supplement)}
        )
    grouped = assign_groups(deepcopy(source_rows))
    records, changes, queue = [], [], []
    seen_hash = set()
    for source in grouped:
        uid = source["id"]
        cohort = COHORTS.get(source["dataset"])
        boxes, issues = [], []
        for box_index, source_box in enumerate(source["boxes"]):
            decision = curate_box(source_box["xyxy"], source["width"], source["height"])
            change_id = f"{uid}:box:{box_index}"
            if decision.action != "keep":
                changes.append(
                    {
                        "annotation_id": change_id,
                        "image_id": uid,
                        "action": decision.action,
                        "reason": decision.reason,
                        "source_xyxy": source_box["xyxy"],
                        "curated_xyxy": decision.xyxy,
                        "max_overflow_px": decision.max_overflow_px,
                    }
                )
            if decision.xyxy is None:
                issues.append(decision.reason)
                continue
            label = source_box["source_label"]
            if cohort and label not in cohort["classes"]:
                issues.append("unmapped_source_class:" + label)
                continue
            boxes.append(
                {
                    "annotation_id": change_id,
                    "class_name": label,
                    "class_id": cohort["classes"].index(label) if cohort else None,
                    "xyxy": list(decision.xyxy),
                    "source_xyxy": source_box["xyxy"],
                    "project_label": source_box["project_label"],
                    "repair": decision.action,
                }
            )
        if source["sha256"] in seen_hash:
            issues.append("exact_duplicate_inventory_record")
        seen_hash.add(source["sha256"])
        if cohort and not boxes:
            issues.append("empty_target_annotations_not_verified_negative")
        if not cohort:
            issues.append(
                {
                    "D01_HWD": "coarse_labels_unknown_specimens_and_upstream_overlap",
                    "D02_EngineeringStructures256": "unresolved_mask_semantics_and_reuse_rights",
                    "D03_SmallMAG": "prepared_cross_section_task_and_unresolved_dataset_reuse",
                }[source["dataset"]]
            )
        eligible = cohort is not None and not issues
        record = {
            "id": uid,
            "dataset": source["dataset"],
            "cohort": cohort["name"] if cohort else "auxiliary",
            "path": source["canonical_path"],
            "sha256": source["sha256"],
            "width": source["width"],
            "height": source["height"],
            "material": source["material"],
            "process": source["process"],
            "modality": source["modality"],
            "domain": source["domain"],
            "source_group_candidates": source["group_candidates"],
            "group_id": source["group_id"],
            "grouping_level": source["grouping_level"],
            "specimen_identity_verified": False,
            "is_original_rendering": source["is_original_rendering"],
            "augmentation_prefixes": source["augmentation_prefixes"],
            "curated_boxes": boxes,
            "class_names": sorted({box["class_name"] for box in boxes}),
            "eligible_for_detection": eligible,
            "curation_status": "eligible_internal_benchmark"
            if eligible
            else "review_or_auxiliary",
            "issues": sorted(set(issues)),
            "split": "excluded",
            "baseline_subset": False,
            "license_status": source["license_status"],
            "acceptance_status": "not_assessed",
            "quality_percent": None,
            "source_inventory_id": uid,
            "annotation_reference": source["source_annotations"],
        }
        if issues:
            queue.append(
                {
                    "image_id": uid,
                    "dataset": source["dataset"],
                    "path": source["canonical_path"],
                    "issues": " | ".join(sorted(set(issues))),
                    "resolution": "pending_human_or_source_review",
                }
            )
        records.append(record)
    for dataset, cohort in COHORTS.items():
        subset = [
            row
            for row in records
            if row["dataset"] == dataset and row["eligible_for_detection"]
        ]
        assignment = balanced_group_split(subset, seed=seed)
        for row in subset:
            row["split"] = assignment[row["group_id"]]
            # Main benchmark contains processed originals only, never offline augmentation in evaluation.
            row["baseline_subset"] = row["is_original_rendering"]
    partitions = assert_disjoint(records)
    frozen_file = output / "FROZEN.json"
    if frozen_file.exists():
        proposed = hashlib.sha256()
        for row in records:
            proposed.update(
                (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode(
                    "utf-8"
                )
            )
        if proposed.hexdigest() != read_json(frozen_file)["manifest_sha256"]:
            raise RuntimeError(
                "Frozen release would change. Choose a new --release identifier; source data and frozen benchmarks must remain reviewable."
            )
    input_hash = (
        inputs[0]["sha256"]
        if len(inputs) == 1
        else hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    )
    write_jsonl(output / "manifest.jsonl", records)
    write_jsonl(output / "annotation_changes.jsonl", changes)
    pd.DataFrame(queue).to_csv(
        output / "review_queue.csv", index=False, encoding="utf-8-sig"
    )
    flat = [
        {
            key: row[key]
            for key in [
                "id",
                "dataset",
                "cohort",
                "path",
                "sha256",
                "width",
                "height",
                "material",
                "process",
                "modality",
                "domain",
                "group_id",
                "grouping_level",
                "is_original_rendering",
                "eligible_for_detection",
                "split",
                "baseline_subset",
            ]
        }
        for row in records
    ]
    pd.DataFrame(flat).to_csv(output / "images.csv", index=False, encoding="utf-8-sig")
    split_table = (
        pd.DataFrame(flat)
        .groupby(["dataset", "split", "baseline_subset"], observed=True)
        .agg(images=("id", "size"), groups=("group_id", "nunique"))
        .reset_index()
    )
    split_table.to_csv(output / "split_summary.csv", index=False)
    class_counts = []
    for row in records:
        for box in row["curated_boxes"]:
            x1, y1, x2, y2 = box["xyxy"]
            class_counts.append(
                {
                    "image_id": row["id"],
                    "dataset": row["dataset"],
                    "cohort": row["cohort"],
                    "class_name": box["class_name"],
                    "split": row["split"],
                    "baseline_subset": row["baseline_subset"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": row["width"],
                    "height": row["height"],
                    "relative_area": (x2 - x1)
                    * (y2 - y1)
                    / (row["width"] * row["height"]),
                    "relative_center_x": (x1 + x2) / (2 * row["width"]),
                    "relative_center_y": (y1 + y2) / (2 * row["height"]),
                }
            )
    pd.DataFrame(class_counts).to_csv(output / "objects.csv", index=False)
    pd.DataFrame(changes).to_csv(output / "annotation_changes.csv", index=False)
    source_cards = read_json(root / "data/manifests/dataset_registry.json")
    write_json(output / "sources.json", source_cards)
    summary = {
        "release": release,
        "package_version": "0.2.0",
        "seed": seed,
        "source_manifest": relative(input_path, root),
        "source_manifest_sha256": input_hash,
        "input_manifests": inputs,
        "inventory_images": len(records),
        "unique_hashes": len(seen_hash),
        "eligible_images_including_offline_augmentations": sum(
            row["eligible_for_detection"] for row in records
        ),
        "baseline_images": sum(row["baseline_subset"] for row in records),
        "datasets": dict(Counter(row["dataset"] for row in records)),
        "annotation_actions": dict(Counter(change["action"] for change in changes)),
        "review_images": len(queue),
        "partition_checks": partitions,
        "smaw_source_photo_groups": len(
            {row["group_id"] for row in records if row["cohort"] == "smaw"}
        ),
        "smaw_original_renderings": sum(
            row["is_original_rendering"] for row in records if row["cohort"] == "smaw"
        ),
        "universal_material_coverage_complete": False,
        "publication_ready_external_test": False,
        "limitations": [
            "SMAW grouping reconstructs photo identity, not physical specimen identity.",
            "LoHi grouping is an acquisition-block proxy; cross-camera specimen matching unavailable.",
            "Near-duplicate candidates require review; exact-hash/group checks do not prove all independence.",
            "Empty annotations are not certified healthy welds and are excluded from the positive-only benchmark.",
            "No quality-percentage or internal-integrity ground truth exists.",
            "Class vocabularies remain dataset-specific; cross-source label harmonization requires expert review.",
        ],
    }
    write_json(output / "release.json", summary)
    return summary
