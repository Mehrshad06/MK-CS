"""Portable YOLO/COCO exports from curated partitions, never from class folders."""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import shutil

import yaml

from .annotations import to_yolo
from .curation import COHORTS
from .io import read_jsonl, relative, sha256_file, write_json
from .splitting import assert_disjoint


def export_dataset(
    root: Path, cohort: str, release: str = "v2", offline_augmented_train: bool = False
) -> dict:
    settings = next(value for value in COHORTS.values() if value["name"] == cohort)
    source = root / "data/curated" / release / "manifest.jsonl"
    inventory = read_jsonl(source)
    rows = [
        row
        for row in inventory
        if row["cohort"] == cohort
        and row["eligible_for_detection"]
        and (
            row["baseline_subset"]
            or (offline_augmented_train and row["split"] == "train")
        )
    ]
    if not rows:
        raise ValueError(f"No eligible rows for {cohort}")
    assert_disjoint(rows)
    if any(
        not row["is_original_rendering"] and row["split"] != "train" for row in rows
    ):
        raise AssertionError("Offline-augmented validation/test rendering is forbidden")
    variant = "train_offline_aug" if offline_augmented_train else "originals"
    folder = root / "data/exports" / release / f"{cohort}_{variant}"
    folder.mkdir(parents=True, exist_ok=True)
    # Export rebuilds are append/overwrite only for the same frozen manifest; do not retain stale splits.
    metadata_file = folder / "export.json"
    if metadata_file.exists():
        import json

        previous = json.loads(metadata_file.read_text())
        if previous["manifest_sha256"] != sha256_file(source):
            raise RuntimeError(
                "Manifest changed: use a new release/export directory to avoid stale samples"
            )
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
        coco = {
            "info": {"description": f"WeldLab {release} {cohort} {split}"},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i, "name": name} for i, name in enumerate(settings["classes"])
            ],
        }
        ann_id = 1
        for image_index, row in enumerate(
            (row for row in rows if row["split"] == split), start=1
        ):
            source_image = root / row["path"]
            filename = row["sha256"][:24] + source_image.suffix.lower()
            target = folder / "images" / split / filename
            if not target.exists():
                try:
                    os.link(source_image, target)
                except OSError:
                    shutil.copy2(source_image, target)
            if sha256_file(target) != row["sha256"]:
                raise RuntimeError(f"Image export hash mismatch: {target}")
            lines = []
            coco["images"].append(
                {
                    "id": image_index,
                    "file_name": filename,
                    "width": row["width"],
                    "height": row["height"],
                    "source_id": row["id"],
                    "group_id": row["group_id"],
                }
            )
            for box in row["curated_boxes"]:
                converted = to_yolo(box["xyxy"], row["width"], row["height"])
                lines.append(
                    str(box["class_id"])
                    + " "
                    + " ".join(f"{value:.10f}" for value in converted)
                )
                x1, y1, x2, y2 = box["xyxy"]
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_index,
                        "category_id": box["class_id"],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            (folder / "labels" / split / (Path(filename).stem + ".txt")).write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        write_json(folder / f"{split}.coco.json", coco)
    dataset_yaml = {
        "path": str(folder.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(settings["classes"])),
    }
    (folder / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )
    metadata = {
        "cohort": cohort,
        "variant": variant,
        "release": release,
        "manifest_sha256": sha256_file(source),
        "source_manifest": relative(source, root),
        "classes": settings["classes"],
        "images": len(rows),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "group_counts": {
            split: len({row["group_id"] for row in rows if row["split"] == split})
            for split in ["train", "val", "test"]
        },
        "storage": "hardlinks where supported; do not edit exported/source image files",
        "data_yaml": relative(folder / "dataset.yaml", root),
        "negative_images": "none verified; positive-only benchmark; false-positive deployment behavior requires a future reviewed negative cohort",
    }
    write_json(metadata_file, metadata)
    return metadata
