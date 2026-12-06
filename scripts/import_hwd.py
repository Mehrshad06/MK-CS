"""Import verified HWD into a supplemental inventory without changing the legacy release."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
import zipfile

from PIL import Image

from weldlab.io import project_root, read_json, relative, write_json, write_jsonl


def main():
    root = project_root()
    folder = root / "data/raw/D01_HWD"
    destination = folder / "extracted"
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / "HWDD.zip") as archive:
        for item in archive.infolist():
            if item.is_dir() or Path(item.filename).suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".txt",
                ".md",
            }:
                continue
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe ZIP path")
            if not target.exists():
                archive.extract(item, destination)
    names = [
        "surface defect (coarse)",
        "structural defect (coarse)",
        "geometry defect (coarse)",
    ]
    mapped = [
        "08_source_specific/broad_surface_defect",
        "08_source_specific/broad_structural_defect",
        "08_source_specific/broad_geometry_defect",
    ]
    rows = []
    filename_reconciliations = []
    missing_labels = []
    for path in sorted(destination.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        source_split = path.parent.parent.name
        label_file = path.parent.parent / "labels" / (path.stem + ".txt")
        if not label_file.exists():
            normalized = re.sub(r"\s+", "", path.stem).casefold()
            matches = [
                p
                for p in label_file.parent.glob("*.txt")
                if re.sub(r"\s+", "", p.stem).casefold() == normalized
            ]
            if len(matches) == 1:
                filename_reconciliations.append(
                    {
                        "image": relative(path, root),
                        "expected_label": relative(label_file, root),
                        "actual_label": relative(matches[0], root),
                        "rule": "unique_whitespace_normalized_stem",
                    }
                )
                label_file = matches[0]
            else:
                missing_labels.append(relative(path, root))
        boxes = []
        for line in label_file.read_text().splitlines() if label_file.exists() else []:
            if not line.strip():
                continue
            class_number, cx, cy, bw, bh = map(float, line.split())
            class_id = int(class_number)
            if class_id not in range(3) or class_id != class_number:
                raise ValueError("Unknown HWD class ID")
            xyxy = [
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ]
            x1, y1, x2, y2 = xyxy
            boxes.append(
                {
                    "source_class_id": class_id,
                    "source_label": names[class_id],
                    "project_label": mapped[class_id],
                    "xyxy": xyxy,
                    "within_image": 0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height,
                }
            )
        rows.append(
            {
                "id": "D01_HWD_" + source_split + "_" + sha[:24],
                "dataset": "D01_HWD",
                "canonical_path": relative(path, root),
                "sha256": sha,
                "width": width,
                "height": height,
                "material": "mixed_materials_unresolved",
                "process": "mixed_processes_unresolved",
                "joint": "unknown",
                "domain": "source_" + source_split,
                "modality": "completed_weld_surface_RGB",
                "boxes": boxes,
                "source_labels": sorted({box["source_label"] for box in boxes}),
                "project_labels": sorted({box["project_label"] for box in boxes}),
                "source_annotations": {
                    "file": relative(label_file, root) if label_file.exists() else None,
                    "format": "YOLO normalized xywh",
                    "source_split": source_split,
                },
                "source_occurrences": [],
                "license_status": "Zenodo_CC_BY_4.0_upstream_Roboflow_provenance_needs_review",
                "mask_path": None,
                "group_id": None,
                "quality_percent": None,
                "acceptance_status": "not_assessed",
                "training_ready": False,
            }
        )
    # A source may repeat pixels even within the same split; inventory IDs must still be unique.
    seen = {}
    for row in rows:
        seen[row["id"]] = seen.get(row["id"], 0) + 1
        if seen[row["id"]] > 1:
            row["id"] += "_copy" + str(seen[row["id"]])
    if len(rows) != 3510:
        raise ValueError(f"Expected3510 HWD images, found{len(rows)}")
    write_jsonl(root / "data/manifests/hwd_inventory.jsonl", rows)
    registry = read_json(root / "data/manifests/dataset_registry.json")
    for source in registry:
        if source["id"] == "D01_HWD":
            source.update(
                status="downloaded; published_MD5_and_ZIP_CRC_verified",
                imported_images=len(rows),
            )
    write_json(root / "data/manifests/dataset_registry.json", registry)
    summary = {
        "images": len(rows),
        "unique_hashes": len({row["sha256"] for row in rows}),
        "objects": sum(len(row["boxes"]) for row in rows),
        "label_granularity": "coarse; no expert fine-label remapping",
        "material_metadata": "known only at dataset level; do not guess individual material/grade",
        "source_splits": {
            split: sum(row["domain"] == split for row in rows)
            for split in sorted({row["domain"] for row in rows})
        },
        "filename_reconciliations": filename_reconciliations,
        "missing_label_images": missing_labels,
        "role": "supplemental coarse-label cohort; excluded from fine-defect benchmark until provenance/grouping audit",
    }
    write_json(root / "data/manifests/hwd_import_report.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
