"""Add HWD to existing browsable folders without inferring image-level materials."""

from __future__ import annotations

import os
import shutil

from weldlab.io import project_root, read_jsonl, write_json


def main():
    root = project_root()
    rows = read_jsonl(root / "data/manifests/hwd_inventory.jsonl")
    count = 0

    def link(source, target):
        nonlocal count
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        count += 1

    for row in rows:
        source = root / row["canonical_path"]
        name = row["id"] + source.suffix.lower()
        target = (
            root
            / "data/by_material/mixed_materials_unresolved/mixed_processes_unresolved/D01_HWD"
            / row["domain"]
            / name
        )
        link(source, target)
        for label in row["project_labels"]:
            link(source, root / "data/by_defect" / label / "D01_HWD_coarse" / name)
    folder = (
        root
        / "data/by_material/mixed_materials_unresolved/mixed_processes_unresolved/D01_HWD"
    )
    (folder / "README.txt").write_text(
        "HWD source reports ST37,Hardox450 and aluminum plus MIG/MAG/SAW at collection level. Individual-image material/process is unresolved; these folders do not assert inferred grades. Source train/val/test partitions are preserved for browsing only and are not our independent benchmark. Labels are broad groups, not verified internal defects.\n",
        encoding="utf-8",
    )
    (root / "data/CURRENT_RELEASE.txt").write_text(
        "Current version: data/curated/v2/weld_catalog.sqlite and manifest.jsonl\nSTART_HERE.html is the main project guide.\nThe root data/weld_catalog.sqlite and data/manifests/unified_manifest.jsonl are retained legacy phase1 references. HWD was added as a separate supplemental input; use curated/v2 for the complete current inventory.\nClass/material view hardlinks are browsing aids only; use the manifest/export lists for training.\n",
        encoding="utf-8",
    )
    write_json(
        root / "artifacts/logs/hwd_folder_views.json",
        {
            "source_records": len(rows),
            "material_and_class_links": count,
            "unknown_material_not_inferred": True,
        },
    )
    print("HWD browsable folder views:", count, flush=True)


if __name__ == "__main__":
    main()
