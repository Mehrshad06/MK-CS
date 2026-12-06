"""Verify saved training outputs without fitting or predicting on any image."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import nbformat
import torch
import yaml

from weldlab.annotations import to_yolo
from weldlab.io import project_root, read_json, read_jsonl, sha256_file
from weldlab.training import atomic_json


def main():
    root = project_root()
    os.environ["YOLO_CONFIG_DIR"] = str(root / "work/ultralytics")
    session = "baseline_20261206"
    frozen = read_json(root / "data/curated/v2/FROZEN.json")
    manifest = root / "data/curated/v2/manifest.jsonl"
    assert sha256_file(manifest) == frozen["manifest_sha256"]
    for name, digest in frozen["code_sha256"].items():
        assert sha256_file(root / name) == digest, f"Frozen source changed: {name}"
    rows = {r["id"]: r for r in read_jsonl(manifest)}
    checked, models = 0, {}
    for cohort in ("smaw", "lohi"):
        export = root / f"data/exports/v2/{cohort}_originals"
        split_groups, split_hashes = {}, {}
        for split in ("train", "val", "test"):
            truth = read_json(export / f"{split}.coco.json")
            split_groups[split], split_hashes[split] = set(), set()
            for image in truth["images"]:
                row = rows[image["source_id"]]
                path = export / "images" / split / image["file_name"]
                digest = sha256_file(path)
                assert digest == row["sha256"], path
                split_groups[split].add(image["group_id"])
                split_hashes[split].add(digest)
                expected = [
                    str(b["class_id"])
                    + " "
                    + " ".join(
                        f"{v:.10f}"
                        for v in to_yolo(b["xyxy"], row["width"], row["height"])
                    )
                    for b in row["curated_boxes"]
                ]
                label = export / "labels" / split / (path.stem + ".txt")
                assert label.read_text().splitlines() == expected, label
                checked += 1
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            assert not split_groups[a] & split_groups[b]
            assert not split_hashes[a] & split_hashes[b]
        train = root / "artifacts/training" / f"{session}_{cohort}"
        completed = read_json(train / "completed.json")
        digest = sha256_file(Path(completed["best"]))
        assert digest == completed["best_sha256"]
        assert "test" not in yaml.safe_load((train / "train_val_only.yaml").read_text())
        bundle = root / "models/trained" / f"{session}_{cohort}"
        assert sha256_file(bundle / "best.pt") == digest
        evaluation = root / "artifacts/evaluation" / f"{session}_{cohort}"
        receipt = read_json(evaluation / "test_receipt.json")
        assert receipt["checkpoint_sha256"] == digest
        assert receipt["status"] == "completed_once_predictions_cached"
        threshold = read_json(evaluation / "validation_threshold.json")
        assert threshold["selection_split"] == "val"
        assert threshold["selected"]["confidence"] == receipt["threshold"]
        recovery = torch.load(
            completed["recovery"], map_location="cpu", weights_only=False
        )
        assert recovery["optimizer"] is not None
        assert recovery["epoch"] + 1 == completed["epochs_completed"]
        del recovery
        models[cohort] = {
            "sha256": digest,
            "epochs": completed["epochs_completed"],
            "threshold": receipt["threshold"],
            "group_counts": {s: len(g) for s, g in split_groups.items()},
        }
    assert checked == 3392
    notebooks = []
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells = [
            c for c in notebook.cells if c.cell_type == "code" and c.source.strip()
        ]
        assert all(c.execution_count is not None for c in cells), path
        errors = [
            o for c in cells for o in c.get("outputs", []) if o.output_type == "error"
        ]
        assert not errors, path
        pngs = sum(
            "image/png" in o.get("data", {})
            for c in cells
            for o in c.get("outputs", [])
        )
        notebooks.append(
            {
                "name": path.name,
                "executed_cells": len(cells),
                "errors": len(errors),
                "inline_png": pngs,
            }
        )
    assert len(notebooks) == 9
    assert notebooks[6]["inline_png"] >= 4
    assert notebooks[7]["inline_png"] >= 12
    assert notebooks[8]["inline_png"] >= 2
    snapshot = root / "artifacts/reproducibility/publication_20261206"
    files = list((root / "src/weldlab").glob("*.py")) + [
        root / n
        for n in (
            "scripts/run_training_notebooks.py",
            "scripts/validate_training_run.py",
            "configs/training_session.yaml",
            "requirements-training-lock.txt",
            "notebooks/06_safe_baseline_training.ipynb",
            "notebooks/07_evaluation_and_inference.ipynb",
            "notebooks/08_percentage_detection_scores.ipynb",
            "scripts/build_scores_notebook.py",
            "scripts/build_section_readmes.py",
            "scripts/prepare_publication.py",
            "scripts/restore_metadata.py",
        )
    ]
    hashes = {}
    for source in files:
        relative = source.relative_to(root)
        destination = snapshot / "code_and_notebooks" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[relative.as_posix()] = sha256_file(destination)
    atomic_json(snapshot / "SHA256.json", hashes)
    hardware = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    result = {
        "status": "passed",
        "images_and_labels_verified": checked,
        "frozen_manifest_sha256": frozen["manifest_sha256"],
        "frozen_code_unchanged": True,
        "notebooks": notebooks,
        "models": models,
        "hardware": hardware,
        "native_runner_exit": read_json(
            root / "artifacts/logs/notebook_native_exit.json"
        ),
    }
    atomic_json(root / "artifacts/logs/training_final_validation.json", result)
    atomic_json(
        root / "artifacts/training/SESSION_STATE.json",
        {
            "status": "completed_and_verified",
            "session": session,
            "report": "docs/TRAINING_RESULTS_FA.txt",
            "validation": "artifacts/logs/training_final_validation.json",
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
