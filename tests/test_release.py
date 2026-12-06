"""Integration checks against the independently inventoried source release."""

from pathlib import Path

import pandas as pd
import pytest

from weldlab.annotations import to_yolo
from weldlab.curation import COHORTS
from weldlab.io import read_json, read_jsonl, sha256_file
from weldlab.splitting import assert_disjoint

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/curated/v2"
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def records():
    if not (RELEASE / "manifest.jsonl").exists():
        pytest.skip("Build the local data release first")
    return read_jsonl(RELEASE / "manifest.jsonl")


def test_inventory_units_and_inputs_match_verified_sources(records):
    assert len(records) == 10183
    assert len({r["id"] for r in records}) == 10183
    assert len({r["sha256"] for r in records}) == 10162
    smaw = [r for r in records if r["dataset"] == "D05_SMAW_SS45"]
    assert len({r["group_id"] for r in smaw}) == 71
    assert sum(r["is_original_rendering"] for r in smaw) == 448
    for source in read_json(RELEASE / "release.json")["input_manifests"]:
        assert sha256_file(ROOT / source["path"]) == source["sha256"]


def test_primary_release_has_valid_geometry_and_source_specific_classes(records):
    for record in records:
        if not record["eligible_for_detection"]:
            continue
        assert record["dataset"] in COHORTS
        assert record["modality"] == "completed_weld_surface_RGB"
        assert record["curated_boxes"]
        for box in record["curated_boxes"]:
            assert (
                box["class_name"]
                == COHORTS[record["dataset"]]["classes"][box["class_id"]]
            )
            assert all(
                0 <= value <= 1
                for value in to_yolo(box["xyxy"], record["width"], record["height"])
            )
    assert assert_disjoint(records)["exact_hash_leakages"] == 0
    assert all(
        r["is_original_rendering"]
        for r in records
        if r["baseline_subset"] and r["split"] in {"val", "test"}
    )


def test_export_coordinates_match_coco_ground_truth_and_frozen_manifest(records):
    for cohort in ["smaw", "lohi"]:
        folder = ROOT / f"data/exports/v2/{cohort}_originals"
        if not (folder / "export.json").exists():
            pytest.skip("Build training exports first")
        metadata = read_json(folder / "export.json")
        assert metadata["manifest_sha256"] == sha256_file(RELEASE / "manifest.jsonl")
        for split in ["train", "val", "test"]:
            coco = read_json(folder / f"{split}.coco.json")
            annotations = {}
            for box in coco["annotations"]:
                annotations.setdefault(box["image_id"], []).append(box)
            for image in coco["images"]:
                lines = (
                    (
                        folder
                        / "labels"
                        / split
                        / (Path(image["file_name"]).stem + ".txt")
                    )
                    .read_text()
                    .splitlines()
                )
                assert len(lines) == len(annotations[image["id"]])
                for line, box in zip(lines, annotations[image["id"]]):
                    category, *normalized = map(float, line.split())
                    x, y, w, h = box["bbox"]
                    expected = to_yolo(
                        [x, y, x + w, y + h], image["width"], image["height"]
                    )
                    assert int(category) == box["category_id"]
                    assert normalized == pytest.approx(expected, abs=1e-9)


def test_diagnostics_cover_every_inventory_image(records):
    metrics = RELEASE / "image_metrics.csv"
    if not metrics.exists():
        pytest.skip("Run the image audit first")
    frame = pd.read_csv(metrics)
    assert frame.id.is_unique
    assert set(frame.id) == {row["id"] for row in records}
    assert frame.brightness.between(0, 1).all()
    assert frame.contrast.between(0, 1).all()
    assert (frame.laplacian_variance >= 0).all()
    assert read_json(RELEASE / "image_integrity.json")["failures"] == []
