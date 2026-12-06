import json

import pytest
import yaml

from weldlab.io import sha256_file
from weldlab.training import atomic_json, checkpoint_copy, training_yaml


def make_export(tmp_path, overlap=False):
    release = tmp_path / "data/curated/v2"
    release.mkdir(parents=True)
    (release / "manifest.jsonl").write_text("{}\n")
    digest = sha256_file(release / "manifest.jsonl")
    atomic_json(release / "FROZEN.json", {"manifest_sha256": digest})
    export = tmp_path / "data/exports/v2/smaw_originals"
    for split in ("train", "val", "test"):
        folder = export / "images" / split
        folder.mkdir(parents=True)
        (folder / "pixel.bin").write_bytes(split.encode())
        atomic_json(
            export / f"{split}.coco.json",
            {"images": [{"group_id": "same" if overlap else split}]},
        )
    atomic_json(
        export / "export.json", {"manifest_sha256": digest, "classes": ["defect"]}
    )


def test_trainer_receives_no_test_path(tmp_path):
    make_export(tmp_path)
    path = training_yaml(tmp_path, "smaw", tmp_path / "training.yaml")
    document = yaml.safe_load(path.read_text())
    assert set(document) == {"path", "train", "val", "names"}
    assert document["train"] == "images/train"
    assert document["val"] == "images/val"


def test_group_leakage_fails_closed(tmp_path):
    make_export(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="Leakage"):
        training_yaml(tmp_path, "smaw", tmp_path / "training.yaml")


def test_manifest_change_fails_closed(tmp_path):
    make_export(tmp_path)
    (tmp_path / "data/curated/v2/manifest.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Frozen"):
        training_yaml(tmp_path, "smaw", tmp_path / "training.yaml")


def test_atomic_checkpoint_and_status(tmp_path):
    source = tmp_path / "last.pt"
    source.write_bytes(b"complete checkpoint bytes")
    target = tmp_path / "recovery/last.pt"
    checkpoint_copy(source, target)
    assert source.read_bytes() == target.read_bytes()
    atomic_json(tmp_path / "state.json", {"epoch": 1})
    assert json.loads((tmp_path / "state.json").read_text()) == {"epoch": 1}
    assert not list(tmp_path.rglob("*.copying"))
