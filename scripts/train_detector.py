"""Train a declared baseline; this script does not use or evaluate the test partition."""

from __future__ import annotations
import argparse
from pathlib import Path
import platform
import sys
import yaml
from weldlab.export import export_dataset
from weldlab.io import project_root, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    root = project_root()
    config = yaml.safe_load(args.config.read_text())
    try:
        from ultralytics import YOLO
        import torch, ultralytics
    except ImportError as error:
        raise SystemExit(
            "Training dependencies are optional. Install an appropriate CUDA-enabled torch and ultralytics environment after choosing experiments; the data/EDA environment is already usable."
        ) from error
    metadata = export_dataset(
        root,
        config["cohort"],
        config["release"],
        config["include_offline_augmented_train"],
    )
    name = config["experiment_id"] + f"_seed{config['seed']}"
    provenance = {
        "config": config,
        "config_sha256": sha256_file(args.config),
        "manifest_sha256": metadata["manifest_sha256"],
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json(root / "artifacts/run_manifests" / (name + "_launch.json"), provenance)
    excluded = {
        "experiment_id",
        "model",
        "cohort",
        "release",
        "include_offline_augmented_train",
        "test_partition_locked",
    }
    train_args = {key: value for key, value in config.items() if key not in excluded}
    model = YOLO(config["model"])
    model.train(
        data=str(root / metadata["data_yaml"]),
        project=str(root / "artifacts/training"),
        name=name,
        exist_ok=False,
        **train_args,
    )
    write_json(Path(model.trainer.save_dir) / "provenance.json", provenance)


if __name__ == "__main__":
    main()
