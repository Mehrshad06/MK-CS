"""Notebook-driven training with a locked holdout and recoverable checkpoints."""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .io import read_json, sha256_file


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def training_yaml(root: Path, cohort: str, destination: Path) -> Path:
    """Only train and validation paths enter the trainer; test is absent."""
    if cohort not in {"smaw", "lohi"}:
        raise ValueError(cohort)
    release = root / "data/curated/v2"
    frozen = read_json(release / "FROZEN.json")
    if sha256_file(release / "manifest.jsonl") != frozen["manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    export = root / f"data/exports/v2/{cohort}_originals"
    metadata = read_json(export / "export.json")
    if metadata["manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("Export is from another release")
    groups, hashes = {}, {}
    # Metadata inspection only; no test pixels or labels enter the trainer.
    for split in ("train", "val", "test"):
        truth = read_json(export / f"{split}.coco.json")
        groups[split] = {x["group_id"] for x in truth["images"]}
        hashes[split] = {sha256_file(p) for p in (export / "images" / split).glob("*")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[a] & groups[b] or hashes[a] & hashes[b]:
            raise ValueError(f"Leakage between {a} and {b}")
    document = {
        "path": str(export),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(metadata["classes"])),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return destination


def resources() -> dict:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,temperature.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    free, temperature, used = map(int, result.stdout.splitlines()[0].split(","))
    return {"free_MiB": free, "temperature_C": temperature, "used_MiB": used}


def checkpoint_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".copying")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)


def train_cohort(root: Path, cohort: str, config: dict) -> dict:
    """Called in an ipynb kernel. Re-running resumes rather than erases a run."""
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    root = root.resolve()
    folder = root / "artifacts/training" / f"{config['session_id']}_{cohort}"
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "completed.json"
    if complete.exists():
        print(f"{cohort}: already completed; reusing recorded checkpoint", flush=True)
        return read_json(complete)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: refusing an unplanned CPU training run")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(config["max_gpu_memory_fraction"], 0)
    state = resources()
    if (
        state["free_MiB"] < 2300
        or state["temperature_C"] >= config["temperature_stop_C"]
    ):
        raise RuntimeError(f"GPU not ready: {state}")
    if shutil.disk_usage(root).free / 2**30 < config["minimum_free_disk_GiB"]:
        raise RuntimeError("Insufficient disk space")
    data = training_yaml(root, cohort, folder / "train_val_only.yaml")
    provenance = {
        "config": config,
        "cohort": cohort,
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "manifest_sha256": read_json(root / "data/curated/v2/FROZEN.json")[
            "manifest_sha256"
        ],
        "training_yaml_sha256": sha256_file(data),
        "initial_resources": state,
        "test_used_in_training": False,
    }
    provenance_path = folder / "provenance.json"
    if provenance_path.exists():
        previous = read_json(provenance_path)
        if previous["config"] != config:
            raise ValueError("Configuration changed; choose a different session_id")
    else:
        atomic_json(provenance_path, provenance)
    excluded = {
        "session_id",
        "dataset_release",
        "cohorts",
        "model",
        "max_gpu_memory_fraction",
        "minimum_free_gpu_MiB",
        "temperature_stop_C",
        "minimum_free_disk_GiB",
        "recovery_checkpoints_to_keep",
        "evaluation_max_det",
        "test_usage",
    }
    args = {k: v for k, v in config.items() if k not in excluded}
    recovery = folder / "recovery/resumable_last.pt"
    original_stdout = sys.stdout
    started = time.monotonic()
    stop_reason = []
    last_saved_epoch = [-1]

    def saved(trainer):
        # on_model_save runs before final_eval strips optimizer state.
        checkpoint_copy(Path(trainer.last), recovery)
        last_saved_epoch[0] = trainer.epoch
        if (trainer.epoch + 1) % config["save_period"] == 0:
            checkpoint_copy(
                recovery, recovery.parent / f"epoch_{trainer.epoch + 1:03d}.pt"
            )
            snapshots = sorted(recovery.parent.glob("epoch_*.pt"))
            for old in snapshots[: -config["recovery_checkpoints_to_keep"]]:
                old.unlink()

    def epoch_finished(trainer):
        if trainer.epoch != last_saved_epoch[0]:
            return  # final_eval emits this callback again with an incremented epoch
        current = resources()
        current.update(
            epoch=trainer.epoch + 1,
            elapsed_seconds=round(time.monotonic() - started, 1),
            allocated_MiB=round(torch.cuda.memory_allocated() / 2**20),
            reserved_MiB=round(torch.cuda.memory_reserved() / 2**20),
        )
        with (folder / "resources.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(current) + "\n")
        if current["temperature_C"] >= config["temperature_stop_C"]:
            stop_reason.append("temperature")
        if current["free_MiB"] < config["minimum_free_gpu_MiB"]:
            stop_reason.append("GPU free memory")
        if shutil.disk_usage(root).free / 2**30 < config["minimum_free_disk_GiB"]:
            stop_reason.append("disk space")
        if stop_reason:
            trainer.stop = True
        atomic_json(
            folder / "progress.json",
            {
                **current,
                "metrics": {k: float(v) for k, v in trainer.metrics.items()},
                "stop_reason": stop_reason,
            },
        )
        print(
            f"{cohort} epoch {trainer.epoch + 1}/{config['epochs']} | "
            f"mAP50-95={trainer.metrics.get('metrics/mAP50-95(B)', 0):.4f} | "
            f"GPU {current['temperature_C']} C | free {current['free_MiB']} MiB",
            file=original_stdout,
            flush=True,
        )

    weight = root / "models/pretrained" / config["model"]
    weight.parent.mkdir(parents=True, exist_ok=True)
    for attempt, batch in enumerate((config["batch"], 2, 1)):
        args["batch"] = batch
        model = YOLO(str(recovery if recovery.exists() else weight))
        if weight.exists() and "initial_weights_sha256" not in provenance:
            provenance["initial_weights_sha256"] = sha256_file(weight)
            atomic_json(provenance_path, provenance)
        model.add_callback("on_model_save", saved)
        model.add_callback("on_fit_epoch_end", epoch_finished)
        print(
            f"Training {cohort}, batch={batch}, resume={recovery.exists()}", flush=True
        )
        try:
            with (folder / "trainer.log").open("a", encoding="utf-8") as log:
                redirected = []
                for handler in LOGGER.handlers:
                    if isinstance(handler, logging.StreamHandler):
                        redirected.append((handler, handler.stream))
                        handler.setStream(log)
                try:
                    with (
                        contextlib.redirect_stdout(log),
                        contextlib.redirect_stderr(log),
                    ):
                        model.train(
                            save_dir=str(folder),
                            data=str(data),
                            project=str(folder.parent),
                            name=folder.name,
                            exist_ok=True,
                            resume=bool(recovery.exists()),
                            **args,
                        )
                finally:
                    for handler, old_stream in redirected:
                        handler.setStream(old_stream)
            best = Path(model.trainer.best)
            if stop_reason:
                atomic_json(
                    folder / "interrupted.json",
                    {"reason": stop_reason, "recovery": str(recovery)},
                )
                raise RuntimeError(
                    f"Training stopped safely: {stop_reason}. Rerun after resources recover."
                )
            result = {
                "cohort": cohort,
                "best": str(best),
                "best_sha256": sha256_file(best),
                "last": str(model.trainer.last),
                "recovery": str(recovery),
                "epochs_completed": int(read_json(folder / "progress.json")["epoch"]),
                "batch": batch,
                "elapsed_seconds": round(time.monotonic() - started, 1),
            }
            atomic_json(complete, result)
            return result
        except torch.cuda.OutOfMemoryError as error:
            atomic_json(
                folder / f"oom_attempt_{attempt}.json",
                {"batch": batch, "error": str(error)},
            )
            if batch == 1:
                raise
            print(
                f"GPU memory exhausted at batch {batch}; retrying with a smaller batch.",
                flush=True,
            )
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("No successful training attempt")


def verify_recovery(root: Path) -> dict:
    """Interrupt after epoch one, then verify optimizer/epoch resume on GPU."""
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    folder = root / "artifacts/training/recovery_smoke"
    receipt = folder / "verified.json"
    if receipt.exists():
        return read_json(receipt)
    folder.mkdir(parents=True, exist_ok=True)
    data = training_yaml(root, "smaw", folder / "train_val_only.yaml")
    checkpoint = folder / "recovery.pt"
    weight = root / "models/pretrained/yolo11n.pt"
    weight.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    torch.set_num_threads(4)

    class PlannedInterruption(RuntimeError):
        pass

    def interrupt(trainer):
        checkpoint_copy(Path(trainer.last), checkpoint)
        raise PlannedInterruption(
            "Intentional interruption after an unstripped checkpoint"
        )

    with (folder / "smoke.log").open("a", encoding="utf-8") as log:
        handlers = [
            (h, h.stream)
            for h in LOGGER.handlers
            if isinstance(h, logging.StreamHandler)
        ]
        for handler, _ in handlers:
            handler.setStream(log)
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                if not checkpoint.exists():
                    model = YOLO(str(weight))
                    model.add_callback("on_model_save", interrupt)
                    try:
                        model.train(
                            data=str(data),
                            project=str(folder.parent),
                            name=folder.name,
                            exist_ok=True,
                            epochs=3,
                            fraction=0.05,
                            imgsz=320,
                            batch=2,
                            workers=0,
                            device=0,
                            seed=42,
                            deterministic=True,
                            amp=True,
                            cache=False,
                            plots=False,
                            optimizer="AdamW",
                            lr0=0.001,
                            close_mosaic=0,
                            save=True,
                            verbose=False,
                        )
                    except PlannedInterruption:
                        pass
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                assert state["epoch"] == 0 and state["optimizer"] is not None
                del state
                resumed = YOLO(str(checkpoint))
                observed = []
                resumed.add_callback(
                    "on_train_start", lambda t: observed.append(t.start_epoch)
                )
                resumed.train(
                    resume=True,
                    data=str(data),
                    save_dir=str(folder),
                    workers=0,
                    device=0,
                    batch=2,
                )
                assert observed == [1], f"Unexpected resume start: {observed}"
                del resumed
        finally:
            for handler, old_stream in handlers:
                handler.setStream(old_stream)
            gc.collect()
            torch.cuda.empty_cache()
    verified = {
        "interrupted_after_epoch": 1,
        "optimizer_state_present": True,
        "resumed_start_epoch_zero_based": observed[0],
        "planned_epochs": 3,
        "test_used": False,
        "checkpoint_sha256": sha256_file(checkpoint),
    }
    atomic_json(receipt, verified)
    print(
        "GPU recovery smoke test PASSED: checkpoint epoch and optimizer restored",
        flush=True,
    )
    return verified
