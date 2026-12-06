"""Measure warm end-to-end predict latency on preloaded validation images."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image

from weldlab.io import project_root, read_json, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError("Provide a real trained checkpoint")
    import torch
    import ultralytics
    from ultralytics import YOLO

    truth = read_json(args.export / "val.coco.json")
    arrays = []
    for image in truth["images"][:32]:
        with Image.open(args.export / "images/val" / image["file_name"]) as source:
            arrays.append(np.asarray(source.convert("RGB"))[..., ::-1].copy())
    if not arrays:
        raise ValueError("No validation images available")
    cuda = torch.cuda.is_available()
    device = 0 if cuda else "cpu"
    model = YOLO(str(args.checkpoint))

    def synchronize():
        if cuda:
            torch.cuda.synchronize()

    timings = []
    for iteration in range(args.warmup + args.runs):
        synchronize()
        start = time.perf_counter()
        model.predict(
            arrays[iteration % len(arrays)],
            imgsz=args.imgsz,
            batch=1,
            device=device,
            verbose=False,
        )
        synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if iteration == args.warmup - 1 and cuda:
            torch.cuda.reset_peak_memory_stats()
        if iteration >= args.warmup:
            timings.append(elapsed)
    output = (
        project_root() / "artifacts/benchmarks" / args.checkpoint.parent.parent.name
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "latency.json",
        {
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "imgsz": args.imgsz,
            "batch": 1,
            "warmup": args.warmup,
            "runs": args.runs,
            "latency_ms": timings,
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.quantile(timings, 0.95)),
            "framework": ultralytics.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20
            if cuda
            else None,
            "scope": "Wall-clock predict API on preloaded BGR arrays; includes preprocess/transfer/model/postprocess; excludes disk reads. Not pure GPU kernel time.",
        },
    )
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(timings, bins=30, color="#007C91")
    axis.set(
        xlabel="Measured end-to-end prediction latency (ms)",
        ylabel="Runs",
        title="Warm batch1 inference, validation samples",
    )
    figure.tight_layout()
    figure.savefig(output / "latency.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
