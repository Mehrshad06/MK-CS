"""Evaluate an existing trained checkpoint against frozen COCO truth."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
from weldlab.io import project_root, read_json, write_json, sha256_file
from weldlab.evaluation import coco_metrics, group_bootstrap, detection_confusion
from weldlab.plots import plot_real_precision_recall, plot_real_confusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Diagnostic threshold; choose on validation before test",
    )
    args = parser.parse_args()
    root = project_root()
    if not args.checkpoint.exists():
        raise FileNotFoundError("A real trained checkpoint is required")
    from ultralytics import YOLO

    truth = read_json(args.export / f"{args.split}.coco.json")
    model = YOLO(str(args.checkpoint))
    detections = []
    for image in truth["images"]:
        result = model.predict(
            args.export / "images" / args.split / image["file_name"],
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.7,
            max_det=100,
            verbose=False,
        )[0]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "image_id": image["id"],
                    "category_id": int(box.cls.item()),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf.item()),
                }
            )
    output = (
        root
        / "artifacts/evaluation"
        / (args.checkpoint.parent.parent.name + "_" + args.split)
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "predictions.coco.json", detections)
    results = coco_metrics(truth, detections)
    results["provenance"] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "export": read_json(args.export / "export.json"),
        "split": args.split,
        "imgsz": args.imgsz,
    }
    write_json(output / "metrics.json", results)
    plot_real_precision_recall(output / "metrics.json", output / "precision_recall.png")
    confusion = detection_confusion(truth, detections, args.conf_threshold)
    write_json(output / "confusion.json", confusion)
    plot_real_confusion(confusion, output / "confusion.png")
    if args.bootstrap:
        write_json(
            output / "group_bootstrap.json",
            group_bootstrap(truth, detections, samples=args.bootstrap),
        )
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
