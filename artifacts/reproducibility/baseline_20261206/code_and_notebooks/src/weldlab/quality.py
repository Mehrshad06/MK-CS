"""Image diagnostics and review candidates; these are not weld-quality scores."""

from __future__ import annotations

from pathlib import Path
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage

from .io import read_jsonl, sha256_file, write_json


def image_diagnostics(path: Path) -> dict:
    with Image.open(path) as source:
        source.load()
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        grey = np.asarray(image.convert("L"), dtype=np.float64)
        saturation = np.asarray(image.convert("HSV"), dtype=np.float64)[..., 1]
        return {
            "brightness": float(grey.mean() / 255),
            "contrast": float(grey.std() / 255),
            "laplacian_variance": float(ndimage.laplace(grey).var()),
            "saturation": float(saturation.mean() / 255),
            "phash": str(imagehash.phash(image)),
            "dhash": str(imagehash.dhash(image)),
            "diagnostic_max_side": max(image.size),
        }


class BKTree:
    """Hamming-distance index for 64-bit perceptual hashes."""

    def __init__(self) -> None:
        self.tree = None

    def add(self, value: int, index: int) -> None:
        if self.tree is None:
            self.tree = (value, [index], {})
            return
        node = self.tree
        while True:
            distance = (node[0] ^ value).bit_count()
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = (value, [index], {})
                return
            node = node[2][distance]

    def query(self, value: int, radius: int) -> list[tuple[int, int]]:
        result, stack = [], [self.tree] if self.tree is not None else []
        while stack:
            node = stack.pop()
            distance = (node[0] ^ value).bit_count()
            if distance <= radius:
                result.extend((index, distance) for index in node[1])
            stack.extend(
                child
                for edge, child in node[2].items()
                if distance - radius <= edge <= distance + radius
            )
        return result


def audit_images(root: Path, release: str = "v2", verify_hashes: bool = True) -> dict:
    folder = root / "data/curated" / release
    records = read_jsonl(folder / "manifest.jsonl")
    cache_path = folder / "image_metrics.csv"
    cache = {}
    cache_source = (
        cache_path
        if cache_path.exists()
        else root / "data/curated/v1/image_metrics.csv"
    )
    if cache_source.exists():
        cache = {
            row["sha256"]: row
            for row in pd.read_csv(
                cache_source, dtype={"phash": str, "dhash": str}
            ).to_dict("records")
        }
    metrics, failures = [], []
    for index, row in enumerate(records):
        path = root / row["path"]
        try:
            if verify_hashes and sha256_file(path) != row["sha256"]:
                raise ValueError("Source image hash differs from preserved inventory")
            values = cache.get(row["sha256"]) or image_diagnostics(path)
            metrics.append(
                {
                    "id": row["id"],
                    "sha256": row["sha256"],
                    **{
                        key: values[key]
                        for key in [
                            "brightness",
                            "contrast",
                            "laplacian_variance",
                            "saturation",
                            "phash",
                            "dhash",
                            "diagnostic_max_side",
                        ]
                    },
                }
            )
        except Exception as error:
            failures.append({"id": row["id"], "error": str(error)})
        if (index + 1) % 500 == 0:
            print(f"Image audit {index + 1}/{len(records)}", flush=True)
    pd.DataFrame(metrics).to_csv(cache_path, index=False)
    write_json(
        folder / "image_integrity.json",
        {
            "checked": len(records),
            "hashes_verified": verify_hashes,
            "failures": failures,
        },
    )
    if failures:
        raise RuntimeError(f"{len(failures)} source image integrity failures")
    # Hash similarity is only a review signal; never merge different welds automatically.
    diagnostic = {row["id"]: row for row in metrics}
    tree = BKTree()
    candidates = []
    primary = [
        row
        for row in records
        if row["baseline_subset"] and row["eligible_for_detection"]
    ]
    for index, row in enumerate(primary):
        values = diagnostic[row["id"]]
        phash, dhash = int(values["phash"], 16), int(values["dhash"], 16)
        for previous, phash_distance in tree.query(phash, radius=4):
            other = primary[previous]
            if row["group_id"] == other["group_id"]:
                continue
            other_values = diagnostic[other["id"]]
            dhash_distance = (dhash ^ int(other_values["dhash"], 16)).bit_count()
            ratio = (row["width"] / row["height"]) / (other["width"] / other["height"])
            if dhash_distance <= 6 and 0.9 <= ratio <= 1.1:
                candidates.append(
                    {
                        "image_a": other["id"],
                        "image_b": row["id"],
                        "phash_distance": phash_distance,
                        "dhash_distance": dhash_distance,
                        "cross_split": row["split"] != other["split"],
                        "split_a": other["split"],
                        "split_b": row["split"],
                        "status": "similarity_candidate_not_confirmed_duplicate",
                    }
                )
        tree.add(phash, index)
    fields = [
        "image_a",
        "image_b",
        "phash_distance",
        "dhash_distance",
        "cross_split",
        "split_a",
        "split_b",
        "status",
    ]
    pd.DataFrame(candidates, columns=fields).to_csv(
        folder / "near_duplicate_review.csv", index=False
    )
    result = {
        "image_metrics": len(metrics),
        "similarity_candidates": len(candidates),
        "cross_split_similarity_candidates": sum(
            row["cross_split"] for row in candidates
        ),
        "meaning": "Perceptual similarity is not proof of duplicates; physical specimen independence remains unverified.",
    }
    write_json(folder / "similarity_audit.json", result)
    return apply_similarity_reviews(root, release)


def apply_similarity_reviews(root: Path, release: str = "v2") -> dict:
    """Apply explicit visual-review decisions without altering image identities/groups."""
    folder = root / "data/curated" / release
    frame = pd.read_csv(folder / "near_duplicate_review.csv")
    decisions_file = root / "configs/similarity_decisions.csv"
    decisions = {}
    if decisions_file.exists():
        for row in pd.read_csv(decisions_file).to_dict("records"):
            decisions[tuple(sorted([row["image_a"], row["image_b"]]))] = row
    frame["review_decision"] = "pending"
    frame["reviewer"] = "not_reviewed"
    frame["rationale"] = "requires_visual_review"
    for index, row in frame.iterrows():
        decision = decisions.get(tuple(sorted([row["image_a"], row["image_b"]])))
        if decision:
            for key in ["review_decision", "reviewer", "rationale"]:
                frame.loc[index, key] = decision[key]
    frame.to_csv(folder / "near_duplicate_review.csv", index=False)
    result = {
        "image_metrics": len(pd.read_csv(folder / "image_metrics.csv")),
        "similarity_candidates": len(frame),
        "cross_split_similarity_candidates": int(frame.cross_split.sum()),
        "pending_reviews": int((frame.review_decision == "pending").sum()),
        "meaning": "Similarity was reviewed at image level only; physical specimen independence remains unverified.",
    }
    write_json(folder / "similarity_audit.json", result)
    return result
