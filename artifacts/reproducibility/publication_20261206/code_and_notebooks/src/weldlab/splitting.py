"""Deterministic, group-disjoint partitions balanced on source-label presence."""

from __future__ import annotations

from collections import defaultdict
import numpy as np


def balanced_group_split(
    records: list[dict], seed: int = 42, candidates: int = 3000
) -> dict[str, str]:
    """Assign 60/20/20 of groups, selecting label-balanced partitions before training.

    Only original renderings determine the objective: offline augmentation must not
    change stratification. The frozen test partition cannot select models or thresholds.
    This does not certify independence of unknown physical specimens.
    """
    groups = sorted({row["group_id"] for row in records})
    if len(groups) < 5:
        raise ValueError("At least five independent grouping blocks are required.")
    labels = sorted(
        {box["class_name"] for row in records for box in row["curated_boxes"]}
    )
    index = {group: i for i, group in enumerate(groups)}
    label_index = {label: i for i, label in enumerate(labels)}
    label_counts = np.zeros((len(groups), len(labels)), dtype=float)
    images = np.zeros(len(groups), dtype=float)
    for row in records:
        if not row["is_original_rendering"]:
            continue
        i = index[row["group_id"]]
        images[i] += 1
        for label in {box["class_name"] for box in row["curated_boxes"]}:
            label_counts[i, label_index[label]] += 1
    validation_n = max(1, round(0.2 * len(groups)))
    test_n = max(1, round(0.2 * len(groups)))
    train_n = len(groups) - validation_n - test_n
    rng = np.random.default_rng(seed)
    best: tuple[float, tuple] | None = None
    target = np.array([0.6, 0.2, 0.2])
    for _ in range(candidates):
        order = rng.permutation(len(groups))
        parts = (
            order[:train_n],
            order[train_n : train_n + validation_n],
            order[train_n + validation_n :],
        )
        observed = np.array([label_counts[part].sum(axis=0) for part in parts])
        totals = np.maximum(1, label_counts.sum(axis=0))
        fractions = observed / totals
        score = float(((fractions - target[:, None]) ** 2).mean())
        image_fractions = np.array([images[part].sum() for part in parts]) / max(
            1, images.sum()
        )
        score += float(((image_fractions - target) ** 2).mean())
        score += float((observed == 0).sum()) * 10
        if best is None or score < best[0]:
            best = (score, tuple(tuple(int(i) for i in part) for part in parts))
    assert best is not None
    return {
        groups[i]: split
        for split, part in zip(("train", "val", "test"), best[1])
        for i in part
    }


def assert_disjoint(records: list[dict]) -> dict:
    group_parts: dict[str, set] = defaultdict(set)
    hash_parts: dict[str, set] = defaultdict(set)
    for row in records:
        if row.get("split") in {"train", "val", "test"}:
            group_parts[row["group_id"]].add(row["split"])
            hash_parts[row["sha256"]].add(row["split"])
    group_leaks = [key for key, parts in group_parts.items() if len(parts) != 1]
    hash_leaks = [key for key, parts in hash_parts.items() if len(parts) != 1]
    if group_leaks or hash_leaks:
        raise AssertionError(
            f"Partition leakage: {len(group_leaks)} groups, {len(hash_leaks)} image hashes"
        )
    return {
        "group_leakages": 0,
        "exact_hash_leakages": 0,
        "groups_checked": len(group_parts),
        "hashes_checked": len(hash_parts),
    }
