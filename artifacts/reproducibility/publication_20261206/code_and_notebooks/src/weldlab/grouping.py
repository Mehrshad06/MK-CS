"""Reconstruct conservative grouping evidence without inventing specimen identities."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

STAMP = re.compile(r"\d{8}_\d{6}")
ORIGINAL_PREFIX = re.compile(r"^(?:(?:orig|original)_)?(?:IMG_)?$", re.IGNORECASE)


class UnionFind:
    def __init__(self) -> None:
        self.parents: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parents.setdefault(key, key)
        if self.parents[key] != key:
            self.parents[key] = self.find(self.parents[key])
        return self.parents[key]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def source_evidence(record: dict) -> dict:
    dataset = record["dataset"]
    if dataset == "D05_SMAW_SS45":
        names = {item["filename"] for item in record.get("source_occurrences", [])}
        stamps = set()
        prefixes = set()
        for name in names:
            match = STAMP.search(name)
            if not match:
                raise ValueError(f"Unparsed SMAW source alias: {name}")
            stamps.add(match.group(0))
            prefixes.add(name[: match.start()])
        if not stamps:
            raise ValueError(f"Missing source aliases: {record['id']}")
        return {
            "group_candidates": sorted("smaw_photo_" + stamp for stamp in stamps),
            "grouping_level": "filename_reconstructed_source_photo",
            "is_original_rendering": any(
                ORIGINAL_PREFIX.fullmatch(prefix) for prefix in prefixes
            ),
            "augmentation_prefixes": sorted(prefixes),
            "specimen_identity_verified": False,
        }
    if dataset == "D04_LoHiWELD":
        prefix = Path(record["canonical_path"]).stem.split("_")[0]
        camera = "high" if record["domain"] == "high_resolution_welds" else "low"
        return {
            "group_candidates": [f"lohi_{camera}_block_{prefix}"],
            "grouping_level": "filename_acquisition_block_proxy",
            "is_original_rendering": True,
            "augmentation_prefixes": [],
            "specimen_identity_verified": False,
        }
    return {
        "group_candidates": ["auxiliary_" + record["sha256"]],
        "grouping_level": "unknown_specimen_identity",
        "is_original_rendering": True,
        "augmentation_prefixes": [],
        "specimen_identity_verified": False,
    }


def assign_groups(records: list[dict]) -> list[dict]:
    """Connect every alias of byte-identical images before assigning any partition."""
    union = UnionFind()
    by_hash: dict[str, list[str]] = defaultdict(list)
    for record in records:
        evidence = source_evidence(record)
        record.update(evidence)
        groups = evidence["group_candidates"]
        for group in groups:
            union.union(groups[0], group)
            by_hash[record["sha256"]].append(group)
    for groups in by_hash.values():
        for group in groups:
            union.union(groups[0], group)
    for record in records:
        record["group_id"] = union.find(record["group_candidates"][0])
    return records
