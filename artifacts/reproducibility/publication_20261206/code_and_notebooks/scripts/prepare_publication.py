"""Prepare compressed metadata and an explicit, reviewable Git publication scope."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "data/published_metadata"
    folder.mkdir(exist_ok=True)
    records, excluded = [], []
    candidates = list((ROOT / "data").rglob("*")) + list(
        (ROOT / "artifacts/evaluation").rglob("*")
    )
    for path in sorted(candidates):
        if not path.is_file() or "published_metadata" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith(("data/raw/", "data/by_material/", "data/by_defect/")):
            continue
        if (
            path.suffix not in {".json", ".jsonl", ".csv", ".sqlite"}
            or path.stat().st_size <= 2_000_000
        ):
            continue
        raw = path.read_bytes()
        compressed = gzip.compress(raw, compresslevel=9, mtime=0)
        name = relative.replace("/", "__") + ".gz"
        (folder / name).write_bytes(compressed)
        records.append(
            {
                "path": relative,
                "bundle": name,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
            }
        )
        excluded.append(relative)
    (folder / "index.json").write_text(
        json.dumps({"format": "gzip-original-bytes-v1", "files": records}, indent=2)
        + "\n"
    )
    patterns = """# Runtime environments and private/local scratch
.venv/
.venv-train/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/
.env
.env.*
work/**
!work/README.md
# Unmodified third-party raw images/archives remain local
data/raw/**
!data/raw/**/
!data/raw/**/README.md
!data/raw/**/PROJECT_README.md
data/by_material/**
!data/by_material/README.md
data/by_defect/**
!data/by_defect/README.md
data/exports/**/images/
data/exports/**/labels/
*.cache
*.npy
*.zip
*.7z
*.whl
# Bibliographic evidence and original memory notes, not full third-party PDFs/text
book/**
!book/**/
!book/README.md
!book/catalog.json
!book/catalog.csv
!book/MASTER_MEMORY.txt
!book/**/README.md
!book/**/metadata.json
!book/**/summary_memory.txt
# Final model weights only; optimizer and pretrained/runtime copies stay local
*.pt
*.onnx
!models/trained/**/best.pt
models/pretrained/
artifacts/training/**/weights/
artifacts/training/**/recovery/
artifacts/training/recovery_smoke/
artifacts/logs/*.log
artifacts/logs/*console*.txt
"""
    (ROOT / ".gitignore").write_text(
        patterns
        + "\n# Original large metadata is losslessly stored in data/published_metadata\n"
        + "\n".join(excluded)
        + "\n",
        encoding="utf-8",
    )
    report = {
        "raw_data_local_only": True,
        "papers_fulltext_local_only": True,
        "metadata_bundles": len(records),
        "metadata_original_bytes": sum(r["bytes"] for r in records),
        "third_party_notice": "THIRD_PARTY_NOTICES.md",
        "method": "Explicit gitignore; original local files preserved",
    }
    (ROOT / "docs/publication_scope.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
