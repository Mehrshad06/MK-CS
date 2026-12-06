"""Restore original metadata bytes safely; never downloads or overwrites raw data."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "data/published_metadata"
    index = json.loads((folder / "index.json").read_text())
    restored = 0
    for item in index["files"]:
        target = (root / item["path"]).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Metadata path escapes repository")
        source = (folder / item["bundle"]).resolve()
        if not source.is_relative_to(folder):
            raise ValueError("Bundle path escapes metadata folder")
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(
                    f"Existing metadata differs; refusing overwrite: {target}"
                )
            continue
        packed = source.read_bytes()
        if hashlib.sha256(packed).hexdigest() != item["compressed_sha256"]:
            raise ValueError(f"Compressed checksum failed: {source}")
        raw = gzip.decompress(packed)
        if (
            len(raw) != item["bytes"]
            or hashlib.sha256(raw).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Metadata checksum failed: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        restored += 1
    print(
        f"Metadata restored: {restored}; existing matching files preserved. Raw photos not downloaded."
    )


if __name__ == "__main__":
    main()
