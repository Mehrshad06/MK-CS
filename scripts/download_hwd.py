"""Retrieve the publicly licensed Zenodo record with the standard Python HTTP client."""

from __future__ import annotations
import hashlib
import urllib.request
import zipfile
from weldlab.io import project_root, write_json


def main():
    root = project_root()
    folder = root / "data/raw/D01_HWD"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "HWDD.zip"
    url = "https://zenodo.org/api/records/23468201/files/HWDD.zip/content"
    if not target.exists():
        temporary = target.with_suffix(".partial")
        with (
            urllib.request.urlopen(url, timeout=90) as response,
            temporary.open("wb") as stream,
        ):
            if response.status != 200:
                raise RuntimeError("Archive request failed")
            while block := response.read(1024 * 1024):
                stream.write(block)
        if temporary.stat().st_size != 506915860:
            raise ValueError("Size differs from Zenodo record")
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP CRC verification failed")
        if (
            hashlib.md5(temporary.read_bytes()).hexdigest()
            != "d4e73d756ded289ef5bf72004d27b1b7"
        ):
            raise ValueError("Published MD5 does not match")
        temporary.replace(target)
    write_json(
        folder / "download_verified.json",
        {
            "url": url,
            "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "published_md5_verified": True,
            "zip_crc_verified": True,
        },
    )
    with zipfile.ZipFile(target) as archive:
        print(
            "HWD verified",
            len(archive.namelist()),
            "entries",
            archive.namelist()[:25],
            flush=True,
        )


if __name__ == "__main__":
    main()
