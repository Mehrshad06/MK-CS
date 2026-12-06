"""Validate deliverable links and freeze the reviewed data manifest and code lineage."""

from __future__ import annotations

from html.parser import HTMLParser
import json
import xml.etree.ElementTree as ET

import nbformat

from weldlab.io import project_root, read_json, sha256_file, write_json


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src"}:
                self.targets.append(value)


def main():
    root = project_root()
    folder = root / "data/curated/v2"
    notebook_validation = []
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        code = [cell for cell in nb.cells if cell.cell_type == "code"]
        errors = [
            output
            for cell in code
            for output in cell.get("outputs", [])
            if output.output_type == "error"
        ]
        if errors or any(cell.execution_count is None for cell in code):
            raise RuntimeError("Notebook has errors or unexecuted cells: " + str(path))
        notebook_validation.append(
            {
                "path": path.relative_to(root).as_posix(),
                "executed_code_cells": len(code),
                "error_outputs": 0,
            }
        )
    missing = []
    for path in [root / "START_HERE.html", root / "artifacts/figures/v2/gallery.html"]:
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for target in parser.targets:
            if (
                not target.startswith(("https://", "http://", "#", "data:"))
                and not (path.parent / target).exists()
            ):
                missing.append(str(path.parent / target))
    if missing:
        raise RuntimeError("Missing report links: " + repr(missing))
    test_xml = ET.parse(root / "artifacts/logs/tests.xml").getroot()
    suites = list(test_xml) if test_xml.tag == "testsuites" else [test_xml]
    test_summary = {
        key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
        for key in ["tests", "failures", "errors", "skipped"]
    }
    if test_summary["failures"] or test_summary["errors"] or test_summary["skipped"]:
        raise RuntimeError("Tests failed or were skipped")
    code_files = (
        sorted((root / "src").rglob("*.py"))
        + sorted((root / "scripts").glob("*.py"))
        + sorted((root / "tests").glob("*.py"))
    )
    code_hashes = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in code_files
    }
    frozen = {
        "release": "v2",
        "frozen_date": "2026-12-06",
        "manifest_sha256": sha256_file(folder / "manifest.jsonl"),
        "requirements_lock_sha256": sha256_file(root / "requirements-lock.txt"),
        "input_lineage": read_json(folder / "release.json")["input_manifests"],
        "code_sha256": code_hashes,
        "tests": test_summary,
        "notebooks": notebook_validation,
        "publication_ready_external_test": False,
        "model_trained": False,
        "scope": "Reviewed internal grouped detection benchmark; new source/label/split changes require a new release. Unknown physical specimen identities remain explicit.",
    }
    write_json(folder / "FROZEN.json", frozen)
    write_json(
        root / "artifacts/logs/final_validation.json",
        {
            "report_links_missing": missing,
            "tests": test_summary,
            "executed_notebooks": len(notebook_validation),
            "notebook_error_outputs": 0,
            "plots": len(list((root / "artifacts/figures/v2").glob("*.png"))),
            "source_image_failures": read_json(folder / "image_integrity.json")[
                "failures"
            ],
            "database": read_json(folder / "database_validation.json"),
        },
    )
    source = next(
        source
        for source in read_json(root / "data/manifests/dataset_registry.json")
        if source["id"] == "D01_HWD"
    )
    (root / "data/raw/D01_HWD/SOURCE_AND_LICENSE.txt").write_text(
        "\n".join(str(k) + ": " + str(v) for k, v in source.items())
        + "\nVerified archive metadata: download_verified.json\nCurrent role: supplemental coarse-label cohort.\n",
        encoding="utf-8",
    )
    memory = root / "book/MASTER_MEMORY.txt"
    text = memory.read_text(encoding="utf-8")
    update = "\nPHASE2 UPDATE: Current data/curated/v2,10183 records/10162 hashes;3392 baseline originals; six executed notebooks and16 descriptive figures. HWD now downloaded:9831 archived boxes versus7560 paper-reported; keep coarse/auxiliary. All14 papers mapped in artifacts/research/literature_to_design.csv. No model trained. Start START_HERE.html and RESUME_AI.txt.\n"
    if "PHASE2 UPDATE:" not in text:
        memory.write_text(text + update, encoding="utf-8")
    print(
        json.dumps(
            {
                "frozen": "v2",
                "tests": test_summary,
                "executed_notebooks": len(notebook_validation),
                "missing_links": len(missing),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
