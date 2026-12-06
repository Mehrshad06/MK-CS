"""Normalized SQLite catalogue of immutable source references and curated decisions."""

from __future__ import annotations

from pathlib import Path
import json
import sqlite3

import pandas as pd

from .io import read_json, read_jsonl, write_json


def build_database(root: Path, release: str = "v2") -> dict:
    folder = root / "data/curated" / release
    rows = read_jsonl(folder / "manifest.jsonl")
    originals = {
        row["id"]: row
        for row in read_jsonl(root / "data/manifests/unified_manifest.jsonl")
    }
    supplemental = root / "data/manifests/hwd_inventory.jsonl"
    if release != "v1" and supplemental.exists():
        originals.update({row["id"]: row for row in read_jsonl(supplemental)})
    database = folder / "weld_catalog.sqlite"
    temporary = database.with_suffix(".building.sqlite")
    # This file is solely a deterministic rebuild product; source/raw files are never removed.
    if temporary.exists():
        temporary.unlink()
    con = sqlite3.connect(temporary)
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
        CREATE TABLE releases(id TEXT PRIMARY KEY, metadata_json TEXT NOT NULL);
        CREATE TABLE sources(id TEXT PRIMARY KEY, paper_id TEXT, url TEXT, licence TEXT, scope TEXT);
        CREATE TABLE papers(id TEXT PRIMARY KEY,title TEXT,doi TEXT,pdf_downloaded INTEGER,reading_scope TEXT,metadata_json TEXT);
        CREATE TABLE groups(group_id TEXT PRIMARY KEY,grouping_level TEXT,specimen_verified INTEGER CHECK(specimen_verified IN (0,1)));
        CREATE TABLE images(id TEXT PRIMARY KEY,source_id TEXT REFERENCES sources(id),path TEXT NOT NULL,sha256 TEXT NOT NULL,
            width INTEGER CHECK(width>0),height INTEGER CHECK(height>0),material TEXT,process TEXT,modality TEXT,domain TEXT,
            group_id TEXT REFERENCES groups(group_id),is_original INTEGER,eligible INTEGER,baseline_subset INTEGER,
            split TEXT CHECK(split IN ('train','val','test','excluded')),status TEXT,quality_percent REAL CHECK(quality_percent IS NULL));
        CREATE TABLE annotations(id TEXT PRIMARY KEY,image_id TEXT REFERENCES images(id),class_name TEXT,class_id INTEGER,
            x1 REAL,y1 REAL,x2 REAL,y2 REAL,repair TEXT,source_xyxy TEXT,CHECK(x2>x1 AND y2>y1));
        CREATE TABLE annotation_changes(id TEXT PRIMARY KEY,image_id TEXT REFERENCES images(id),action TEXT,reason TEXT,source_xyxy TEXT,curated_xyxy TEXT);
        CREATE TABLE source_aliases(image_id TEXT REFERENCES images(id),source_file_id TEXT,filename TEXT,folder TEXT,PRIMARY KEY(image_id,source_file_id));
        CREATE TABLE image_metrics(image_id TEXT PRIMARY KEY REFERENCES images(id),brightness REAL,contrast REAL,laplacian_variance REAL,saturation REAL,phash TEXT,dhash TEXT);
        CREATE TABLE review_queue(image_id TEXT REFERENCES images(id),reason TEXT,resolution TEXT);
        CREATE TABLE experiments(id TEXT PRIMARY KEY,status TEXT,metadata_json TEXT);
        CREATE INDEX images_sha ON images(sha256); CREATE INDEX images_group ON images(group_id);
        CREATE INDEX images_cohort_split ON images(source_id,split,baseline_subset); CREATE INDEX annotations_class ON annotations(class_name);
    """)
    con.execute(
        "INSERT INTO releases VALUES (?,?)",
        (release, json.dumps(read_json(folder / "release.json"))),
    )
    for source in read_json(folder / "sources.json"):
        con.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?)",
            (
                source["id"],
                source["paper"],
                source["url"],
                source["license"],
                source["scope"],
            ),
        )
    for paper in read_json(root / "book/catalog.json"):
        con.execute(
            "INSERT INTO papers VALUES (?,?,?,?,?,?)",
            (
                paper["id"],
                paper["title"],
                paper["doi"],
                int(paper["pdf_downloaded"]),
                paper["read_status"],
                json.dumps(paper, ensure_ascii=False),
            ),
        )
    groups = {row["group_id"]: row["grouping_level"] for row in rows}
    con.executemany("INSERT INTO groups VALUES (?,?,0)", groups.items())
    for row in rows:
        con.execute(
            "INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
            (
                row["id"],
                row["dataset"],
                row["path"],
                row["sha256"],
                row["width"],
                row["height"],
                row["material"],
                row["process"],
                row["modality"],
                row["domain"],
                row["group_id"],
                int(row["is_original_rendering"]),
                int(row["eligible_for_detection"]),
                int(row["baseline_subset"]),
                row["split"],
                row["curation_status"],
            ),
        )
        for box in row["curated_boxes"]:
            con.execute(
                "INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    box["annotation_id"],
                    row["id"],
                    box["class_name"],
                    box["class_id"],
                    *box["xyxy"],
                    box["repair"],
                    json.dumps(box["source_xyxy"]),
                ),
            )
        for occurrence in originals[row["id"]].get("source_occurrences", []):
            con.execute(
                "INSERT OR IGNORE INTO source_aliases VALUES (?,?,?,?)",
                (
                    row["id"],
                    occurrence["id"],
                    occurrence["filename"],
                    occurrence["folder"],
                ),
            )
        for issue in row["issues"]:
            con.execute(
                "INSERT INTO review_queue VALUES (?,?,?)", (row["id"], issue, "pending")
            )
    for change in read_jsonl(folder / "annotation_changes.jsonl"):
        con.execute(
            "INSERT INTO annotation_changes VALUES (?,?,?,?,?,?)",
            (
                change["annotation_id"],
                change["image_id"],
                change["action"],
                change["reason"],
                json.dumps(change["source_xyxy"]),
                json.dumps(change["curated_xyxy"]),
            ),
        )
    metrics_path = folder / "image_metrics.csv"
    if metrics_path.exists():
        for row in pd.read_csv(
            metrics_path, dtype={"phash": str, "dhash": str}
        ).to_dict("records"):
            con.execute(
                "INSERT INTO image_metrics VALUES (?,?,?,?,?,?,?)",
                (
                    row["id"],
                    row["brightness"],
                    row["contrast"],
                    row["laplacian_variance"],
                    row["saturation"],
                    row["phash"],
                    row["dhash"],
                ),
            )
    for experiment in read_json(root / "artifacts/research/experiment_plan.json"):
        con.execute(
            "INSERT INTO experiments VALUES (?,?,?)",
            (experiment["id"], experiment["status"], json.dumps(experiment)),
        )
    con.commit()
    integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
    foreign_keys = con.execute("PRAGMA foreign_key_check").fetchall()
    count = con.execute("SELECT count(*) FROM images").fetchone()[0]
    annotation_count = con.execute("SELECT count(*) FROM annotations").fetchone()[0]
    con.close()
    if integrity != "ok" or foreign_keys or count != len(rows):
        raise RuntimeError("Database validation failed")
    temporary.replace(database)
    result = {
        "integrity_check": integrity,
        "foreign_key_errors": len(foreign_keys),
        "images": count,
        "annotations": annotation_count,
        "path": database.relative_to(root).as_posix(),
    }
    write_json(folder / "database_validation.json", result)
    return result
