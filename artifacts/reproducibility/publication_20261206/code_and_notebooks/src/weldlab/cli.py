"""One-command entry points for the reproducible data workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import project_root, write_json


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="WeldLab provenance-aware research pipeline"
    )
    parser.add_argument(
        "command",
        choices=["curate", "audit", "plan", "database", "figures", "export", "all"],
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--release", default="v2")
    parser.add_argument("--cohort", choices=["smaw", "lohi"], default="smaw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-augmented-train", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve() if args.root else project_root()
    log = {}
    if args.command in {"curate", "all"}:
        from .curation import build_release

        log["curation"] = build_release(root, args.release, args.seed)
        print("Versioned curation complete", flush=True)
    if args.command in {"audit", "all"}:
        from .quality import audit_images

        log["audit"] = audit_images(root, args.release)
        print("Image audit complete", flush=True)
    if args.command in {"plan", "all"}:
        from .experiments import build_research_plan

        log["plan"] = {"experiments": len(build_research_plan(root))}
    if args.command in {"database", "all"}:
        from .database import build_database

        log["database"] = build_database(root, args.release)
    if args.command in {"export", "all"}:
        from .export import export_dataset

        cohorts = ["smaw", "lohi"] if args.command == "all" else [args.cohort]
        log["exports"] = [
            export_dataset(root, cohort, args.release, args.offline_augmented_train)
            for cohort in cohorts
        ]
    if args.command in {"figures", "all"}:
        from .plots import build_figures

        log["figures"] = {"count": len(build_figures(root, args.release))}
    write_json(root / "artifacts/logs" / f"pipeline_{args.command}.json", log)
    print(json.dumps(log, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
