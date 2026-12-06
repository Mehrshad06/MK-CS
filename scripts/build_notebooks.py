"""Create and execute reviewable notebooks against the actual curated release."""

from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from weldlab.io import project_root, write_json


def build_notebooks(root: Path, execute: bool = True) -> list[dict]:
    folder = root / "notebooks"
    folder.mkdir(exist_ok=True)
    kernel_root = root / "work/jupyter"
    specification = kernel_root / "kernels/weldlab/kernel.json"
    write_json(
        specification,
        {
            "argv": [
                str(root / ".venv/Scripts/python.exe"),
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Python (WeldLab .venv)",
            "language": "python",
        },
    )
    os.environ["JUPYTER_PATH"] = str(kernel_root)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(kernel_root / "runtime")
    (kernel_root / "runtime").mkdir(exist_ok=True)
    os.environ["IPYTHONDIR"] = str(root / "work/ipython")
    os.environ["MPLCONFIGDIR"] = str(root / "work/matplotlib")
    setup = """from pathlib import Path
import json, sys, sqlite3
import pandas as pd
from IPython.display import display, Image, Markdown
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
from weldlab.io import read_json, read_jsonl
RELEASE = ROOT / "data/curated/v2"
rows = read_jsonl(RELEASE / "manifest.jsonl")
images = pd.read_csv(RELEASE / "images.csv")
objects = pd.read_csv(RELEASE / "objects.csv")
release = read_json(RELEASE / "release.json")
pd.set_option("display.max_colwidth", 125)
def figure(name):
    display(Image(filename=str(ROOT / "artifacts/figures/v2" / (name + ".png"))))
print("WeldLab", release["package_version"], "| release", release["release"], "| Python", sys.version.split()[0])
"""
    notebooks = []

    def add(name, title, intro, cells):
        nb = nbf.v4.new_notebook()
        nb.metadata.update(
            kernelspec={
                "display_name": "Python (WeldLab .venv)",
                "language": "python",
                "name": "weldlab",
            },
            language_info={"name": "python", "version": "3.12"},
        )
        nb.cells = [
            nbf.v4.new_markdown_cell("# " + title + "\n\n" + intro),
            nbf.v4.new_code_cell(setup),
        ]
        for kind, body in cells:
            nb.cells.append(
                nbf.v4.new_markdown_cell(body)
                if kind == "md"
                else nbf.v4.new_code_cell(body)
            )
        path = folder / (name + ".ipynb")
        nbf.write(nb, path)
        if execute:
            print("Executing", path.name, flush=True)
            client = NotebookClient(
                nb,
                timeout=240,
                kernel_name="weldlab",
                resources={"metadata": {"path": str(root)}},
                allow_errors=False,
            )
            client.execute()
            nbf.write(nb, path)
        notebooks.append(
            {
                "notebook": path.relative_to(root).as_posix(),
                "executed": execute,
                "code_cells": sum(cell.cell_type == "code" for cell in nb.cells),
                "error_outputs": sum(
                    output.output_type == "error"
                    for cell in nb.cells
                    if cell.cell_type == "code"
                    for output in cell.get("outputs", [])
                ),
            }
        )

    add(
        "00_scope_and_literature",
        "دامنه پروژه و استفاده مستند از مقاله‌ها",
        "این دفترچه پیوند هر ۱۴ منبع با تصمیم‌های پروژه را نشان می‌دهد. دسترسی به چکیده با مطالعه متن کامل یکسان معرفی نشده است.\n\nThe deliverable is a data/research foundation. No detector has been trained and no weld-integrity percentage is inferred.",
        [
            (
                "md",
                "## Evidence to implementation\nدامنه فعلی: تشخیص عیوب قابل مشاهده در سطح جوش. فرایند، جنس، هندسه اتصال و پذیرش استاندارد، متغیرهای جدا هستند.",
            ),
            (
                "code",
                "evidence = pd.read_csv(ROOT / 'artifacts/research/literature_to_design.csv')\nassert set(evidence.paper_id) == {f'P{i:02d}' for i in range(1, 15)}\ndisplay(evidence[['paper_id','topic','project_application','limitation','pdf_downloaded']])",
            ),
            (
                "md",
                "## Claims that the data cannot support\nNo verified physical-specimen identities, universal material classifier, internal NDT labels or validated0–100 quality rubric exist. A visual detector cannot inherit the97% score of a3D laser scanner.",
            ),
            (
                "code",
                "display(pd.DataFrame({'limitation': release['limitations']}))\ndisplay(pd.read_csv(ROOT / 'book/catalog.csv')[['id','year','journal','JIF_quartile_2024','pdf_downloaded']])",
            ),
            (
                "md",
                "## Proposed scientific contribution\nA leakage-audited, provenance-preserving benchmark; source-photo grouping; honest cross-domain evaluation; compute-matched baselines; and a controlled small-target study. Novelty and superiority remain hypotheses until tested.",
            ),
        ],
    )
    add(
        "01_inventory_and_data_quality",
        "ممیزی موجودی و کیفیت داده",
        "هر تصویر به منبع و نوع نما متصل است. عکس مقطع، ماسک با معنای نامشخص و عکس سطح در یک مسئله آموزشی ادغام نشده‌اند.",
        [
            (
                "code",
                "display(images.groupby(['dataset','modality'], observed=True).agg(image_records=('id','size'), groups=('group_id','nunique')))\nassert images.id.is_unique\nassert images.sha256.nunique() == release['unique_hashes']\ndisplay(read_json(RELEASE / 'image_integrity.json'))",
            ),
            (
                "code",
                "figure('01_inventory')\nfigure('03_source_dimensions')\nfigure('13_metadata_coverage')",
            ),
            (
                "md",
                "## Mechanical annotation corrections\nOnly overflows up to0.5 source pixels are clipped in derived annotations, with old/new coordinates recorded. Larger/degenerate geometry quarantines the image; no raw source annotation is overwritten.",
            ),
            (
                "code",
                "changes = pd.read_csv(RELEASE / 'annotation_changes.csv')\ndisplay(changes.groupby(['action','reason']).size().rename('annotations').to_frame())\ndisplay(changes.head())\nfigure('11_annotation_repairs')",
            ),
            (
                "code",
                "queue = pd.read_csv(RELEASE / 'review_queue.csv')\ndisplay(queue.groupby('dataset').size().rename('review_or_auxiliary_images').to_frame())\ndisplay(read_json(RELEASE / 'similarity_audit.json'))",
            ),
        ],
    )
    add(
        "02_grouping_and_frozen_splits",
        "گروه‌بندی و تقسیم ثابت بدون نشت ثبت‌شده",
        "تصاویر افزوده و برش‌های یک عکس اولیه نباید در دو بخش قرار بگیرند. گروه عکس اولیه با هویت قطعه فیزیکی یکی نیست؛ این محدودیت به‌خصوص در LoHi ثبت شده است.",
        [
            (
                "code",
                "from weldlab.splitting import assert_disjoint\nchecks = assert_disjoint(rows)\ndisplay(checks)\nsmaw = [r for r in rows if r['cohort'] == 'smaw']\nassert len({r['group_id'] for r in smaw}) == 71\nassert sum(r['is_original_rendering'] for r in smaw) == 448\nassert all(r['is_original_rendering'] for r in rows if r['baseline_subset'] and r['split'] in {'val','test'})",
            ),
            (
                "code",
                "display(pd.read_csv(RELEASE / 'split_summary.csv'))\nfigure('09_new_partitions')\nfigure('10_leakage_audit')\nfigure('12_effective_sample_units')",
            ),
            (
                "md",
                "## How balancing was chosen\nA fixed seed and3000 candidate group assignments balance original-image counts and multi-label class presence before any model is trained. The test set is frozen; future model/threshold selection uses validation only. Test sample size is reported in groups as well as images.",
            ),
            (
                "code",
                "figure('14_group_class_coverage')\nreviews = pd.read_csv(RELEASE / 'near_duplicate_review.csv')\ndisplay(reviews[['image_a','image_b','cross_split','review_decision','rationale']])",
            ),
        ],
    )
    add(
        "03_exploratory_analysis",
        "تحلیل اکتشافی و نمودارهای داده واقعی",
        "تمام نمودارهای این دفترچه از فایل‌های همین پروژه محاسبه شده‌اند. هیچ منحنی آموزش، دقت یا ماتریس خطای مدل به‌صورت فرضی ساخته نشده است.",
        [
            (
                "code",
                "display(objects[objects.baseline_subset].groupby(['cohort','class_name'], observed=True).size().rename('objects').to_frame())\nfigure('02_class_balance')\nfigure('05_label_cooccurrence')",
            ),
            (
                "md",
                "## Target scale and position\nObject dimensions are measured in original cropped pixels and normalized area. Increasing input resolution cannot recreate absent source detail; it is an experiment rather than a guaranteed improvement.",
            ),
            ("code", "figure('04_target_scale')\nfigure('06_target_positions')"),
            (
                "md",
                "## Camera/domain diagnostics\nBrightness, contrast and focus proxies measure image characteristics. They do not measure weld strength, penetration or compliance.",
            ),
            (
                "code",
                "figure('07_lighting')\nfigure('08_focus_diagnostic')\nfigure('15_annotation_examples')",
            ),
            (
                "code",
                "index = pd.read_csv(ROOT / 'artifacts/figures/v2/index.csv')\ndisplay(index[['figure','title','interpretation']])",
            ),
        ],
    )
    add(
        "04_database_and_training_exports",
        "دیتابیس قابل پرس‌وجو و خروجی استاندارد آموزش",
        "SQLite مرجع جست‌وجو است و تصاویر در فایل‌های اصلی می‌مانند. خروجی YOLO و COCO فقط از manifest پالایش‌شده ساخته می‌شود؛ پوشه‌های نمایشی کلاس‌ها ورودی آموزش نیستند.",
        [
            (
                "code",
                "with sqlite3.connect(RELEASE / 'weld_catalog.sqlite') as db:\n    display(pd.read_sql_query('SELECT source_id, modality, count(*) AS images, sum(eligible) AS eligible FROM images GROUP BY source_id,modality', db))\n    display(pd.read_sql_query(\"SELECT source_id,split,count(*) AS images FROM images WHERE baseline_subset=1 GROUP BY source_id,split\", db))\n    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'\n    assert not db.execute('PRAGMA foreign_key_check').fetchall()",
            ),
            (
                "code",
                "from weldlab.export import export_dataset\nexports = [export_dataset(ROOT, cohort) for cohort in ['smaw','lohi']]\ndisplay(pd.DataFrame(exports)[['cohort','variant','images','split_counts','group_counts']])",
            ),
            (
                "md",
                "## Export checks\nClass IDs are cohort-specific. All boxes are positive-area and within source boundaries. Validation/test use processed originals only. Images are hardlinked where supported and must not be edited in place.",
            ),
            (
                "code",
                "from weldlab.annotations import to_yolo\nfor cohort in ['smaw', 'lohi']:\n    folder = ROOT / f'data/exports/v2/{cohort}_originals'\n    for split in ['train','val','test']:\n        coco = read_json(folder / f'{split}.coco.json')\n        assert len(coco['images']) == len(list((folder / 'images' / split).glob('*')))\n        assert all(a['bbox'][2] > 0 and a['bbox'][3] > 0 for a in coco['annotations'])\nprint('YOLO/COCO image counts and positive box dimensions checked.')",
            ),
        ],
    )
    add(
        "05_experiment_design_and_real_evaluation",
        "طراحی آزمایش‌ها و ارزیابی نتایج واقعی",
        "این فاز آماده‌سازی داده و کد است. انتخاب بهترین تشخیص نیازمند آموزش و آزمون واقعی است؛ در این دفترچه اجرای سنگین به‌صورت پیش‌فرض شروع نمی‌شود.",
        [
            (
                "code",
                "plan = pd.read_csv(ROOT / 'artifacts/research/experiment_plan.csv')\ndisplay(plan[['id','priority','model','purpose','ablation','status','sources']])",
            ),
            (
                "md",
                "## Baseline and comparison order\n1. YOLO11n on each cohort independently.\n2. YOLO11s and the currently supported YOLO26n/s under a matched budget.\n3. RT-DETR comparator after establishing the baseline.\n4. Resolution, train augmentation and imbalance ablations, one factor at a time.\n\nReport official COCO mAP50:95, class AP/recall, source-group bootstrap intervals, three retraining seeds, latency and VRAM. An8GB GPU is available; batch4 is an initial configuration, not a measured optimum. Official COCO model rankings are not weld benchmark results.",
            ),
            (
                "code",
                "import yaml\nfor cohort in ['smaw','lohi']:\n    config = yaml.safe_load((ROOT / f'configs/baseline_{cohort}.yaml').read_text())\n    display(config)",
            ),
            (
                "md",
                "## Commands for the training phase\nAfter choosing the experiment and installing appropriate GPU training dependencies:\n```powershell\n.\\.venv\\Scripts\\python.exe scripts/train_detector.py --config configs/baseline_smaw.yaml\n```\nThe trainer selects on validation. `scripts/evaluate_detector.py` evaluates an actual checkpoint using frozen COCO truth, optionally bootstrapping source groups. No test tuning or repeated winner selection on test is permitted by the research protocol.",
            ),
            (
                "code",
                "results = sorted((ROOT / 'artifacts/evaluation').glob('*/metrics.json')) if (ROOT / 'artifacts/evaluation').exists() else []\nif results:\n    display(pd.DataFrame([{'run':path.parent.name, **read_json(path)['metrics']} for path in results]))\nelse:\n    print('No trained-model results exist. PR, confusion/error and learning curves must wait for real predictions; no scores are invented.')",
            ),
            (
                "md",
                "## Publication and deployment limitations\nCurrent cohorts are positive-only annotated imagery; add expert-reviewed defect-free and non-weld negatives before estimating deployment false-alarm rates. New materials, sites, cameras and independent physical specimens are required for an external test. There is no validated0–100 weld-integrity target.",
            ),
        ],
    )
    write_json(root / "artifacts/logs/notebook_execution.json", notebooks)
    return notebooks


if __name__ == "__main__":
    print(json.dumps(build_notebooks(project_root()), ensure_ascii=False, indent=2))
