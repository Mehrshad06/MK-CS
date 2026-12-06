"""Generate the offline project entry point and evidence-backed research documentation."""

from __future__ import annotations

from collections import defaultdict
import html
from pathlib import Path
import platform
import subprocess
import sys

import pandas as pd

from weldlab.io import project_root, read_json, read_jsonl, write_json


def build_documentation(root: Path, release: str = "v2") -> None:
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    folder = root / "data/curated" / release
    metadata = read_json(folder / "release.json")
    figures = read_json(root / "artifacts/figures" / release / "index.json")
    exports = [
        read_json(root / f"data/exports/{release}/{cohort}_originals/export.json")
        for cohort in ["smaw", "lohi"]
    ]
    plan = read_json(root / "artifacts/research/experiment_plan.json")
    integrity = read_json(folder / "image_integrity.json")
    similarity = read_json(folder / "similarity_audit.json")
    supplemental = read_jsonl(root / "data/manifests/hwd_inventory.jsonl")
    hashes = defaultdict(list)
    for row in supplemental:
        hashes[row["sha256"]].append(row)
    hwd_leaks = [
        {
            "sha256": sha,
            "image_ids": [r["id"] for r in group],
            "source_partitions": sorted({r["domain"] for r in group}),
        }
        for sha, group in hashes.items()
        if len({r["domain"] for r in group}) > 1
    ]
    write_json(
        folder / "hwd_source_split_audit.json",
        {
            "cross_partition_exact_hash_groups": hwd_leaks,
            "count": len(hwd_leaks),
            "used_as_independent_test": False,
        },
    )
    notebook_log = (
        read_json(root / "artifacts/logs/notebook_execution.json")
        if (root / "artifacts/logs/notebook_execution.json").exists()
        else []
    )
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "source_package": "0.2.0",
        "release": release,
        "gpu": "NVIDIA GeForce RTX4070 Laptop GPU",
        "reported_vram_MiB": 8188,
        "reported_driver": "572.83",
        "training_framework_installed": False,
        "gpu_training_executed": False,
    }
    write_json(root / "artifacts/logs/environment.json", environment)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
        capture_output=True,
        text=True,
        check=True,
    )
    (root / "requirements-lock.txt").write_text(freeze.stdout, encoding="utf-8")
    repairs = metadata["annotation_actions"]
    protocol = f"""پروتکل پژوهش WeldLab ـ نسخه {release}

هدف فعلی
تشخیص و مکان‌یابی عیوب قابل مشاهده در سطح جوش از تصویر معمولی. پیش‌بینی فرایند، جنس، هندسه و پذیرش استاندارد مسئله‌های جدا هستند. تشخیص عیب داخلی و درصد سلامت مکانیکی از عکس سطح ادعا نمی‌شود.

داده و واحد آماری
موجودی: {metadata["inventory_images"]:,} رکورد و {metadata["unique_hashes"]:,} هش متفاوت. بنچمارک اولیه: {metadata["baseline_images"]:,} تصویر پالایش‌شده، بدون افزایش داده آفلاین در اعتبارسنجی/آزمون.
SMAW: ۴۴۸ تصویر پردازش‌شده مرتبط با ۷۱ عکس اولیه. شناسه عکس از تمام نام‌های هم‌محتوا استخراج شد؛ عکس اولیه الزاماً قطعه فیزیکی مستقل نیست.
LoHi: ۲۹۴۴ تصویر با برچسب قابل استفاده، با حفظ چهار کلاس pore/deposit/discontinuity/stain. گروه‌های فایل به‌صورت محافظه‌کارانه در بلوک‌های ثبت نگه داشته شده‌اند؛ تطبیق قطعه فیزیکی بین دوربین‌ها معلوم نیست.
HWD: ۳۵۱۰ تصویر، ۳۴۹۰ هش و ۹۸۳۱ کادر در آرشیو دریافت‌شده. مقاله P10 تعداد۷۵۶۰ کادر را گزارش می‌کند؛ این اختلاف نسخه باید با منبع تطبیق داده شود. برچسب‌های HWD سه گروه کلی‌اند و به عیب دقیق تبدیل نشده‌اند. جنس فولاد/آلومینیوم در سطح مجموعه معلوم است، در سطح تک‌عکس معلوم نیست. این مجموعه فعلاً داده کمکی است.

پالایش
منبع خام تغییر نکرده است. {repairs.get("clip_subpixel", 0)} بیرون‌زدگی حداکثر نیم‌پیکسلی در کادرهای مشتق clip شد؛ {repairs.get("quarantine", 0)} کادر نامعتبر کنار گذاشته شد و تصویر اصلی مسئله‌دار از بنچمارک اصلی خارج شد. annotation_changes.jsonl هندسه قبل/بعد و دلیل را نگه می‌دارد.
آستانه نیم‌پیکسل یک سیاست اصلاح گردکردن مختصات است، حد پذیرش جوش یا قانون ISO نیست.
عکس مقطع برش/پولیش/اچ‌شده D03 و ماسک‌های با معنای نامشخص D02 مستقل مانده‌اند. فقدان برچسب به معنی جوش سالم نیست؛ ۷۷ عکس LoHi با annotation خالی در صف بازبینی‌اند. مجوزهای مبهم علامت خورده‌اند.

تقسیم و قفل آزمون
بذر۴۲ و ۳۰۰۰ کاندید تخصیص گروه، با هدف۶۰/۲۰/۲۰ از گروه‌ها و توازن چندبرچسبی، پیش از هر آموزش استفاده شده است. آموزش/اعتبارسنجی/آزمون درون هر cohort جدا ساخته شده‌اند. اشتراک گروه و هش در خروجی صفر است.
در SMAW همه مشتق‌های یک عکس اولیه در یک split هستند. نسخه پایه فقط renderingهای اصلی پردازش‌شده را استفاده می‌کند. تصاویر افزوده آفلاین فقط در آزمایش E05 و فقط در گروه‌های آموزش قابل اضافه شدن‌اند.
مرور pHash/dHash یک زوج مشابه میان بلوک‌های LoHi پیدا کرد. هر دو تصویر کامل بازبینی تصویری شدند؛ جزئیات سطح متفاوت‌اند و نسخه کپی/تغییرمقیاس روشن نبود. این نتیجه هویت مستقل قطعه را اثبات نمی‌کند. تصمیم و دلیل ثبت شده‌اند؛ هیچ دو قطعه‌ای خودکار ادغام نشد.
مجموعه test برای تنظیم مدل، آستانه اطمینان، تعداد epoch یا انتخاب بهترین مدل استفاده نشود. انتخاب‌ها با train/val نهایی شوند؛ سپس آزمون نهایی و گزارش همه پیکربندی‌های ازپیش‌ثبت‌شده انجام شود. برای ادعای صنعتی، مجموعه خارجی از قطعات و محل ثبت مستقل لازم است.

آزمایش‌های مرحله بعد
۱) baselineهای YOLO11n/s، با الهام از مقاله‌های موجود و داده ثابت.
۲) مقایسه YOLO26n/s به‌عنوان مدل فعلی پشتیبانی‌شده در مستند رسمی، بدون تعمیم رتبه COCO به جوش.
۳) RT-DETR به‌عنوان خانواده متفاوت؛ هزینه محاسباتی، همگرایی و VRAM واقعاً اندازه‌گیری شوند.
۴) اندازه ورودی۶۴۰/۹۶۰ با حفظ نسبت تصویر؛ جزئیات ازبین‌رفته در منبع با بزرگ‌نمایی بازسازی نمی‌شوند.
۵) augmentation فقط آموزش، و آزمون کنترل‌شده افزایش داده آفلاین؛ نمونه‌های هم‌خانواده وزن مؤثر داده را زیاد جلوه ندهند.
۶) توازن کلاس و سپس تنها یک تغییر attention/feature-fusion بر اساس تحلیل خطا. افزودن چند ماژول هم‌زمان برای ادعای برتری معتبر کافی نیست.
۷) مسیر بعدیِ پژوهشی: مدل با headهای جدا برای واژگان منابع، یا small-object head، همراه کنترل هزینه. این‌ها فرضیه‌اند و هنوز پیاده‌سازی/نتیجه برتر ادعا نشده است.
در artifacts/research/experiment_plan.json تعداد{len(plan)} آزمایش برنامه‌ریزی‌شده با وضعیت planned_not_trained وجود دارد.

معیارها
معیار اصلی: COCO bbox mAP50:95 با pycocotools. AP50/AP75، AP هر کلاس، recall، عملکرد نسبت به اندازه عیب، latency با warm-up، VRAM و اندازه مدل گزارش شوند. برای latency از همان دستگاه و نسخه و اندازه ورودی استفاده شود.
برای عدم قطعیت، سه بذر آموزش۱۷/۴۲/۱۰۱ و bootstrap در سطح گروه عکس/بلوک استفاده شود؛ bootstrap تصویرهای هم‌خانواده مستقل نیست. تعداد گروه آزمون هم گزارش شود؛ LoHi فقط سه بلوک آزمون دارد و فاصله اطمینان آن محدودیت جدی دارد.
کالیبراسیون و آستانه فقط روی اعتبارسنجی انتخاب شود. اختلاف AP نسبت به کنترل با بازنمونه‌گیری گروهی و پیش‌بینی واقعی سنجیده شود؛ نمودارها و امتیازها قبل از آموزش ساخته نمی‌شوند.

ارزش پژوهشی قابل دفاع
ارزش فعلی در provenance، اصلاح مستند برچسب، جلوگیری از نشت، واحد نمونه درست و بنچمارک تکرارپذیر است. برتری مدل و نوآوری معماری هنوز فرضیه‌اند. رتبه Q1 تضمین درستی تقسیم داده یا تعمیم مدل نیست؛ تناقض اعتبارسنجی۹۴٪ و آزمون۲۴٪ در P03 یکی از انگیزه‌های این پروتکل است.

پیش از کاربرد واقعی
داده فعلی برای ارزیابی false-alarm روی جوش سالم کافی نیست. باید تصاویر واقعاً سالم، سطح غیرجوش، عکس نامناسب و مواد/فرایندهای هدف با نظر بازرس اضافه شوند. تصاویر خالی‌برچسب نباید خودکار سالم اعلام شوند. برای کیفیت۰تا۱۰۰، rubric و برچسب بازرس و سنجش هندسی/آزمون مربوط لازم است.
برای هر نمونه جدید: شناسه قطعه، عکس اولیه و جلسه ثبت، فلز/گرید/تمپر، ضخامت، فرایند، WPS، نوع اتصال، وضعیت سطح و مقیاس، منشأ/مجوز و نظر بازرس ثبت شود. اندازه نمونه بر اساس عدم قطعیت و هزینه خطا تعیین شود؛ عدد بزرگ تصاویر augmented جای این طراحی را نمی‌گیرد.
"""
    (docs / "RESEARCH_PROTOCOL_FA.txt").write_text(protocol, encoding="utf-8")
    card = f"""DATA CARD | WeldLab {release} | 2026-12-06
Records: {metadata["inventory_images"]}; unique file hashes: {metadata["unique_hashes"]}.
Baseline originals: {metadata["baseline_images"]}; primary detection cohorts: SMAW(3 source classes) and LoHi(4 source classes).
SMAW:448 originals/71 reconstructed photo groups.265 train,91 val,92 test images;43/14/14 groups.
LoHi:2944 eligible originals.1746 train,574 val,624 test images;9/3/3 acquisition proxies.
All6207 eligible images including offline augmentation have zero known group/exact-hash split overlap. Baseline excludes offline augmentation everywhere; optional augmentation export adds training-group images only.
HWD:3510 inventory images/3490 distinct hashes/9831 archived boxes; coarse labels, per-image materials and frame/specimen provenance unresolved. Archive MD5, size and ZIP CRC verified. Source split exact-hash overlap groups: {len(hwd_leaks)}. Not an independent external test.
Auxiliary D03:288 prepared cross-sections, S355 MAG; source IDs and file labels preserved, reuse scope pending. D02:100 images/100 masks, unknown mask semantics and reuse rights; one exact duplicate pair.
Corrections: {repairs.get("clip_subpixel", 0)} subpixel clips;{repairs.get("quarantine", 0)} rejected boxes; all originals preserved. Empty target annotations and auxiliary samples remain in review_queue.csv, not erased.
Licences: source-specific. SMAW CC BY4.0; LoHi author README permission with citation; HWD Zenodo CC BY4.0 with upstream provenance audit pending. No licence is inferred from repository publicity or citation requests.
Unknown: verified physical specimen IDs, high/low camera pairing, universal metal/grade labels, calibrated depth, NDT/internal-integrity labels, a reviewed defect-free target cohort, and a validated quality percentage.
Do not: use class-view folder copies as independent examples; merge source vocabularies by spelling similarity; turn source Good/empty annotations into a universal health label; tune on test; use pixels from published paper figures as independent data; infer metal grade from colour.
Entry points: manifest.jsonl, images.csv, objects.csv, annotation_changes.jsonl, sources.json, release.json, review_queue.csv, near_duplicate_review.csv, weld_catalog.sqlite.
Paths are relative to project root. Exported images may be hardlinks; do not modify their bytes in place.
All image hashes were verified in image_integrity.json. Code and data lineage are recorded in FROZEN.json and requirements-lock.txt.
"""
    (docs / "DATA_CARD.txt").write_text(card, encoding="utf-8")
    (docs / "CODE_GUIDE_FA.txt").write_text(
        """راهنمای اجرای پروژه
همه مسیرها نسبت به C:\\0Me\\AliMK هستند. محیط آماده: .venv\\Scripts\\python.exe
ابتدا START_HERE.html و سپس notebooks/00_scope_and_literature.ipynb تا05 خوانده شوند.

نوت‌بوک‌ها توضیح، کد فراخوانی، جدول و خروجی واقعی دارند. منطق اصلی در src/weldlab است تا همان کد در نوت‌بوک، CLI و تست استفاده شود و نسخه‌های تکراری ناسازگار ساخته نشوند.
src/weldlab/annotations.py: سیاست اصلاح مرز و تبدیل YOLO.
grouping.py و splitting.py: گروه‌بندی منبع، اتصال hash aliases و تقسیم ثابت.
curation.py: manifest نسخه‌دار و صف بازبینی.
quality.py: سلامت/هش تصویر، آمار تصویری و کاندید شباهت؛ امتیاز کیفیت جوش نیست.
database.py: SQLite نرمال با کلید خارجی و اعتبارسنجی.
export.py: خروجی YOLO/COCO با کنترل هندسه، کلاس و split.
plots.py: نمودارهای داده واقعی و PR واقعی پس از پیش‌بینی.
evaluation.py: COCO metrics و group bootstrap.
experiments.py: اتصال هر۱۴منبع به تصمیم‌ها و تنظیم آزمایش‌ها.

بازسازی پایه از فایل‌های محلی موجود:
.\\.venv\\Scripts\\python.exe -m weldlab.cli all --root . --release v2
اجرای تست:
.\\.venv\\Scripts\\python.exe -m pytest tests -q
قالب و بررسی کد:
.\\.venv\\Scripts\\python.exe -m ruff check src scripts tests --select F
بازسازی و اجرای نوت‌بوک‌ها:
.\\.venv\\Scripts\\python.exe scripts/build_notebooks.py
ساخت گزارش فارسی پس از نوت‌بوک‌ها:
.\\.venv\\Scripts\\python.exe scripts/build_documentation.py

برای محیط جدید، Python3.12 و requirements-lock.txt استفاده شود؛ سپس pip install --no-deps -e . . این lock محیط داده/EDA/ارزیابی است، نه محیط GPU training. نوت‌بوک‌ها kernel پروژه را مشخص می‌کنند؛ در VSCode/Jupyter مفسر .venv انتخاب شود.
پارامترهای آموزش در configs/baseline_*.yaml و modern_*.yaml هستند. train_detector.py فریم‌ورک اختیاری آموزش می‌خواهد و صرف بازکردن نوت‌بوک یا اجرای pipeline داده، آموزش را شروع نمی‌کند. evaluate_detector.py فقط checkpoint واقعی را ارزیابی می‌کند.
اگر منبع/برچسب/تقسیم عوض شد، نسخه جدید با --release v3 بسازید؛ داده منبع و بنچمارک frozen موجود را بازنویسی نکنید.
اسکریپت‌های work/ مربوط به فاز گردآوری قبلی‌اند؛ مسیر جاری بازتولید، پکیج src/weldlab و scripts است.
""",
        encoding="utf-8",
    )
    (docs / "acquisition_template.csv").write_text(
        "image_id,physical_specimen_id,source_photo_id,capture_session_id,material_family,grade,temper,thickness_mm,welding_process,WPS_id,joint_type,weld_form,view_type,scale_mm_per_pixel,camera_id,lighting_id,source_url,license,inspector_id,second_reviewer_id,visible_defects_json,standard_and_level,acceptance_decision,internal_test_reference,notes\n",
        encoding="utf-8-sig",
    )
    dictionary = [
        ("id", "Stable inventory image identifier; not a physical specimen ID"),
        (
            "sha256",
            "Content identity; different bytes may still depict the same specimen",
        ),
        (
            "group_id",
            "Reconstructed source-photo group or conservative acquisition proxy",
        ),
        ("grouping_level", "Evidence level; physical specimen identity is unverified"),
        (
            "is_original_rendering",
            "SMAW content appears under an orig/Original alias; still a processed tile, not necessarily a raw photograph",
        ),
        (
            "eligible_for_detection",
            "Usable for the scoped internal benchmark under documented limitations, not certification for deployment",
        ),
        (
            "baseline_subset",
            "Original renderings only; excludes augmented copies and review/auxiliary samples",
        ),
        (
            "class_id",
            "Cohort-specific benchmark class ID; nullable for auxiliary vocabularies",
        ),
        ("source_xyxy", "Unchanged original box coordinates"),
        ("xyxy", "Derived clipped/validated coordinates in original cropped pixels"),
        (
            "split",
            "Frozen group allocation; excluded records are not training negatives",
        ),
        ("quality_percent", "Always null; no validated ground-truth target exists"),
    ]
    pd.DataFrame(dictionary, columns=["field", "meaning"]).to_csv(
        docs / "data_dictionary.csv", index=False
    )
    notebook_links = "".join(
        f'<li><a href="{html.escape(item["notebook"])}">{html.escape(Path(item["notebook"]).name)}</a> — executed={item["executed"]}, errors={item["error_outputs"]}</li>'
        for item in notebook_log
    )
    cards = "".join(
        f"<tr><td>{item['cohort']}</td><td>{item['images']:,}</td><td>{item['split_counts']['train']}</td><td>{item['split_counts']['val']}</td><td>{item['split_counts']['test']}</td></tr>"
        for item in exports
    )
    preview_names = [
        "01_inventory",
        "09_new_partitions",
        "10_leakage_audit",
        "12_effective_sample_units",
    ]
    previews = "".join(
        f'<a href="artifacts/figures/{release}/{name}.png"><img src="artifacts/figures/{release}/{name}.png" alt="{name}"></a>'
        for name in preview_names
    )
    page = f"""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>WeldLab — نسخه پژوهشی {release}</title>
<style>body{{margin:0;background:#f1f5f8;color:#183345;font:16px Tahoma,Arial,sans-serif;line-height:1.9}}main{{max-width:1120px;margin:auto;padding:36px}}h1{{line-height:1.4}}section{{background:white;border:1px solid #dce5eb;border-radius:16px;padding:24px;margin:22px 0}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.stat{{background:#0b6575;color:white;padding:18px;border-radius:12px}}.stat b{{font-size:30px;display:block}}a{{color:#006e88}}.note{{border-right:4px solid #e6a544;padding:12px;background:#fff7e6}}table{{border-collapse:collapse;width:100%;direction:ltr}}td,th{{border-bottom:1px solid #dce5eb;padding:10px;text-align:left}}code,pre{{direction:ltr;unicode-bidi:embed}}pre{{background:#eef3f6;padding:14px;overflow:auto;text-align:left}}.previews{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}img{{width:100%;height:auto}}li{{margin:8px 0}}@media(max-width:700px){{.stats,.previews{{grid-template-columns:1fr 1fr}}main{{padding:14px}}}}</style>
<main><p>پروژه AliMK · داده و کد قابل بازتولید · 2026-12-06</p><h1>پایه پژوهشی تشخیص تصویری عیوب جوش</h1><p>نسخه {release}: تصاویر منبع، تغییرات برچسب، گروه‌بندی و آزمایش‌ها قابل ردیابی‌اند. این خروجی شامل نتیجه آموزش مدل نیست.</p>
<div class="stats"><div class="stat"><b>{metadata["inventory_images"]:,}</b>رکورد تصویر</div><div class="stat"><b>{metadata["unique_hashes"]:,}</b>هش متفاوت</div><div class="stat"><b>{metadata["baseline_images"]:,}</b>تصویر بنچمارک پایه</div><div class="stat"><b>{len(figures)}</b>نمودار واقعی، سه قالب</div></div>
<section><h2>از اینجا شروع کنید</h2><ul><li><a href="docs/RESEARCH_PROTOCOL_FA.txt">پروتکل پژوهش و پیشنهاد آزمایش‌ها</a></li><li><a href="docs/CODE_GUIDE_FA.txt">راهنمای کد و بازسازی</a></li><li><a href="docs/DATA_CARD.txt">Data card و محدودیت داده</a></li><li><a href="artifacts/figures/{release}/gallery.html">گالری همه نمودارها با PNG / PDF / SVG</a></li><li><a href="data/curated/{release}/weld_catalog.sqlite">دیتابیس SQLite جاری</a> · <a href="data/curated/{release}/release.json">شناسنامه نسخه</a></li></ul></section>
<section><h2>دفترچه‌های اجراشده</h2><p>کد قابل استفاده مجدد در <code>src/weldlab</code> است؛ نوت‌بوک‌ها اجرای مرحله‌به‌مرحله، جدول‌ها و نمودارها را نشان می‌دهند.</p><ol>{notebook_links}</ol></section>
<section><h2>بنچمارکِ مشخص، نه ادعای پوشش همه جوش‌ها</h2><table><tr><th>Cohort</th><th>Originals</th><th>Train</th><th>Validation</th><th>Test</th></tr>{cards}</table><p>SMAW بر اساس ۷۱ عکس اولیه بازسازی‌شده و LoHi بر اساس بلوک ثبت تصویر تقسیم شده‌اند. اشتراک گروه و هش در تقسیم جدید صفر است. هویت مستقل همه قطعات فیزیکی تأیید نشده و مجموعه آزمون خارجی هنوز نداریم.</p><p class="note">تصاویر سالمِ تأییدشده برای سنجش نرخ هشدار کاذب، جنس/گرید تک‌عکس‌های HWD و بخشی از مجوزها/معنای ماسک هنوز نیاز به تکمیل دارند. پوشه خالی یا تصویر augmented معادل پوشش واقعی نیست.</p></section>
<section><h2>کنترل‌های انجام‌شده</h2><ul><li>{len(integrity["failures"])} خطای سلامت تصویر در ممیزی {integrity["checked"]:,} رکورد؛ همه هش‌های منبع کنترل شدند.</li><li>{repairs.get("clip_subpixel", 0)} clip زیرنیم‌پیکسلی و {repairs.get("quarantine", 0)} annotation نامعتبر با تاریخچه قبل/بعد.</li><li>آرشیو HWD با اندازه، MD5 منبع و CRC کنترل شد؛ اختلاف ۹۸۳۱ کادر در آرشیو و ۷۵۶۰ کادر در مقاله ثبت شد.</li><li>یک ناهمخوانی فاصله در نام تصویر/برچسب HWD به‌صورت یکتای قابل ردیابی وصل شد؛ فایل خام تغییر نکرد.</li><li>یک زوج کاندید شباهت به‌طور تصویری مرور شد؛ pending={similarity["pending_reviews"]}، بدون ادغام خودکار قطعات.</li><li>ساختار SQLite و کلیدهای خارجی و صادرات YOLO/COCO کنترل شدند.</li></ul></section>
<section><h2>هر ۱۴ مقاله کجا استفاده شده است؟</h2><p><a href="artifacts/research/literature_to_design.csv">ماتریس منبع به تصمیم</a> مطالعه متن کامل را از اتکا به چکیده تفکیک می‌کند. برای همه منابع یادداشت کوتاه در <code>book</code> وجود دارد. <a href="artifacts/research/experiment_plan.csv">{len(plan)} آزمایش برنامه‌ریزی‌شده</a> از baseline تا بررسی مقیاس عیب و robustness را پوشش می‌دهد.</p><p>برای مقایسه فعلی، YOLO11n/s، YOLO26n/s و RT-DETR مطرح‌اند؛ برتری هیچ‌کدام روی این داده هنوز اندازه‌گیری نشده است.</p></section>
<section><h2>چند نمودار کلیدی</h2><div class="previews">{previews}</div></section>
<section><h2>بازسازی</h2><pre>.\\.venv\\Scripts\\python.exe -m weldlab.cli all --root . --release {release}\n.\\.venv\\Scripts\\python.exe -m pytest tests -q\n.\\.venv\\Scripts\\python.exe scripts/build_notebooks.py</pre><p>نسخه‌های داده و lock وابستگی‌ها حفظ شده‌اند. تغییر داده یا تقسیم، شماره نسخه جدید می‌خواهد. آموزش سنگین با این دستورها شروع نمی‌شود.</p></section>
</main></html>"""
    (root / "START_HERE.html").write_text(page, encoding="utf-8")
    (root / "README.rst").write_text(
        f"""WeldLab: provenance-aware weld-image research
===========================================

Open START_HERE.html for the Persian project guide. Current curated release: {release}.

Measured inventory: {metadata["inventory_images"]} records / {metadata["unique_hashes"]} unique byte hashes.
Primary positive-only baseline: {metadata["baseline_images"]} originals, with source-group-disjoint splits.
No detector trained. No physical-integrity or quality-percent ground truth is asserted.

Layout
------
* src/weldlab: reusable curation, grouping, diagnostics, SQL, exports, plots and evaluation.
* notebooks: six executed notebooks with real tables/figures.
* configs: seed-controlled baseline and current-model configurations.
* scripts: ingestion, notebook/report generation and future train/evaluation entry points.
* tests: geometry, alias grouping, partition leakage and official COCO evaluation checks.
* data/raw: unchanged sources; data/curated/{release}: traceable derived release.
* data/exports/{release}: YOLO/COCO exports; artifacts/figures/{release}: PNG/PDF/SVG gallery.
* book:14 literature records,9 complete PDFs and scope-qualified memory notes.
* docs: research protocol, data card, code guide, schema dictionary and acquisition template.

Reproduce
---------
Use the provided .venv Python or create Python3.12 environment from requirements-lock.txt,
then install this package with pip install --no-deps -e . .
Run python -m weldlab.cli all --root . --release {release} .
Run python -m pytest tests -q .
Run python scripts/build_notebooks.py and python scripts/build_documentation.py .
GPU training dependencies are optional and have not been installed or benchmarked.

Important limits
----------------
SMAW source-photo groups are not certified physical weld identities. LoHi uses acquisition
block proxies; camera pairing is unknown. HWD is supplemental with coarse labels and
unresolved upstream/sample metadata. Empty annotations are not certified good welds.
Dataset licences and paper access status are explicit. No industrial deployment claim is made.
""",
        encoding="utf-8",
    )
    (root / "RESUME_AI.txt").write_text(
        f"""Current project root C:\\0Me\\AliMK. Current package weldlab0.2.0; curated release {release}.
Start with START_HERE.html, docs/RESEARCH_PROTOCOL_FA.txt and data/curated/{release}/release.json.
Legacy work/ collection scripts are archived helpers, not the current pipeline.
Current code src/weldlab + scripts; six notebooks executed via scripts/build_notebooks.py.
No ML detector trained yet. Evaluation utilities verified using unit-test fixtures only.
HWD now fully downloaded and verified:3510 images,3490 hashes,9831 boxes; paper reports7560. Keep auxiliary/coarse.
Baseline3392 originals:2944 LoHi +448 SMAW;71 SMAW source-photo groups; only block proxies for LoHi.
All source-group/hash overlaps in new primary split zero. Perceptual pair visually reviewed; physical part IDs still unknown.
All14 papers mapped in artifacts/research/literature_to_design.csv; five full papers still unavailable, do not claim full reading.
Use .venv/Scripts/python.exe. requirements-lock.txt describes data/EDA/evaluation environment, not CUDA training.
Before new data/label/split changes choose a new release. Preserve raw files and frozen manifests. Never claim confidence==quality percentage.
""",
        encoding="utf-8",
    )
    old = root / "README_FA.txt"
    old_text = old.read_text(encoding="utf-8")
    marker = "نسخه جاری پروژه: START_HERE.html و data/curated/v2. متن زیر گزارش آرشیوی فاز اول است و آمار جاری را نشان نمی‌دهد.\n\n"
    if not old_text.startswith("نسخه جاری پروژه:"):
        old.write_text(marker + old_text, encoding="utf-8")
    # Update source-access memory without pretending the journal paper itself became available.
    p10 = next((root / "book").glob("P10*/summary_memory.txt"))
    note = "\nUPDATE2026-12-06 phase2: HWD archive retrieved with standard Python HTTP client; published MD5 and ZIP CRC verified.3510 records,3490 hashes,9831 raw boxes; P10 reports7560. Keep coarse labels/unknown per-image material and upstream overlap concerns. See data/manifests/hwd_import_report.json.\n"
    if "UPDATE2026-12-06 phase2" not in p10.read_text(encoding="utf-8"):
        p10.write_text(p10.read_text(encoding="utf-8") + note, encoding="utf-8")
    write_json(
        root / "artifacts/logs/documentation.json",
        {
            "release": release,
            "figures": len(figures),
            "notebooks": len(notebook_log),
            "experiments": len(plan),
            "hwd_hash_leakage_groups": len(hwd_leaks),
            "model_training_executed": False,
        },
    )
    print(
        "Offline entry point, data card, protocol, environment lock and code guide generated.",
        flush=True,
    )


if __name__ == "__main__":
    build_documentation(project_root())
