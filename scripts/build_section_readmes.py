"""Generate section documentation from real inventory and measured scores."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write(folder, title, body):
    path = ROOT / folder / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def main():
    scores = pd.read_csv(
        ROOT / "artifacts/evaluation/baseline_20261206/percentage_scores.csv"
    )
    test = scores[scores.split == "test"]
    rows = "\n".join(
        f"| {r.cohort} | {r.precision_percent:.2f}% | {r.recall_percent:.2f}% | {r.F1_percent:.2f}% | {r.AP50_95_percent:.2f}% |"
        for r in test.itertuples()
    )
    write(
        "",
        "MK-CS — Weld surface defect research",
        f"""
پروژهٔ پژوهشی تشخیص عیب سطحی جوش، با دادهٔ قابل ردیابی، تقسیم گروهی، آموزش واقعی GPU و نوت‌بوک‌های اجراشده.

## نتیجهٔ واقعی روی test

| دامنه | Precision | Recall | micro F1 | COCO AP50:95 |
|---|---:|---:|---:|---:|
{rows}

![Precision Recall F1](artifacts/evaluation/baseline_20261206/percentage_scores.png)

![Per-class F1](artifacts/evaluation/baseline_20261206/per_class_F1.png)

F1 با تطبیق تشخیصی greedy و IoU=0.50 محاسبه شده است. آستانه‌های confidence فقط از validation قبلی انتخاب شده‌اند: SMAW=0.45 و LoHi=0.25. AP با `pycocotools` رسمی است؛ این دو تعریف متفاوت‌اند. Accuracy کلاسه‌بندی برای فضای کادرهای true-negative تعریف مشخصی ندارد. این درصدها **درصد کیفیت جوش نیستند**.

## شروع سریع

1. [راهنمای نوت‌بوک‌ها](notebooks/README.md) و [اجرای محلی](docs/RUN_NOTEBOOKS_FA.txt) را بخوانید.
2. برای استفاده، [نوت‌بوک 07](notebooks/07_evaluation_and_inference.ipynb)؛ برای درصدها و نمودارها، [نوت‌بوک 08](notebooks/08_percentage_detection_scores.ipynb).
3. وزن‌ها در [models/trained](models/trained/README.md) و جزئیات نتایج در [گزارش فارسی](docs/TRAINING_RESULTS_FA.txt) هستند.

```powershell
cd C:\\0Me\\MK-CS
.\\.venv-train\\Scripts\\python.exe scripts/run_training_notebooks.py --evaluation-only
.\\.venv-train\\Scripts\\python.exe scripts/run_training_notebooks.py --scores-only
```

در clone تازه، محیط‌های `.venv` منتشر نشده‌اند. Python3.12 و محیط دلخواه بسازید؛ `pip install -e ".[dev,evaluation,notebooks]"` وابستگی‌های CPU را نصب می‌کند. برای مدل، PyTorch مناسب سخت‌افزار و `ultralytics==8.4.228` لازم است. محیط آزمایش‌شده Windows/PyTorch2.5.1+cu121/torchvision0.20.1+cu121/RTX4070 Laptop است؛ قفل نسخه‌ها در ریشه موجود است. `requirements-lock.txt` سند تاریخیِ محیط Windows است؛ مسیر editable قدیمی آن را به‌عنوان مسیر نصب جدید استفاده نکنید. `requirements.txt` و `requirements-training.txt` بدون آن مسیر تولید شده‌اند؛ نصب CUDA باید با مخزن مناسب PyTorch انجام شود.

```python
from pathlib import Path
from weldlab.inference import predict_weld
result = predict_weld(Path.cwd(), "my_weld.jpg", cohort="smaw")
result.save(filename="prediction.jpg")
```

## بخش‌ها

| پوشه | کاربرد |
|---|---|
| [src](src/README.md) | کد قابل استفادهٔ مجدد |
| [scripts](scripts/README.md) | اجرای مراحل، بررسی و ساخت خروجی |
| [notebooks](notebooks/README.md) | اجرای واقعی و خروجی‌های تصویری |
| [data](data/README.md) | شناسنامه، طبقه‌بندی، داده و نسخهٔ قفل‌شده |
| [models](models/README.md) | وزن‌ها و کارت مدل |
| [artifacts](artifacts/README.md) | نمودار، پیش‌بینی، نتایج، لاگ و شواهد |
| [book](book/README.md) | 14 منبع و خلاصه‌های دارای دامنهٔ شواهد |
| [configs](configs/README.md) | تنظیمات و تصمیم‌های ثبت‌شده |
| [tests](tests/README.md) | آزمون‌های هندسه، نشت، ارزیابی و درصدها |
| [docs](docs/README.md) | راهنماها و محدودیت‌ها |

## دامنه و اعتبار

داده v2 شامل10,183 رکورد/10,162 هش متفاوت است. baseline شامل3,392 تصویر اصلی است؛ 448 SMAW از71 عکس مبدأ و2,944 LoHi با گروه‌های بلوک ثبت. متادیتای فعلی همهٔ فلزها و قطعات را پوشش نمی‌دهد. نوع فلز/فرایند از عکس پیش‌بینی نمی‌شود؛ دامنهٔ مدل باید مشخص باشد.

SMAW در epoch79 و LoHi در epoch70 با توقف زودهنگام تمام شدند؛ بهترین validation به‌ترتیب epoch59/50 است. ذخیره و بازیابی optimizer/epoch با توقف عمدی آزمایش شده است. مدل هنوز فاصلهٔ train و validation دارد؛ رفع کامل بیش‌برازش ادعا نمی‌شود. دادهٔ سالم تأییدشده و شناسهٔ قطعهٔ کامل برای ارزیابی صنعتی لازم‌اند.

## داده‌ها و فایل‌های حجیم در GitHub

نسخهٔ محلی حدود9.4GB داده و آرشیو دارد. محیط‌های نصب‌شده، cache، optimizerهای بازیابی، دادهٔ خام و PDFهای دارای وضعیت بازنشر نامشخص داخل Git معمولی قرار نمی‌گیرند؛ حذف نشده‌اند و محلی حفظ شده‌اند. [راهنمای داده](data/README.md)، لینک منابع و بسته‌های فشردهٔ فراداده مسیر بازسازی را توضیح می‌دهند. مدل نهایی، کد، نوت‌بوک، نمودارها، جدول‌ها و شواهد قابل انتشار داخل مخزن هستند. ادعای وجود عکس‌های خام در clone نداریم.

## بازتولید و بررسی

```powershell
python scripts/restore_metadata.py
python -m pytest -m "not integration" -q
python -m ruff check src scripts tests --select F
```

پس از بازگرداندن داده‌های خام مطابق مسیر و هش manifest، می‌توان integration checks و `scripts/validate_training_run.py` را اجرا کرد. Jupyter به TCP محلی127.0.0.1 نیاز دارد؛ راه‌انداز timeout روشن دارد. نتیجهٔ test برای تنظیم مجدد مدل استفاده نشود. [اولویت آزمایش‌های بعدی](docs/NEXT_EXPERIMENTS_FA.txt) بر شواهد validation متکی است.

## منابع و حقوق

مجوز داده‌ها منبع‌به‌منبع متفاوت است؛ [شناسنامهٔ داده](docs/DATA_CARD.txt)، [ثبت منابع](data/manifests/dataset_registry.json) و [یادداشت حقوق منابع](THIRD_PARTY_NOTICES.md) را ببینید. عمومی‌بودن مخزن، مجوزی برای همهٔ داده‌ها و PDFهای ثالث ایجاد نمی‌کند. هنوز مجوز سراسری برای کد تألیفی پروژه انتخاب نشده است.
""",
    )
    sections = {
        "src": (
            "کد پروژه",
            "بستهٔ اصلی [weldlab](weldlab/README.md) است. کد پژوهشی در ماژول‌ها نگهداری و از داخل ipynb اجرا می‌شود. نصب editable از ریشه: `python -m pip install -e .`. کد قدیمیِ ثبت‌شده در FROZEN برای حفظ شواهد دست‌نخورده نگه داشته شده است؛ تغییر داده/تقسیم، release جدید می‌خواهد.",
        ),
        "src/weldlab": (
            "weldlab API",
            "ماژول‌های `curation/grouping/splitting/annotations` برای داده، `database/export/quality` برای تولید و بررسی، `training` برای GPU و بازیابی، `evaluation` برای COCO و تطبیق تشخیصی، `inference` برای بارگذاری/پیش‌بینی، `scores` برای درصدها و `training_report/plots` برای گزارش هستند.\n\nورودی: root پروژه و metadata نسخه‌دار؛ خروجی‌ها زیر artifacts/data/models. `predict_weld(root,path,cohort)` یک Ultralytics Results می‌دهد. `scores_from_confusion` از شمارش کادرها محاسبه می‌کند و Accuracy را None می‌گذارد. Import به‌تنهایی نباید آموزش را شروع کند.",
        ),
        "scripts": (
            "اجرای مراحل",
            """همهٔ دستورها از ریشهٔ مخزن اجرا شوند.\n\n| اسکریپت | نقش |\n|---|---|\n| run_training_notebooks.py | اجرای06/07؛ --evaluation-only برای07؛ --scores-only برای08؛ resume/cache فعال |\n| build_scores_notebook.py | ساخت اولیهٔ08؛ نوت‌بوک موجود بازنویسی نمی‌شود |\n| validate_training_run.py | هش، کادر، جداسازی، checkpoint و اجرای همهٔ نوت‌بوک‌ها |\n| restore_metadata.py | بازگرداندن فرادادهٔ فشرده با SHA256؛ بدون دانلود عکس |\n| download_hwd.py/import_hwd.py | دریافت/ورود HWD با بررسی آرشیو |\n| train_detector.py/evaluate_detector.py/benchmark_checkpoint.py | رابط‌های خط فرمان آزمایش‌ها؛ baseline ایمن از runner اجرا شده است |\n| build_notebooks.py | دفترچه‌های تاریخی00–05 |\n| build_documentation.py | گزارش تاریخیِ مرحلهٔ داده؛ متنِ بدون مدل را روی راهنمای جاری ننویسید |\n| freeze_release.py | ثبت نسخهٔ داده؛ نسخهٔ جاری را بازتعریف نکنید |\n| build_section_readmes.py | تولید READMEهای هر بخش از اطلاعات واقعی |\n\nنوت‌بوک اجراشده را برای پاک‌کردن خروجی بازسازی نکنید. وابستگی CUDA باید جدا نصب شود؛ انتخاب دستگاه/حافظه در configs ثبت است.""",
        ),
        "configs": (
            "تنظیمات آزمایش",
            "`training_session.yaml` تنظیمات اجرای واقعی seed42 است؛ batch4، imgsz640، AMP، workers0، AdamW، patience20 و سقف allocator نصف VRAM. سایر تنظیمات/طرح‌ها الزاماً اجرا نشده‌اند. `similarity_decisions.csv` تصمیم بازبینی شباهت است. برای تغییر مدل/seed/hyperparameter یک session تازه بسازید و test را برای انتخاب تنظیمات استفاده نکنید.",
        ),
        "tests": (
            "آزمون‌ها",
            '`python -m pytest -q` روی نسخهٔ محلی کامل؛ `python -m pytest -m "not integration" -q` برای clone بدون دادهٔ خام.\n\nآزمون‌ها هندسهٔ کادر، گروه/alias، جداسازی، COCO، confusion، bootstrap، ممنوعیت مسیر test در trainer، ذخیرهٔ اتمی و Precision/Recall/F1 را پوشش می‌دهند. تستِ بازیابی واقعی GPU در notebook06 و receipt مربوط ثبت شده است. اجرای تست‌ها مدل را دوباره آموزش نمی‌دهد.',
        ),
        "docs": (
            "راهنماها",
            "\n".join(
                f"- [{p.name}]({p.name})" for p in sorted((ROOT / "docs").glob("*.txt"))
            )
            + "\n\nDATA_CARD دامنهٔ داده، TRAINING_RESULTS نتیجهٔ مدل، PERCENTAGE_METRICS تعریف درصدها، RUN_NOTEBOOKS روش اجرا و NEXT_EXPERIMENTS اولویت توسعه را توضیح می‌دهند. متون قدیمیِ مرحلهٔ داده، سابقهٔ پروژه‌اند؛ راهنمای جاری ریشه و دفترچه‌های06–08 ملاک نتایج مدل هستند.",
        ),
        "models": (
            "مدل‌ها",
            "وزن منتخب هر دامنه در [trained](trained/README.md) است. `pretrained` وزن اولیهٔ منبع است و مدل اختصاصی پروژه محسوب نمی‌شود. وزن‌ها به نسخهٔ Ultralytics/PyTorch وابسته‌اند. کلاس‌ها، آستانه و محدودیت‌ها را از کارت مدل بخوانید؛ confidence کالیبره‌شده یا درصد کیفیت نیست.",
        ),
        "models/trained": (
            "وزن‌های قابل استفاده",
            "دو پوشهٔ `baseline_20261206_smaw` و `baseline_20261206_lohi` شامل best.pt و model_card.json هستند. SHA256 در کارت مدل با فایل ارزیابی یکسان است. بهترین مدل از validation انتخاب شده است؛ checkpointهای optimizer در artifacts/training و فقط محلی‌اند. برای استفاده، notebook07 یا `weldlab.inference.predict_weld` را ببینید.",
        ),
        "data": (
            "داده و پایگاه داده",
            "دادهٔ محلی کامل‌تر از clone GitHub است. [raw](raw/README.md) منابع بدون تغییر، [manifests](manifests/README.md) ورودی ردیابی، [curated/v2](curated/v2/README.md) نسخهٔ قفل‌شده و [exports](exports/README.md) ورودی YOLO/COCO است.\n\nفایل‌های فرادادهٔ بزرگ بدون تغییر بایت‌های اصلی به `published_metadata` فشرده می‌شوند. `python scripts/restore_metadata.py` آن‌ها را با SHA256 بازمی‌گرداند. این کار عکس‌های خام را دانلود نمی‌کند. مسیر و هش هر عکس در manifest است؛ منابع از dataset_registry قابل دسترسی‌اند. SQLite بعد از restore قابل استفاده است. داده‌های D02/D03 برای baseline سطحی استفاده نشده‌اند؛ محدودهٔ مجوز و معنا هنوز نیازمند بررسی است.",
        ),
        "data/manifests": (
            "ورودی‌های قابل ردیابی",
            "registry منبع، نشانی، مجوز و وضعیت دریافت را ثبت می‌کند. unified_manifest.jsonl و hwd_inventory.jsonl ورودی‌های نسخهٔ v2 هستند؛ فایل‌های بزرگ در بستهٔ published_metadata نیز نگهداری می‌شوند. مسیرها نسبت به ریشه‌اند. این‌ها به‌تنهایی به معنای وجود عکس‌ها در clone نیستند.",
        ),
        "data/raw": (
            "منابع خام — نگهداری محلی",
            "بایت‌های منبع تغییر نمی‌کنند. عکس‌ها و آرشیوهای حجیم در مخزن Git معمولی قرار نمی‌گیرند. از نشانی‌های dataset_registry و README هر منبع استفاده کنید و پس از دریافت، هش manifest را تطبیق دهید. اسکریپت download_hwd.py برای HWD آماده است؛ برای منابع دیگر دریافت از مالک منبع و ساختار مسیر ثبت‌شده لازم است. عمومی‌بودن یک صفحه مجوز بازنشر داده نیست.",
        ),
        "data/curated": (
            "نسخه‌های داده",
            "نسخهٔ جاری [v2](v2/README.md) است. تغییر کلاس، برچسب، گروه یا تقسیم باید نسخهٔ جدید بگیرد. فایل‌های مشتق‌شده قابل بازسازی‌اند و raw نباید بازنویسی شود.",
        ),
        "data/curated/v2": (
            "دادهٔ قفل‌شده v2",
            "10,183 رکورد،10,162 هش متفاوت و38,927 کادر نگهداری‌شده. 728 اصلاح مرزی زیرپیکسلی ثبت و11 کادر نامعتبر کنار گذاشته شده است؛ raw حفظ شده است.\n\nFROZEN.json هش manifest و کد تاریخی را ثبت می‌کند؛ با جابه‌جایی پروژه تغییر نکرده است. images/objects/manifest/SQLite دادهٔ قابل جست‌وجو، review_queue موارد حل‌نشده و annotation_changes سابقهٔ اصلاح‌اند. فایل‌های بزرگ از published_metadata قابل restore هستند. اجرای SQL و EDA روی فراداده ممکن است؛ نمایش عکس و integration audit به raw محلی نیاز دارد.",
        ),
        "data/exports": (
            "ورودی آموزش",
            "v2/smaw_originals و v2/lohi_originals دو دامنهٔ مستقل‌اند. COCO JSON، dataset.yaml و export.json معنا و تقسیم را ثبت می‌کنند؛ images و labels مشتق از نسخهٔ ثابت‌اند. پیکسل‌های export ممکن است hardlink باشند و نباید ویرایش شوند. عکس‌های export در Git تکرار نمی‌شوند؛ metadata و دستور بازسازی نگهداری می‌شود.",
        ),
        "data/by_material": (
            "نمای طبقه‌بندی فلز",
            "این پوشه نمای سازمان‌دهی است، نه مجموعهٔ مستقل آموزش. کپی/پیوند یک عکس در چند شاخه نمونهٔ جدید نیست. مقدار unknown را حفظ کنید؛ گرید فلز از رنگ تصویر استنباط نشده است. پوشهٔ خالی یعنی نیاز گردآوری، نه پوشش کامل آن فلز.",
        ),
        "data/by_defect": (
            "نمای طبقه‌بندی عیب",
            "نام عیب، فرایند جوش، اتصال، الگوی حرکت و کیفیت مفاهیم جدا هستند. واژگان منبع SMAW و LoHi بدون تأیید متخصص یکی نشده‌اند. این نما برای مرور است؛ آموزش باید از split/group_id نسخهٔ curated انجام شود.",
        ),
        "data/published_metadata": (
            "فرادادهٔ فشرده برای انتشار",
            "index.json برای هر بسته مسیر مقصد، اندازه، SHA256 بایت اصلی و بسته را ثبت می‌کند. فایل‌ها gzip هستند؛ با `python scripts/restore_metadata.py` فقط درون ریشهٔ مخزن بازگردانی می‌شوند. فایل موجود با محتوای متفاوت بازنویسی نمی‌شود. این بسته شامل عکس خام یا حق بازنشر PDF نیست.",
        ),
        "artifacts": (
            "خروجی‌های واقعی",
            "زیرپوشه‌ها: figures برای EDA، research برای طرح/منابع، training برای آموزش، evaluation برای پیش‌بینی/معیار، logs برای بررسی و reproducibility برای شناسنامهٔ کد. خروجی عددی ساختگی تولید نشده است. checkpointهای optimizer، cache و لاگ موقتِ نصب در Git منتشر نمی‌شوند؛ مدل نهایی در models/trained است.",
        ),
        "artifacts/evaluation": (
            "ارزیابی و نمودارها",
            "baseline_20261206_smaw/lohi: پیش‌بینی COCO، AP، ماتریس تشخیصی، threshold انتخاب‌شده از validation، receipt test و latency. پوشهٔ baseline_20261206: جدول تجمیع، نمودار تعمیم، منابع، AP هر کلاس، درصدهای F1/Precision/Recall و تفکیک وضوح. فایل metrics.json دارای دادهٔ کامل PR است. test موجود برای تنظیم مجدد استفاده نشود؛ clone می‌تواند از پیش‌بینی/ماتریس ذخیره‌شده درصدها را بدون raw محاسبه کند.",
        ),
        "artifacts/training": (
            "آموزش و بازیابی",
            "هر دامنه مستقل، YOLO11n/seed42/batch4. نتایج CSV، منحنی‌ها، args/provenance و منابع ثبت شده‌اند. SMAW79/LoHi70 epoch اجرا شده‌اند. best/last نهایی ممکن است optimizer نداشته باشند؛ recovery/resumable_last.pt برای ادامه است و محلی نگهداری می‌شود. root جابه‌جا شده، ولی وزن‌ها و شواهد تاریخی تغییر نکرده‌اند؛ relocation.json را ببینید.",
        ),
        "artifacts/figures": (
            "نمودارهای داده",
            "گالری نسخهٔ v2 در v2/gallery.html؛ نسخه‌های PNG/PDF/SVG با دادهٔ واقعی. نمودارهای فراوانی، کلاس، اندازه، روشنایی، فوکوس، جداسازی، تعمیر برچسب، پوشش metadata و نمونه‌ها وجود دارند. این‌ها نمودار عملکرد آموزش نیستند؛ نمودار مدل زیر evaluation است.",
        ),
        "artifacts/research": (
            "طرح پژوهش",
            "literature_to_design.csv دامنهٔ شواهد و نقش هر14 منبع را ثبت می‌کند. experiment_plan.csv نه آزمایش برنامه‌ریزی‌شده است؛ برنامه به معنی اجرای همهٔ معماری‌ها نیست. baseline فعلی فقط YOLO11n/seed42 است. NEXT_EXPERIMENTS بر validation متکی است.",
        ),
        "artifacts/logs": (
            "شواهد بررسی",
            "training_final_validation.json نتیجهٔ بررسی هش عکس/برچسب/مدل و اجرای نوت‌بوک‌هاست. tests.xml/training_guards_tests.xml آزمون‌ها، notebook_native_exit.json کد خروج و فایل‌های notebook.json تعداد خطاهای سلولی را ثبت می‌کنند. نبود raw در clone به معنی امکان اجرای audit کامل نیست؛ unit tests جدا هستند.",
        ),
        "artifacts/reproducibility": (
            "شناسنامهٔ بازتولید",
            "snapshot baseline_20261206 تاریخچهٔ کد و دفترچه‌هاست؛ برخی نسخه‌های تاریخی مسیر AliMK دارند. مسیر فعال MK-CS است. SHA256.json برای تطبیق محتوای snapshot است، نه مجوز تغییر شواهد قبلی. snapshot جدیدِ شاخص‌ها و جابه‌جایی جدا ثبت می‌شود.",
        ),
        "artifacts/migration": (
            "تغییر نام پروژه",
            "alimk_to_mkcs نسخهٔ قبلیِ اشاره‌گرهای فعال و relocation.json را نگه می‌دارد. نام جدید MK-CS است. manifestهای قفل‌شده، پیکسل‌ها و بایت checkpoint تغییر نکرده‌اند؛ اشاره‌گرهای completed/model_card/test_receipt و YAMLهای فعال به مسیر جدید منتقل شده‌اند.",
        ),
        "work": (
            "کار موقت — محلی",
            "دانلودهای موقت، cache، محیط Jupyter، اسکریپت‌های اکتشافی قدیمی و نسخه‌های قبل از اصلاح نمایش در این پوشه‌اند. جز README در Git نگهداری نمی‌شود. این پوشه رابط عمومی اجرای پروژه نیست؛ از scripts و notebooks استفاده کنید.",
        ),
    }
    for folder, (title, body) in sections.items():
        write(folder, title, body)
    catalog = json.loads((ROOT / "book/catalog.json").read_text(encoding="utf-8"))
    write(
        "book",
        "کتابخانهٔ پژوهش",
        "14 منبع با شناسه P01–P14؛9 PDF کامل در نسخهٔ محلی و5 منبع با دسترسی محدود. خلاصهٔ summary_memory.txt جایگزین ادعای مطالعهٔ متن کاملِ unavailable نیست. PDF و متن استخراجی کامل در Git بازنشر نمی‌شوند. catalog.json/csv نشانی و وضعیت دریافت و MASTER_MEMORY خلاصهٔ کلی است.\n\n"
        + "\n".join(
            f"- [{p['id']}: {p['title']}]({p['folder'].replace(chr(92), '/').split('/', 1)[-1]}/README.md)"
            for p in catalog
        ),
    )
    for paper in catalog:
        folder = paper["folder"].replace("\\", "/")
        write(
            folder,
            paper["id"] + " — " + paper["title"],
            f"سال: {paper.get('year', 'unknown')}؛ نشریه: {paper.get('journal', 'unknown')}.\n\nDOI: https://doi.org/{paper.get('doi', '')}\n\nمنبع: {paper.get('url', '')}\n\n[خلاصهٔ حافظه](summary_memory.txt) و [metadata](metadata.json) را با دامنهٔ دسترسی بخوانید. وجود پوشه به معنی دسترسی به متن کامل نیست؛ وضعیت PDF/page در metadata ثبت است. PDF محلی، اگر موجود باشد، بدون تأیید مجوز بازنشر در مخزن عمومی تکرار نمی‌شود.",
        )
    registry = json.loads((ROOT / "data/manifests/dataset_registry.json").read_text())
    for source in registry:
        folder = ROOT / "data/raw" / source["id"]
        target = (
            folder / "PROJECT_README.md"
            if (folder / "README.md").exists()
            else folder / "README.md"
        )
        target.write_text(
            f"# {source['id']}\n\nمنبع: {source['url']}\n\nمجوز ثبت‌شده: {source['license']}\n\nدامنه: {source['scope']}\n\nتعداد تصاویر واردشده: {source['imported_images']}. دادهٔ خام محلی حفظ شده است؛ این پوشه در Git فقط راهنما دارد. بازنشر/استفاده مطابق شرایط منبع است.\n",
            encoding="utf-8",
        )
    nb_rows = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
        errors = sum(
            o.output_type == "error" for c in cells for o in c.get("outputs", [])
        )
        nb_rows.append(f"| [{path.name}]({path.name}) | {len(cells)} | {errors} |")
    write(
        "notebooks",
        "دفترچه‌های پژوهش",
        "00–05 آماده‌سازی/EDA/طراحی؛06 آموزش واقعی و بازیابی؛07 ارزیابی/عکس جدید؛08 درصدهای Precision/Recall/F1.\n\n| دفترچه | سلول کد | خطای سلولی |\n|---|---:|---:|\n"
        + "\n".join(nb_rows)
        + "\n\nKernel06–08 از .venv-train است. نمونه‌های مرجع/پیش‌بینی از گروه‌های ثابت انتخاب شده‌اند، نه از بهترین خروجی‌ها. root فعال از محل پروژه پیدا می‌شود. خروجی‌های قدیمی ممکن است مسیر تاریخی AliMK را نشان دهند. 08 فقط ماتریس‌های قبلی را می‌خواند و نیاز به raw ندارد. بدون raw، اجرای کامل00–07 را درخواست نکنید؛ ابتدا منابع و فراداده را restore کنید.",
    )
    for cohort in ("smaw", "lohi"):
        card = json.loads(
            (
                ROOT / f"models/trained/baseline_20261206_{cohort}/model_card.json"
            ).read_text()
        )
        write(
            f"models/trained/baseline_20261206_{cohort}",
            cohort.upper() + " model",
            f"YOLO11n، seed42؛ ورودی640. کلاس‌ها: {', '.join(card['classes_in_order'])}. آستانهٔ validation: {card['confidence']}.\n\n[best.pt](best.pt) و [کارت مدل](model_card.json). SHA256: `{card['weights_sha256']}`. برای پیش‌بینی نو، notebook07 یا predict_weld؛ برای درصدهای test، notebook08. درصد کیفیت، نوع فلز و استحکام خروجی این مدل نیستند.",
        )
        write(
            f"data/exports/v2/{cohort}_originals",
            cohort.upper() + " export",
            "تصاویر اصلیِ baseline؛ dataset.yaml مسیر محلی دارد و COCO JSON/metadata برای ردیابی است. splitهای train/val/test گروهی‌اند. loader آموزش فقط train_val_only.yaml را می‌گیرد. تصاویر/برچسب‌های مشتق در Git تکرار نمی‌شوند؛ COCO و manifest اطلاعات برچسب را حفظ می‌کنند.",
        )
    (ROOT / "THIRD_PARTY_NOTICES.md").write_text(
        "# منابع ثالث و دامنهٔ انتشار\n\nمجوز سراسری برای کد تألیفی هنوز انتخاب نشده است. مجوز بسته‌های نصب‌شده و داده‌ها مستقل است. Ultralytics را مطابق [مجوز منبع](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) بررسی کنید؛ مدل‌ها با آن آموزش دیده‌اند.\n\n"
        + "\n".join(f"- **{s['id']}** — {s['url']} — {s['license']}." for s in registry)
        + "\n\n9 PDF کامل و متن‌های استخراجی، cache و آرشیوهای خام محلی در Git بازنشر نشده‌اند؛ catalog/DOI/خلاصهٔ تألیفی منتشر می‌شوند. وضعیت Q1 و دسترسی، در metadata منبع و ماتریس شواهد بررسی شود؛ همهٔ14 منبع متن کاملِ در دسترس ندارند. عمومی‌بودن مخزن مجوز منابع ناشناخته را تعیین نمی‌کند.\n",
        encoding="utf-8",
    )
    print("Section READMEs and source-specific notices written.")


if __name__ == "__main__":
    main()
