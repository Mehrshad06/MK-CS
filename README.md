# MK-CS — Weld surface defect research

پروژهٔ پژوهشی تشخیص عیب سطحی جوش، با دادهٔ قابل ردیابی، تقسیم گروهی، آموزش واقعی GPU و نوت‌بوک‌های اجراشده.

## نتیجهٔ واقعی روی test

| دامنه | Precision | Recall | micro F1 | COCO AP50:95 |
|---|---:|---:|---:|---:|
| smaw | 69.23% | 46.75% | 55.81% | 29.41% |
| lohi | 61.23% | 60.87% | 61.05% | 24.06% |

![Precision Recall F1](artifacts/evaluation/baseline_20261206/percentage_scores.png)

![Per class F1](artifacts/evaluation/baseline_20261206/per_class_F1.png)

F1 با تطبیق تشخیصی greedy و IoU=0.50 محاسبه شده است. آستانه‌های confidence فقط از validation قبلی انتخاب شده‌اند: SMAW=0.45 و LoHi=0.25. AP با `pycocotools` رسمی است؛ این دو تعریف متفاوت‌اند. Accuracy کلاسه‌بندی برای فضای کادرهای true-negative تعریف مشخصی ندارد. این درصدها **درصد کیفیت جوش نیستند**.

## شروع سریع

1. [راهنمای نوت‌بوک‌ها](notebooks/README.md) و [اجرای محلی](docs/RUN_NOTEBOOKS_FA.txt) را بخوانید.
2. برای استفاده، [نوت‌بوک 07](notebooks/07_evaluation_and_inference.ipynb)؛ برای درصدها و نمودارها، [نوت‌بوک 08](notebooks/08_percentage_detection_scores.ipynb).
3. وزن‌ها در [models/trained](models/trained/README.md) و جزئیات نتایج در [گزارش فارسی](docs/TRAINING_RESULTS_FA.txt) هستند.

```powershell
cd C:\0Me\MK-CS
.\.venv-train\Scripts\python.exe scripts/run_training_notebooks.py --evaluation-only
.\.venv-train\Scripts\python.exe scripts/run_training_notebooks.py --scores-only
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
