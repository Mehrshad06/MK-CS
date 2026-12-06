# اجرای مراحل

همهٔ دستورها از ریشهٔ مخزن اجرا شوند.

| اسکریپت | نقش |
|---|---|
| run_training_notebooks.py | اجرای06/07؛ --evaluation-only برای07؛ --scores-only برای08؛ resume/cache فعال |
| build_scores_notebook.py | ساخت اولیهٔ08؛ نوت‌بوک موجود بازنویسی نمی‌شود |
| validate_training_run.py | هش، کادر، جداسازی، checkpoint و اجرای همهٔ نوت‌بوک‌ها |
| restore_metadata.py | بازگرداندن فرادادهٔ فشرده با SHA256؛ بدون دانلود عکس |
| download_hwd.py/import_hwd.py | دریافت/ورود HWD با بررسی آرشیو |
| train_detector.py/evaluate_detector.py/benchmark_checkpoint.py | رابط‌های خط فرمان آزمایش‌ها؛ baseline ایمن از runner اجرا شده است |
| build_notebooks.py | دفترچه‌های تاریخی00–05 |
| build_documentation.py | گزارش تاریخیِ مرحلهٔ داده؛ متنِ بدون مدل را روی راهنمای جاری ننویسید |
| freeze_release.py | ثبت نسخهٔ داده؛ نسخهٔ جاری را بازتعریف نکنید |
| build_section_readmes.py | تولید READMEهای هر بخش از اطلاعات واقعی |

نوت‌بوک اجراشده را برای پاک‌کردن خروجی بازسازی نکنید. وابستگی CUDA باید جدا نصب شود؛ انتخاب دستگاه/حافظه در configs ثبت است.
