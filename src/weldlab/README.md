# weldlab API

ماژول‌های `curation/grouping/splitting/annotations` برای داده، `database/export/quality` برای تولید و بررسی، `training` برای GPU و بازیابی، `evaluation` برای COCO و تطبیق تشخیصی، `inference` برای بارگذاری/پیش‌بینی، `scores` برای درصدها و `training_report/plots` برای گزارش هستند.

ورودی: root پروژه و metadata نسخه‌دار؛ خروجی‌ها زیر artifacts/data/models. `predict_weld(root,path,cohort)` یک Ultralytics Results می‌دهد. `scores_from_confusion` از شمارش کادرها محاسبه می‌کند و Accuracy را None می‌گذارد. Import به‌تنهایی نباید آموزش را شروع کند.
