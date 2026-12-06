# داده و پایگاه داده

دادهٔ محلی کامل‌تر از clone GitHub است. [raw](raw/README.md) منابع بدون تغییر، [manifests](manifests/README.md) ورودی ردیابی، [curated/v2](curated/v2/README.md) نسخهٔ قفل‌شده و [exports](exports/README.md) ورودی YOLO/COCO است.

فایل‌های فرادادهٔ بزرگ بدون تغییر بایت‌های اصلی به `published_metadata` فشرده می‌شوند. `python scripts/restore_metadata.py` آن‌ها را با SHA256 بازمی‌گرداند. این کار عکس‌های خام را دانلود نمی‌کند. مسیر و هش هر عکس در manifest است؛ منابع از dataset_registry قابل دسترسی‌اند. SQLite بعد از restore قابل استفاده است. داده‌های D02/D03 برای baseline سطحی استفاده نشده‌اند؛ محدودهٔ مجوز و معنا هنوز نیازمند بررسی است.
