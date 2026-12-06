# تنظیمات آزمایش

`training_session.yaml` تنظیمات اجرای واقعی seed42 است؛ batch4، imgsz640، AMP، workers0، AdamW، patience20 و سقف allocator نصف VRAM. سایر تنظیمات/طرح‌ها الزاماً اجرا نشده‌اند. `similarity_decisions.csv` تصمیم بازبینی شباهت است. برای تغییر مدل/seed/hyperparameter یک session تازه بسازید و test را برای انتخاب تنظیمات استفاده نکنید.
