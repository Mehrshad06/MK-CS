# انتشار GitHub

مخزن مقصد: <https://github.com/Mehrshad06/MK-CS>؛ پروژهٔ محلی: `C:\0Me\MK-CS`.

کد، READMEها،9 نوت‌بوک، مدل نهایی، نمودارها و بستهٔ فراداده آماده و در Git ثبت شده‌اند. محیط‌ها، داده‌های خام حجیم، cache، optimizerهای بازیابی و متن کامل منابع ثالث طبق `.gitignore` محلی می‌مانند. `scripts/restore_metadata.py` تمام19 بستهٔ فشرده را با SHA256 بازمی‌گرداند؛ بازگردانی و اجرای کپی تازه آزمایش شده است.

## دسترسی انتشار

در محیط اجرای فعلی، Git Credential Manager دسترسی لازم را ندارد. اتصال GitHub نیز هنگام ایجاد README خطای `403 Resource not accessible by integration` داده است. بنابراین تا احراز هویت/مجوز مناسب، انتشار موفق ادعا نمی‌شود.

دستور زیر را در ترمینال معمولی خودتان، خارج از محیط محدود اجرای عامل، اجرا کنید:

```powershell
git -C "C:\0Me\MK-CS" -c credential.username=Mehrshad06 push -u origin main
```

یا اسکریپت `scripts/publish_repository.ps1` را در PowerShell خودتان اجرا کنید؛ مقصد و شاخه را بررسی می‌کند و SHA محلی/remote را پس از push تطبیق می‌دهد. از force استفاده نمی‌کند. اگر Git ورود خواست، از جریان رسمی GitHub/Git Credential Manager استفاده کنید؛ توکن یا رمز را در چت نفرستید.

اگر اتصال GitHubِ عامل به نوشتن Contents همین مخزن مجاز شود، عامل می‌تواند انتشار را از آن اتصال ادامه دهد. دسترسی admin کاربر به مخزن، الزاماً به معنی مجوز نوشتن برای integration نیست.
