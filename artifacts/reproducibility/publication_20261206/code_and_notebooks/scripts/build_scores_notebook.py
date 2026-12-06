"""Create the additive percentage-metrics notebook without changing existing notebooks."""

from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parents[1]
path = root / "notebooks/08_percentage_detection_scores.ipynb"
if path.exists():
    raise SystemExit("Notebook already exists; execute it through --scores-only")
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "name": "weldlab-train",
    "display_name": "Python (MK-CS CUDA)",
    "language": "python",
}
nb.cells = [
    nbf.v4.new_markdown_cell("""# درصدهای واقعی تشخیص عیب
Precision، Recall و F1 از ماتریس‌های پیش‌بینیِ ذخیره‌شده محاسبه می‌شوند؛ هیچ آموزش، تنظیم آستانه یا ارزیابی تازهٔ مدل روی test انجام نمی‌شود.
آستانه‌ها از validation قبلی هستند. IoU=0.50 و تطبیق greedyِ تشخیصی به‌کار می‌رود؛ AP رسمی COCO جداست.
Accuracy معمولی به تعداد true-negative نیاز دارد که برای فضای کادرهای تشخیص شیء تعریف مشخصی ندارد. F1 درصد کیفیت جوش نیست."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import os, sys
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists())
os.environ["MPLCONFIGDIR"] = str(ROOT / "work/matplotlib-train")
sys.path.insert(0, str(ROOT / "src"))
from IPython.display import display, Image
from weldlab.scores import build_percentage_report
table = build_percentage_report(ROOT)
display(table.round(2))
"""),
    nbf.v4.new_code_cell("""folder = ROOT / "artifacts/evaluation/baseline_20261206"
for name in ("percentage_scores", "per_class_F1"):
    display(Image(filename=str(folder / f"{name}.png")))
"""),
    nbf.v4.new_markdown_cell("""گزارش فارسی: `docs/PERCENTAGE_METRICS_FA.txt`.
TP: کلاس درست و کادر منطبق؛ FP: اعلام اضافی/کلاس اشتباه؛ FN: عیب از دست‌رفته/کلاس اشتباه.
Precision=TP/(TP+FP)، Recall=TP/(TP+FN)، F1=2TP/(2TP+FP+FN). حالت مخرج صفر با مقدار صفر گزارش شده است.
جداسازی گروه‌ها مانع نشت شناخته‌شده است؛ تفاوت عملکرد train و validation همچنان باید در انتخاب آزمایش‌های آینده در نظر گرفته شود."""),
]
nbf.write(nb, path)
print(path)
