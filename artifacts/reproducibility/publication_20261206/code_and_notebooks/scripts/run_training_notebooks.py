"""Build and execute CUDA notebooks, saving outputs after every completed cell."""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import threading
from copy import deepcopy
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from weldlab.training import atomic_json


def check_local_transport():
    """Fail promptly when a sandbox blocks Jupyter's local TCP transport."""
    try:
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(3)
            with socket.create_connection(listener.getsockname(), timeout=3):
                connection, _ = listener.accept()
                connection.close()
    except OSError as error:
        raise RuntimeError(
            "Jupyter needs local TCP access (127.0.0.1). Enable local network access "
            "in the execution environment, then rerun; saved models are unchanged."
        ) from error


def build():
    setup = """from pathlib import Path
import sys, json, yaml
import pandas as pd
from IPython.display import display, Image, Markdown
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists())
import os
for key, relative in {"YOLO_CONFIG_DIR": "work/ultralytics", "MPLCONFIGDIR": "work/matplotlib-train", "TORCH_HOME": "work/torch", "TEMP": "work/tmp", "TMP": "work/tmp"}.items():
    os.environ[key] = str(ROOT / relative)
    (ROOT / relative).mkdir(parents=True, exist_ok=True)
os.environ["YOLO_AUTOINSTALL"] = "false"
sys.path.insert(0, str(ROOT / "src"))
from weldlab.io import read_json
from weldlab.training import train_cohort, resources
CONFIG = yaml.safe_load((ROOT / "configs/training_session.yaml").read_text())
import torch
torch.cuda.set_per_process_memory_fraction(CONFIG["max_gpu_memory_fraction"], 0)
torch.set_num_threads(4)
print("GPU resources:", resources())
print("Only train receives gradients; validation selects best checkpoint; test is locked.")
from ultralytics import settings
settings.update({key: False for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
def show_figure(fig, save_to=None):
    import io
    import matplotlib.pyplot as plt
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    pixels = buffer.getvalue()
    if save_to is not None:
        Path(save_to).write_bytes(pixels)
    display(Image(data=pixels))
    plt.close(fig)
"""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell("""# آموزش ایمن baseline روی GPU
آموزش واقعی از همین نوت‌بوک اجرا می‌شود. دادهٔ train برای یادگیری است؛ validation برای انتخاب checkpoint و توقف زودهنگام. test وارد trainer نمی‌شود.
مدل YOLO11n، batch=4، AMP، workers=0؛ ذخیرهٔ last/best و نسخهٔ قابل ادامه پس از هر epoch. سقف allocator برابر نصف VRAM است؛ این کنترل‌ها احتمال خرابی را کم می‌کنند و تضمین عدم کرش سیستم نیستند.
این یک baseline با seed=42 است، نه اثبات بهترین مدل. تصاویر فاقد عیب تأییدشده و شناسهٔ قطعهٔ کامل هنوز نداریم. امتیاز اطمینان مدل، درصد کیفیت جوش نیست.
اجرای مجدد، آموزش کامل‌شده را استفاده می‌کند و آموزش قطع‌شده را از checkpoint بازیابی می‌کند."""),
        nbf.v4.new_code_cell(setup),
        nbf.v4.new_code_cell("""from weldlab.training import verify_recovery
display(verify_recovery(ROOT))"""),
    ]
    for cohort in ("smaw", "lohi"):
        nb.cells += [
            nbf.v4.new_markdown_cell(
                f"## {cohort.upper()} — آموزش مستقل با واژگان عیب همان منبع"
            ),
            nbf.v4.new_code_cell(f"""# نمونهٔ train؛ تصویر test در زمان آموزش نمایش داده نمی‌شود
import matplotlib.pyplot as plt
from PIL import Image as PILImage
export = ROOT / "data/exports/v2/{cohort}_originals"
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, path in zip(axes, sorted((export / "images/train").glob("*"))[:3]):
    ax.imshow(PILImage.open(path)); ax.set_title(path.name[:28]); ax.axis("off")
plt.tight_layout(); show_figure(fig)
"""),
            nbf.v4.new_code_cell(f'''{cohort}_run = train_cohort(ROOT, "{cohort}", CONFIG)
display(pd.DataFrame([{cohort}_run]))
display(Image(filename=str(Path({cohort}_run["best"]).parents[1] / "results.png")))
'''),
        ]
    nb.cells.append(
        nbf.v4.new_code_cell("""import subprocess
from importlib.metadata import distributions
lock = "\\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata['Name'].lower() != 'weldlab')) + "\\n"
(ROOT / "requirements-training-lock.txt").write_text(lock, encoding="utf-8")
print("Training environment locked; both runs retain separate weights and provenance.")""")
    )
    save("06_safe_baseline_training.ipynb", nb)

    evaluation = nbf.v4.new_notebook()
    evaluation.cells = [
        nbf.v4.new_markdown_cell("""# ارزیابی نهایی و استفادهٔ مجدد از مدل
checkpoint با validation انتخاب شده است. آستانهٔ confidence با F1 روی validation انتخاب و پیش از بازکردن test ثبت می‌شود. خروجی test ذخیره و در اجراهای بعدی بازخوانی می‌شود؛ تنظیم مدل پس از دیدن test مجاز نیست.
AP با پیاده‌سازی رسمی COCO محاسبه می‌شود. این دو مجموعه positive-only هستند و کیفیت سازه‌ای یا استحکام جوش را از عکس اثبات نمی‌کنند."""),
        nbf.v4.new_code_cell(setup),
        nbf.v4.new_code_cell("""from weldlab.inference import evaluate_once, predict_weld
all_metrics = []
for cohort in CONFIG["cohorts"]:
    completed = read_json(ROOT / "artifacts/training" / f"{CONFIG['session_id']}_{cohort}" / "completed.json")
    measured = evaluate_once(ROOT, cohort, completed, CONFIG["session_id"])
    for split, values in measured.items():
        all_metrics.append({"cohort": cohort, "split": split, **values})
table = pd.DataFrame(all_metrics)
display(table)
table.to_csv(ROOT / "artifacts/evaluation/baseline_metrics.csv", index=False)
"""),
    ]
    for cohort in ("smaw", "lohi"):
        evaluation.cells += [
            nbf.v4.new_markdown_cell(f"## نمودارها و نمونه‌های {cohort.upper()}"),
            nbf.v4.new_code_cell(f'''folder = ROOT / "artifacts/evaluation" / f"{{CONFIG['session_id']}}_{cohort}"
for filename in ("precision_recall.png", "confusion.png"):
    display(Image(filename=str(folder / "test" / filename)))
from weldlab.inference import qualitative_examples
fig = qualitative_examples(ROOT, "{cohort}", CONFIG["session_id"])
show_figure(fig, folder / "test/qualitative_examples.png")
'''),
        ]
    evaluation.cells += [
        nbf.v4.new_markdown_cell("""## استفاده روی عکس جدید
در سلول زیر مسیر عکس خودتان و دامنهٔ منطبق را انتخاب کنید. `smaw` سه عیب slag inclusion / spatter / undercut و `lohi` چهار برچسب pore / deposit / discontinuity / stain دارد. سیستم هنوز نوع فلز یا فرایند جوش را از روی عکس تشخیص نمی‌دهد.
`result.boxes` خروجی عددی و `result.plot()` تصویر علامت‌گذاری‌شده را می‌دهد. فراخوانی زیر غیرفعال است تا مسیر واقعی عکس جدید را وارد کنید."""),
        nbf.v4.new_code_cell("""# result = predict_weld(ROOT, r"C:\\path\\to\\new_weld.jpg", cohort="smaw")
# display(Image(data=__import__('cv2').imencode('.png', result.plot())[1].tobytes()))
# print(result.boxes.data.cpu())
"""),
    ]
    evaluation.cells.append(
        nbf.v4.new_code_cell("""from weldlab.training_report import build_training_report
report = build_training_report(ROOT, CONFIG["session_id"])
display(pd.DataFrame(report["resolution_slices"]))
summary_folder = ROOT / "artifacts/evaluation" / CONFIG["session_id"]
for name in ("generalization", "resources", "validation_threshold", "test_per_class_AP"):
    display(Image(filename=str(summary_folder / f"{name}.png")))
display(Markdown("گزارش فارسی و راهنمای وزن‌ها: `docs/TRAINING_RESULTS_FA.txt`"))
""")
    )
    evaluation.cells.append(
        nbf.v4.new_code_cell("""from weldlab.inference import benchmark_checkpoint
timings = []
for cohort in CONFIG["cohorts"]:
    latency = benchmark_checkpoint(ROOT, cohort, CONFIG["session_id"])
    timings.append({k: v for k, v in latency.items() if k != "samples_ms"})
    display(Image(filename=str(ROOT / "artifacts/evaluation" / f"{CONFIG['session_id']}_{cohort}" / "latency.png")))
display(pd.DataFrame(timings))
""")
    )
    save("07_evaluation_and_inference.ipynb", evaluation)


def save(name, nb):
    if "--refresh-inference" in sys.argv and name.startswith("06"):
        return
    destination = ROOT / "notebooks" / name
    if destination.exists():
        existing = nbf.read(destination, as_version=4)
        if any(c.get("execution_count") is not None for c in existing.cells):
            raise RuntimeError(
                f"Refusing to overwrite executed notebook {name}; run without --build-only to resume"
            )
    nb.metadata["kernelspec"] = {
        "name": "weldlab-train",
        "display_name": "Python (WeldLab CUDA)",
        "language": "python",
    }
    nbf.write(nb, destination)


def execute(name):
    check_local_transport()
    path = ROOT / "notebooks" / name
    nb = nbf.read(path, as_version=4)
    lock = threading.Lock()
    stopped = threading.Event()

    # Persist completed-cell outputs even if a later cell or kernel fails.
    def persist(**kwargs):
        with lock:
            temporary = path.with_suffix(".ipynb.tmp")
            nbf.write(deepcopy(nb), temporary)
            os.replace(temporary, path)

    def autosave():
        while not stopped.wait(20):
            persist()

    worker = threading.Thread(target=autosave, daemon=True)
    worker.start()
    client = NotebookClient(
        nb,
        timeout=None,
        startup_timeout=60,
        kernel_name="weldlab-train",
        resources={"metadata": {"path": str(ROOT)}},
        on_cell_executed=persist,
    )
    try:
        client.execute()
    finally:
        stopped.set()
        worker.join(timeout=5)
        persist()
    errors = [
        out
        for cell in nb.cells
        for out in cell.get("outputs", [])
        if out.output_type == "error"
    ]
    atomic_json(
        ROOT / "artifacts/logs" / (name + ".json"),
        {
            "code_cells": sum(c.cell_type == "code" for c in nb.cells),
            "errors": len(errors),
        },
    )
    print("EXECUTED", name, flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    kernel = ROOT / "work/jupyter/kernels/weldlab-train/kernel.json"
    atomic_json(
        kernel,
        {
            "argv": [
                str(ROOT / ".venv-train/Scripts/python.exe"),
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Python (WeldLab CUDA)",
            "language": "python",
        },
    )
    for key, value in {
        "JUPYTER_PATH": "work/jupyter",
        "JUPYTER_RUNTIME_DIR": "work/jupyter/runtime",
        "IPYTHONDIR": "work/ipython-train",
        "MPLCONFIGDIR": "work/matplotlib-train",
        "YOLO_CONFIG_DIR": "work/ultralytics",
    }.items():
        os.environ[key] = str(ROOT / value)
        (ROOT / value).mkdir(parents=True, exist_ok=True)
    if "--build-only" in sys.argv or "--refresh-inference" in sys.argv:
        build()
    else:
        names = (
            "06_safe_baseline_training.ipynb",
            "07_evaluation_and_inference.ipynb",
        )
        if "--evaluation-only" in sys.argv:
            names = names[1:]
        if "--scores-only" in sys.argv:
            names = ("08_percentage_detection_scores.ipynb",)
        for name in names:
            execute(name)
        atomic_json(
            ROOT / "artifacts/logs/notebook_runner_status.json",
            {"status": "completed", "notebooks": list(names)},
        )
