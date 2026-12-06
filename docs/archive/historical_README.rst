WeldLab: traceable weld-image research
=====================================

Open START_HERE.html for the Persian project guide.
Data release v2: 10183 records / 10162 unique byte hashes; 3392 original baseline images.
Two real YOLO11n detectors have been trained and evaluated in executed CUDA notebooks.
These predict surface defect boxes/classes, not metal grade or mechanical quality percent.

Start here
----------
* notebooks/06_safe_baseline_training.ipynb: real GPU training and tested recovery.
* notebooks/07_evaluation_and_inference.ipynb: cached official evaluation, plots and new-image use.
* models/trained/baseline_20261206_smaw and ..._lohi: best.pt and model_card.json.
* docs/TRAINING_RESULTS_FA.txt: measured results and limits.
* docs/RUN_NOTEBOOKS_FA.txt: kernel selection, execution and recovery instructions.
* docs/NEXT_EXPERIMENTS_FA.txt: priorities derived from validation evidence.
* artifacts/logs/training_final_validation.json: image/label/model/notebook verification.

Measured held-out COCO AP50:95: SMAW0.2941, LoHi0.2406.
SMAW stopped at epoch79 (best validation epoch59); LoHi at epoch70 (best epoch50).
There is a train/validation gap, especially in SMAW; absence of memorization is not guaranteed.
All eight notebooks have executed cells and no cell errors. Training has four inline PNGs;
evaluation/inference has twelve. Twenty-two tests pass.

Environment and reproduction
----------------------------
Data/EDA: .venv, requirements-lock.txt. GPU: .venv-train, requirements-training-lock.txt.
Run inside C:\0Me\AliMK:

  .\.venv-train\Scripts\python.exe scripts/run_training_notebooks.py
  .\.venv-train\Scripts\python.exe scripts/run_training_notebooks.py --evaluation-only
  .\.venv-train\Scripts\python.exe scripts/validate_training_run.py

Existing completed training is reused; interrupted training resumes from recovery checkpoints.
Evaluation choices are locked before test inference. Cached predictions/metrics are reused.
Do not use --build-only on executed notebooks. Local Jupyter transport requires 127.0.0.1 TCP access.
The runner checks this with a short timeout and uses the Windows selector event loop.
Older build_documentation.py generates the historical data-only report; the current guide is
updated by notebook07/build_training_report. Do not overwrite the current guide with the old report.

Research layout and limits
--------------------------
src/weldlab holds reusable code; notebooks execute it and retain actual figures/tables.
data/raw is unchanged; data/curated/v2 is frozen; data/exports/v2 contains YOLO/COCO exports.
book contains14 literature records:9 full PDFs,5 with limited-access evidence only.
artifacts/research/literature_to_design.csv records the scope and use of all14 sources.
artifacts/reproducibility/baseline_20261206 snapshots final code/notebooks with SHA256 hashes.

Baseline data are positive-only. Certified healthy samples and independent physical specimen
IDs are still missing. Source-photo/hash split overlaps are zero; physical weld independence
is not proven for all sources. Confidence and AP are not weld quality percentages.
