# TS4H SUD Risk Pipeline
Hi, this is the source code associated with the paper "4 Hz, 4 Pages: Just-in-Time Substance Use Relapse Risk Detection from Wearable Time Series Data" : https://openreview.net/pdf?id=1PaFJYELBu

It contains the moving parts that are used for building the code's pipeline. Pipeline diagram below: 

<img width="2000" height="1414" alt="pipeline_diagram(1)" src="https://github.com/user-attachments/assets/7103eba5-524d-4195-8804-04752660736f" />

A minimal, CPU-first pipeline for just-in-time SUD binary risk detection from wearable time series. Two Python source files under `src/`: `core.py` and `cli.py`. Baselines: CompactFeatures + Logistic/Ridge (fallback) and optional MiniRocket+Ridge when `sktime` is available. Includes LOSO evaluation and streaming inference.

## Installing datasets
If you want to get the pre-existing data sources, download everything-
1. CAN-STRESS: https://zenodo.org/records/14842061
2. PHYSIONET-STRESS: https://physionet.org/content/wearable-exam-stress/1.0.0/ 
3. WESAD: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection 

## Quickstart

```bash
# 1) Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Standardize raw → tidy CSV (example: WESAD)
python -m src.cli standardize --dataset wesad --raw data/raw/wesad --out data/processed/wesad.csv

# 3) Train (LOSO by default)
python -m src.cli train --data data/processed/wesad.csv --out runs/exp1 --win 30 --stride 10

# 4) Evaluate (same CSV or external)
python -m src.cli eval --data data/processed/wesad.csv --ckpt runs/exp1/model.pkl

# 5) Stream demo from a growing CSV
python -m src.cli stream --data data/processed/wesad.csv --win 30 --stride 10 --follow
```

Common flags:
- `--subject-col`, `--time-col`, `--label-col`: column remap if needed.
- `--sensor-cols`: JSON mapping (e.g., `{"ACC_X":"ax","EDA":"gsr"}`).
- `--fs 4`, `--win 30`, `--stride 10`, `--sensors ACC_X,ACC_Y,ACC_Z,BVP,EDA,TEMP`.
- `--force-fallback` to use CompactFeatures model even if MiniRocket is available.

## Data standardization

Writes a tidy CSV with columns: `subject_id, t, label, ACC_X, ACC_Y, ACC_Z, BVP, EDA, TEMP, label_source`.

Helpful flags:
- `--allow-heuristic-labels` + `--event-radius S` (dev only; heuristic positives are excluded from reported metrics by default)
- `--retain-neighborhood S` keep ±S seconds around events/intervals
- `--background-stride S` sample background negatives every S seconds
- `--limit-subjects N`, `--limit-seconds T` for smoke runs

Examples:
```bash
# PhysioNet Stress
python -m src.cli standardize --dataset physionet_stress --raw data/raw/physionet_stress --out data/processed/physionet_stress.csv

# CAN-STRESS (compact output)
python -m src.cli standardize --dataset can_stress --raw data/raw/can_stress --out data/processed/can_stress.csv --fs 4 --retain-neighborhood 600 --background-stride 60
```

## Training (LOSO) and evaluation

Model options:
- Fallback (explicit via `--force-fallback`): CompactFeatures + Logistic/Ridge
- MiniRocket (drop `--force-fallback`, requires `sktime`)

Windowing & sensors:
- `--win` (s), `--stride` (s) at 4 Hz
- `--sensors` to subset channels (e.g., `EDA,BVP,TEMP`)

Per-dataset baselines:
```bash
# WESAD
python -m src.cli train --data data/processed/wesad.csv --out runs/wesad_exp1 --win 30 --stride 10

# PhysioNet Stress
python -m src.cli train --data data/processed/physionet_stress.csv --out runs/physionet_exp1 --win 30 --stride 10

# CAN-STRESS (fallback recommended for robustness)
python -m src.cli train --data data/processed/can_stress.csv --out runs/can_exp1 --force-fallback --win 30 --stride 10
```

Fast dev variants:
```bash
python -m src.cli train --data data/processed/can_stress.csv --out runs/can_fast --force-fallback --win 20 --stride 20 --no-plots
# Sensor focus (often strong)
python -m src.cli train --data data/processed/wesad.csv --out runs/wesad_edabvp --win 30 --stride 10 --sensors EDA,BVP,TEMP
```

## Online (batched) training (memory-bounded)

Stream per-subject windows with an online SGD head:
- `--online` enable streaming/partial_fit
- `--online-epochs N` number of passes over subjects (default 1)
- `--class-balanced` upsample positives within each subject per epoch

Example:
```bash
python -m src.cli train --data data/processed/can_stress.csv \
  --out runs/can_online_mp3 --win 30 --stride 10 \
  --online --online-epochs 3 --class-balanced
```
Note: Online is RAM-bounded but typically slightly below the cached fallback or MiniRocket in accuracy.

## Run all (orchestrated)

Standardize → train → eval across all datasets with batching:
```bash
python -m src.cli run_all --raw-root data/raw --processed-root data/processed --runs-root runs \
  --fs 4 --win 30 --stride 10 --batch-size 3 --force-fallback
```
Optional: `--retain-neighborhood 600 --background-stride 60`, `--allow-heuristic-labels --event-radius 60` (dev only), `--resume-batch K` to continue.

## Streaming inference

Emit JSONL risk scores from a (growing) CSV:
```bash
python -m src.cli stream --data data/processed/wesad.csv --win 30 --stride 10 --follow > runs/stream_wesad.jsonl
```

## Outputs

Each training run writes to `runs/<name>/`:
- `metrics.csv` (AUPRC, AUROC, F1@opt, TTD@80% recall, measured latency)
- `pr_curve.png`, `latency.png` (unless `--no-plots`)
- `model.pkl`

## Window/stride guidance
- WESAD: `--win 30 --stride 10`
- PhysioNet Stress: `--win 30 --stride 10`
- CAN-STRESS: start `--win 30 --stride 10`; if slow, `--stride 20`; for dev `--win 20 --stride 20`

Smaller stride → more windows (better AUPRC/earlier detection) at higher compute. Larger window → more context but heavier per-window compute.

## Performance tips
- Prefer cached fallback or MiniRocket for accuracy; use online when RAM is limited.
- Apple Silicon threads:
```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
```
- CAN-STRESS: compact outputs help: `--retain-neighborhood 600 --background-stride 60`.

## Troubleshooting
- Zero positives/degenerate folds: consider `--allow-heuristic-labels --event-radius 60` for development (heuristics excluded from metrics), or ensure protocol intervals exist.
- OS kills during standardize: use `run_all --batch-size`; standardization streams per subject; thread caps applied.
- Huge time grids avoided by aligning on overlapping absolute (UNIX) times for modalities/tags.

## CLI quick reference

```bash
# Standardize
python -m src.cli standardize --dataset {wesad|physionet_stress|can_stress} --raw <raw_dir> --out <out_csv> [flags]

# Train
python -m src.cli train --data <processed_csv> --out <run_dir> [--force-fallback|MiniRocket] [--online ...] [--win W --stride S] [--sensors ...]

# Eval
python -m src.cli eval --data <processed_csv> --ckpt <run_dir>/model.pkl

# Stream
python -m src.cli stream --data <processed_csv> --win W --stride S [--follow]

# Run all
python -m src.cli run_all --raw-root data/raw --processed-root data/processed --runs-root runs [flags]
```

## License
Apache-2.0
