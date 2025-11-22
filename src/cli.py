"""
Command-line interface for the two-file pipeline.

Subcommands:
- standardize: raw → tidy CSV
- train: LOSO training/eval with minimal plots and CSV metrics
- eval: Evaluate a saved checkpoint on a processed CSV
- stream: Stream risk scores from a (growing) processed CSV

Progress bars include ETA and fold-level AUPRC where applicable.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from time import time

from .core import (
    SENSOR_COLUMNS,
    RNG_SEED,
    Streamer,
    choose_model,
    iter_windows,
    set_global_determinism,
    standardize_dataset,
    train_eval,
    preflight_viability,
)


def _apply_column_mapping(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Optionally remap columns to the unified schema based on CLI flags."""

    df = df.copy()
    if args.subject_col and args.subject_col in df.columns:
        df.rename(columns={args.subject_col: "subject_id"}, inplace=True)
    if args.time_col and args.time_col in df.columns:
        df.rename(columns={args.time_col: "t"}, inplace=True)
    if args.label_col and args.label_col in df.columns:
        df.rename(columns={args.label_col: "label"}, inplace=True)
    if args.sensor_cols:
        mapping: Dict[str, str] = {}
        for name in SENSOR_COLUMNS:
            if name in args.sensor_cols and args.sensor_cols[name] in df.columns:
                mapping[args.sensor_cols[name]] = name
        if mapping:
            df.rename(columns=mapping, inplace=True)
    return df


def cmd_standardize(ns: argparse.Namespace) -> None:
    set_global_determinism(RNG_SEED)
    standardize_dataset(
        dataset=ns.dataset,
        raw_root=ns.raw,
        out_csv=ns.out,
        fs=float(ns.fs),
        allow_heur=bool(ns.allow_heuristic_labels),
        limit_subjects=ns.limit_subjects,
        limit_seconds=ns.limit_seconds,
        event_radius_s=ns.event_radius,
        retain_neighborhood_s=ns.retain_neighborhood,
        background_stride_s=ns.background_stride,
    )
    print(f"Wrote tidy CSV → {ns.out}")


def _load_processed(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    print("Loading processed CSV..." + str(path))
    df = pd.read_csv(path)
    df = _apply_column_mapping(df, args)
    # Ensure required columns exist
    req = {"subject_id", "t", "label"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    # Ensure sensor columns exist; if missing, create as NaN
    for sc in SENSOR_COLUMNS:
        if sc not in df.columns:
            df[sc] = np.nan
    # Deterministic ordering
    df = df.sort_values(["subject_id", "t"], kind="mergesort").reset_index(drop=True)
    return df


def cmd_train(ns: argparse.Namespace) -> None:
    print("Training...")
    set_global_determinism(RNG_SEED)
    out_dir = Path(ns.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _load_processed(Path(ns.data), ns)
    try:
        n_rows = len(df)
        n_subj = df["subject_id"].astype(str).nunique()
        print(f"Data loaded: rows={n_rows}, subjects={n_subj}")
    except Exception:
        pass
    if ns.limit_subjects is not None and ns.limit_subjects > 0:
        print(f"Limiting to {ns.limit_subjects} subjects")
        keep = set(df["subject_id"].astype(str).unique()[: int(ns.limit_subjects)])
        df = df[df["subject_id"].astype(str).isin(keep)].copy()
    if ns.limit_seconds is not None and ns.limit_seconds > 0:
        print(f"Limiting to {ns.limit_seconds} seconds")
        df = df[df["t"] <= float(ns.limit_seconds)].copy()
    print("Entering sensor selection")
    sensors = ns.sensors.split(",") if ns.sensors else SENSOR_COLUMNS
    prefer_mini = not bool(ns.force_fallback)
    external_df = None
    if ns.external_data:
        print("Loading external data")
        external_df = _load_processed(Path(ns.external_data), ns)
    # Preflight viability:
    # print("Entering preflight viability")
    # ok, report = preflight_viability(
    #     df,
    #     win_s=int(ns.win),
    #     stride_s=int(ns.stride),
    #     sensors=sensors,
    #     exclude_heuristic_from_metrics=not bool(ns.include_heur_in_metrics),
    # )
    # if not ok and not bool(ns.allow_degenerate):
    #     raise RuntimeError(f"Preflight failed: {report}")
    # else: 
    #     print("Preflight passed. Entering training")
    print("Entering training")
    metrics = train_eval(
        df=df,
        out_dir=out_dir,
        win_s=int(ns.win),
        stride_s=int(ns.stride),
        prefer_minirocket=prefer_mini,
        sensors=sensors,
        minimal_plots=not bool(ns.no_plots),
        external_df=external_df,
        exclude_heuristic_from_metrics=not bool(ns.include_heur_in_metrics),
        online=bool(getattr(ns, "online", False)),
        online_epochs=int(getattr(ns, "online_epochs", 1)),
        online_class_balanced=bool(getattr(ns, "class_balanced", False)),
    )
    print("Training complete")
    print(json.dumps(metrics, indent=2))


def cmd_eval(ns: argparse.Namespace) -> None:
    set_global_determinism(RNG_SEED)
    import pickle

    df = _load_processed(Path(ns.data), ns)
    sensors = ns.sensors.split(",") if ns.sensors else SENSOR_COLUMNS
    # Load model
    with open(ns.ckpt, "rb") as f:
        model = pickle.load(f)

    # Evaluate in a single pass over windows
    win = int(ns.win)
    stride = int(ns.stride)
    windows = list(iter_windows(df, win_s=win, stride_s=stride, sensors=sensors))

    y_true: List[int] = [w.y for w in windows]
    if hasattr(model, "predict_proba"):
        if model.__class__.__name__ == "CompactFeaturesLogReg":
            y_prob = model.predict_proba(windows)[:, 1]
        else:
            Xn = np.stack([w.X for w in windows], axis=0)
            y_prob = model.predict_proba(Xn)[:, 1]
    else:
        raise RuntimeError("Loaded model does not support predict_proba")

    # Save metrics in the same directory as ckpt
    from .core import compute_metrics

    metrics = compute_metrics(np.array(y_true, dtype=int), np.array(y_prob, dtype=float))
    out_dir = Path(ns.out) if ns.out else Path(Path(ns.ckpt).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics_eval.csv", index=False)
    print(json.dumps(metrics, indent=2))


def _follow_file(fp: Path):
    """Generator that yields new lines appended to a file (like tail -f)."""

    with fp.open("r") as f:
        # Seek to end initially
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            yield line


def cmd_stream(ns: argparse.Namespace) -> None:
    set_global_determinism(RNG_SEED)
    df_path = Path(ns.data)
    df = _load_processed(df_path, ns)
    sensors = ns.sensors.split(",") if ns.sensors else SENSOR_COLUMNS
    model = choose_model(prefer_minirocket=not bool(ns.force_fallback))

    # Fit a quick baseline on the first subject to warm up the model
    first_subj = df["subject_id"].astype(str).unique()[0]
    df_first = df[df["subject_id"] == first_subj].copy()
    windows = list(iter_windows(df_first, win_s=int(ns.win), stride_s=int(ns.stride), sensors=sensors))
    if model.__class__.__name__ == "CompactFeaturesLogReg":
        model.fit(windows)
    else:
        Xn = np.stack([w.X for w in windows], axis=0)
        yn = np.array([w.y for w in windows], dtype=int)
        model.fit(Xn, yn)

    streamer = Streamer(model=model, win_s=int(ns.win), stride_s=int(ns.stride), fs=float(ns.fs), sensors=sensors)

    # Stream rows from the CSV; if --follow, keep watching for appended rows
    emitted = 0
    def emit_from_df(df_iter: pd.DataFrame):
        nonlocal emitted
        for _, row in df_iter.iterrows():
            rec = streamer.update(row.to_dict(), subject_id=str(row.get("subject_id", "stream")))
            if rec is not None:
                print(rec)
                emitted += 1

    # Initial pass
    emit_from_df(df)
    if ns.follow:
        # Follow the file for appended lines
        with df_path.open("r") as f:
            header = f.readline()
        for line in _follow_file(df_path):
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            # Construct a dict using header
            # Reload header in case
            with df_path.open("r") as f:
                header = f.readline().strip().split(",")
            row = {h: (float(v) if h in ["t", "label"] or h in SENSOR_COLUMNS else v) for h, v in zip(header, parts)}
            rec = streamer.update(row, subject_id=str(row.get("subject_id", "stream")))
            if rec is not None:
                print(rec)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SUD risk pipeline (two-file, CPU-fast, deterministic)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Common options helper
    def add_common(o: argparse.ArgumentParser):
        o.add_argument("--subject-col", dest="subject_col", default=None, help="Column name for subject_id if different")
        o.add_argument("--time-col", dest="time_col", default=None, help="Column name for t if different")
        o.add_argument("--label-col", dest="label_col", default=None, help="Column name for label if different")
        o.add_argument(
            "--sensor-cols",
            dest="sensor_cols",
            type=json.loads,
            default=None,
            help='JSON mapping for sensor column names, e.g., {"ACC_X":"ax","EDA":"gsr"}',
        )
        o.add_argument("--fs", type=float, default=4.0, help="Sampling rate for standardization/streaming (Hz)")
        o.add_argument("--win", type=int, default=30, help="Window size in seconds")
        o.add_argument("--stride", type=int, default=10, help="Stride in seconds")
        o.add_argument("--sensors", type=str, default=",".join(SENSOR_COLUMNS), help="Comma-separated sensor columns to use")

    ps = sub.add_parser("standardize", help="Standardize raw dataset to tidy CSV")
    ps.add_argument("--dataset", required=True, choices=["wesad", "physionet_stress", "can_stress"], help="Dataset selector")
    ps.add_argument("--raw", required=True, help="Path to raw dataset root")
    ps.add_argument("--out", required=True, help="Output CSV path")
    ps.add_argument("--allow-heuristic-labels", action="store_true", help="Allow heuristic labels (excluded from reported metrics)")
    ps.add_argument("--fs", type=float, default=4.0, help="Resample sampling rate (Hz)")
    ps.add_argument("--limit-subjects", dest="limit_subjects", type=int, default=None, help="Limit number of subjects for quick runs")
    ps.add_argument("--limit-seconds", dest="limit_seconds", type=float, default=None, help="Limit duration per subject for quick runs")
    ps.add_argument("--event-radius", dest="event_radius", type=float, default=None, help="Radius (s) to expand point tags into intervals when heuristics allowed")
    ps.add_argument("--retain-neighborhood", dest="retain_neighborhood", type=float, default=None, help="Keep +/- seconds around events/intervals to reduce output size")
    ps.add_argument("--background-stride", dest="background_stride", type=float, default=None, help="Sample background negatives every N seconds to reduce output size")
    ps.set_defaults(func=cmd_standardize)

    pt = sub.add_parser("train", help="Train with LOSO and save metrics/plots")
    pt.add_argument("--data", required=True, help="Processed CSV path")
    pt.add_argument("--out", required=True, help="Output directory for run artifacts")
    pt.add_argument("--force-fallback", action="store_true", help="Force CompactFeatures+LogReg instead of MiniRocket")
    pt.add_argument("--no-plots", action="store_true", help="Disable plot saving")
    pt.add_argument("--external-data", dest="external_data", default=None, help="Optional external processed CSV for holdout eval")
    pt.add_argument("--limit-subjects", dest="limit_subjects", type=int, default=None, help="Limit number of subjects for quick runs")
    pt.add_argument("--limit-seconds", dest="limit_seconds", type=float, default=None, help="Limit total seconds for quick runs")
    pt.add_argument("--allow-degenerate", action="store_true", help="Allow training to proceed if preflight fails")
    pt.add_argument("--include-heur-in-metrics", action="store_true", help="Include heuristic labels in reported metrics (not recommended)")
    pt.add_argument("--online", action="store_true", help="Use online (batched) training to reduce memory")
    pt.add_argument("--online-epochs", type=int, default=1, help="Number of passes over subjects in online mode")
    pt.add_argument("--class-balanced", action="store_true", help="Apply class balancing per subject in online mode")
    add_common(pt)
    pt.set_defaults(func=cmd_train)

    # run_all subcommand: standardize, train, eval across all datasets
    pra = sub.add_parser("run_all", help="Run standardize→train→eval for all datasets with a single command")
    pra.add_argument("--raw-root", default="data/raw", help="Root folder containing dataset raw dirs")
    pra.add_argument("--processed-root", default="data/processed", help="Output folder for processed CSVs")
    pra.add_argument("--runs-root", default="runs", help="Output folder for runs")
    pra.add_argument("--force-fallback", action="store_true")
    pra.add_argument("--no-plots", action="store_true")
    pra.add_argument("--fs", type=float, default=4.0)
    pra.add_argument("--win", type=int, default=30)
    pra.add_argument("--stride", type=int, default=10)
    pra.add_argument("--event-radius", dest="event_radius", type=float, default=None)
    pra.add_argument("--allow-heuristic-labels", action="store_true")
    pra.add_argument("--include-heur-in-metrics", action="store_true")
    pra.add_argument("--allow-degenerate", action="store_true")
    pra.add_argument("--batch-size", type=int, default=None, help="Process subjects in batches to reduce memory")
    pra.add_argument("--resume-batch", type=int, default=0, help="Start batch index (for resuming)")
    pra.add_argument("--retain-neighborhood", type=float, default=None, help="Keep +/- seconds around events/intervals to reduce file size")
    pra.add_argument("--background-stride", type=float, default=None, help="Sample background negatives every N seconds")
    pra.set_defaults(func=cmd_run_all)

    return p


def cmd_run_all(ns: argparse.Namespace) -> None:
    set_global_determinism(RNG_SEED)
    # Aggressively cap threads to avoid OS kills; user can override env exports if desired
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
    os.environ.setdefault("OMP_DYNAMIC", "TRUE")
    try:
        import numba
        numba.set_num_threads(4)  # type: ignore[attr-defined]
    except Exception:
        pass
    raw_root = Path(ns.raw_root)
    processed_root = Path(ns.processed_root)
    runs_root = Path(ns.runs_root)
    processed_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("wesad", raw_root / "wesad", processed_root / "wesad.csv", runs_root / "wesad_exp1"),
        ("physionet_stress", raw_root / "physionet_stress", processed_root / "physionet_stress.csv", runs_root / "physionet_exp1"),
        ("can_stress", raw_root / "can_stress", processed_root / "can_stress.csv", runs_root / "can_exp1"),
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for name, raw_dir, out_csv, out_run in datasets:
        print(f"=== {name}: standardize ===")
        # Batch standardization: split subjects into batches and append
        if ns.batch_size and ns.batch_size > 0:
            # Discover subjects once
            from .core import detect_subject_folders
            detected = detect_subject_folders(name, Path(raw_dir))
            total = len(detected)
            batch_size = int(ns.batch_size)
            start_batch = int(ns.resume_batch or 0)
            num_batches = (total + batch_size - 1) // batch_size
            for bi in range(start_batch, num_batches):
                offset = bi * batch_size
                print(f"Batch {bi+1}/{num_batches} (subjects {offset}..{min(offset+batch_size, total)-1})")
                standardize_dataset(
                    dataset=name,
                    raw_root=str(raw_dir),
                    out_csv=str(out_csv),
                    fs=float(ns.fs),
                    allow_heur=bool(ns.allow_heuristic_labels),
                    event_radius_s=ns.event_radius,
                    limit_subjects=batch_size,
                    subject_offset=offset,
                    append=True,
                    retain_neighborhood_s=ns.retain_neighborhood,
                    background_stride_s=ns.background_stride,
                )
        else:
            standardize_dataset(
                dataset=name,
                raw_root=str(raw_dir),
                out_csv=str(out_csv),
                fs=float(ns.fs),
                allow_heur=bool(ns.allow_heuristic_labels),
                event_radius_s=ns.event_radius,
                retain_neighborhood_s=ns.retain_neighborhood,
                background_stride_s=ns.background_stride,
            )
        # Check prevalence and auto-rescue with heuristic expansion if no positives
        try:
            df_prev = pd.read_csv(out_csv, usecols=["label", "label_source"])  # type: ignore[arg-type]
            pos = int(df_prev["label"].sum())
            heur_pos = int(((df_prev["label"] == 1) & (df_prev["label_source"] == "heuristic")).sum())
        except Exception:
            pos, heur_pos = 0, 0
        if pos == 0 and not bool(ns.allow_heuristic_labels):
            print(f"No positives found for {name}. Retrying standardize with --allow-heuristic-labels and event expansion (60s).")
            standardize_dataset(
                dataset=name,
                raw_root=str(raw_dir),
                out_csv=str(out_csv),
                fs=float(ns.fs),
                allow_heur=True,
                event_radius_s=60.0,
                append=False,
                retain_neighborhood_s=ns.retain_neighborhood,
                background_stride_s=ns.background_stride,
            )
        print(f"=== {name}: train ===")
        df = _load_processed(out_csv, argparse.Namespace(subject_col=None, time_col=None, label_col=None, sensor_cols=None))
        sensors = SENSOR_COLUMNS
        ok, report = preflight_viability(df, win_s=int(ns.win), stride_s=int(ns.stride), sensors=sensors, exclude_heuristic_from_metrics=not bool(ns.include_heur_in_metrics))
        if not ok and not bool(ns.allow_degenerate):
            print(f"Preflight failed for {name}, skipping training. Report: {report}")
            continue
        m = train_eval(
            df=df,
            out_dir=out_run,
            win_s=int(ns.win),
            stride_s=int(ns.stride),
            prefer_minirocket=not bool(ns.force_fallback),
            sensors=sensors,
            minimal_plots=not bool(ns.no_plots),
            exclude_heuristic_from_metrics=not bool(ns.include_heur_in_metrics),
        )
        summary[name] = m
        print(f"=== {name}: eval ===")
        # eval uses same processed CSV by default
        import pickle
        with open(out_run / "model.pkl", "rb") as f:
            model = pickle.load(f)
        wins = list(iter_windows(df, win_s=int(ns.win), stride_s=int(ns.stride), sensors=sensors))
        y_true = np.array([w.y for w in wins], dtype=int)
        if hasattr(model, "predict_proba"):
            if model.__class__.__name__ == "CompactFeaturesLogReg":
                y_prob = model.predict_proba(wins)[:, 1]
            else:
                Xn = np.stack([w.X for w in wins], axis=0)
                y_prob = model.predict_proba(Xn)[:, 1]
        else:
            y_prob = np.zeros_like(y_true, dtype=float)
        from .core import compute_metrics
        me = compute_metrics(y_true, y_prob)
        pd.DataFrame([me]).to_csv(out_run / "metrics_eval.csv", index=False)
        try:
            import gc
            gc.collect()
        except Exception:
            pass
    print("=== Summary ===")
    print(json.dumps(summary, indent=2))

    pe = sub.add_parser("eval", help="Evaluate a saved checkpoint on a processed CSV")
    pe.add_argument("--data", required=True, help="Processed CSV path")
    pe.add_argument("--ckpt", required=True, help="Path to model.pkl")
    pe.add_argument("--out", default=None, help="Output directory for metrics (defaults to ckpt dir)")
    add_common(pe)
    pe.set_defaults(func=cmd_eval)

    psr = sub.add_parser("stream", help="Stream risk scores from a (growing) CSV")
    psr.add_argument("--data", required=True, help="Processed CSV path")
    psr.add_argument("--follow", action="store_true", help="Follow file for appended rows")
    psr.add_argument("--force-fallback", action="store_true", help="Force CompactFeatures+LogReg instead of MiniRocket")
    add_common(psr)
    psr.set_defaults(func=cmd_stream)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    print("Current time: " + str(time()))
    set_global_determinism(RNG_SEED)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as e:
        warnings.warn(str(e))
        raise


if __name__ == "__main__":
    main()


