"""
Core module for a two-file, CPU-fast, deterministic pipeline for SUD binary
risk detection with early-warning.

This module provides:
- Data discovery and standardization into a tidy CSV unified schema
- Windowing utilities
- Feature extractors and models (MiniRocket preferred; CompactFeatures fallback)
- Metrics including AUPRC/AUROC/F1@opt and TTD@80% recall (simplified)
- LOSO splitting and a compact train/eval routine
- A minimal streaming helper

Hard constraints:
- Only this file and src/cli.py as source files
- Deterministic seeds, lightweight dependencies, docstrings and type hints

Note: MiniRocket usage is optional and will automatically fall back to a
compact statistical feature baseline if sktime is unavailable.
"""

from __future__ import annotations

import json
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from sklearn import metrics as skmetrics
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import time


# -----------------------------
# Determinism & Types
# -----------------------------

RNG_SEED: int = 1337


class Window(NamedTuple):
    """Container for a single window.

    subject: subject identifier
    t0: window start time in seconds
    X: array of shape (num_channels, num_timepoints)
    y: integer label (0/1)
    """

    subject: str
    t0: float
    X: NDArray[np.floating]
    y: int


SENSOR_COLUMNS: List[str] = [
    "ACC_X",
    "ACC_Y",
    "ACC_Z",
    "BVP",
    "EDA",
    "TEMP",
]


def set_global_determinism(seed: int = RNG_SEED) -> None:
    """Set seeds and environment for deterministic behavior where possible."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    # Reduce numerical library threads to control CPU/memory pressure on MacBook
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    try:
        import numpy as _np  # noqa: F401
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)


# -----------------------------
# IO & Standardization
# -----------------------------

def detect_subject_folders(dataset: str, raw_root: Path) -> List[Path]:
    """Detect subject session folders for a dataset.

    Supports layouts described in PRD §3 for:
    - can_stress
    - physionet_stress
    - wesad

    The function is permissive and uses simple heuristics to find folders
    containing E4-like modality CSVs.
    """

    dataset = dataset.lower()
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(f"Raw root not found: {root}")

    candidate_dirs: List[Path] = []

    if dataset == "wesad":
        # Expected: data/raw/wesad/S<id>_E4_Data/{ACC.csv,BVP.csv,EDA.csv,HR.csv,IBI.csv,TEMP.csv,tags.csv,info.txt}
        for p in root.glob("S*_E4_Data"):
            if p.is_dir():
                candidate_dirs.append(p)
        # Also allow nested layouts just in case
        for p in root.glob("**/S*_E4_Data"):
            if p.is_dir() and p not in candidate_dirs:
                candidate_dirs.append(p)

    elif dataset == "physionet_stress":
        # Expected: data/raw/physionet_stress/Data/S<id>/Final/
        for p in root.glob("Data/S*/Final"):
            if p.is_dir():
                candidate_dirs.append(p)
        for p in root.glob("**/Data/S*/Final"):
            if p.is_dir() and p not in candidate_dirs:
                candidate_dirs.append(p)

    elif dataset == "can_stress":
        # Expected: data/raw/can_stress/<SUBJECT_ID>/{ACC.csv,BVP.csv,EDA.csv,HR.csv,IBI.csv,TEMP.csv,tags.csv,info.txt}
        for p in root.iterdir():
            if p.is_dir():
                # A subject dir is one that contains at least ACC.csv or EDA.csv
                if (p / "ACC.csv").exists() or (p / "EDA.csv").exists():
                    candidate_dirs.append(p)
        # Also allow nested directories that contain modality csvs
        for p in root.glob("**/"):
            if p.is_dir():
                if (p / "ACC.csv").exists() or (p / "EDA.csv").exists():
                    if p not in candidate_dirs:
                        candidate_dirs.append(p)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # Deduplicate while preserving order
    seen = set()
    result: List[Path] = []
    for d in candidate_dirs:
        if d not in seen:
            seen.add(d)
            result.append(d)
    if not result:
        warnings.warn(f"No subject folders detected under {root} for dataset={dataset}")
    return result


def _is_e4_csv_layout(path: Path) -> bool:
    """Return True if file appears to be Empatica E4 format (start ts, fs, then rows)."""

    try:
        with path.open("r") as f:
            first = f.readline().strip()
            second = f.readline().strip()
            # Heuristics: both are numbers (timestamp and sampling rate)
            float(first)
            float(second)
            return True
    except Exception:
        return False


def read_modality_csv(path: Path) -> pd.DataFrame:
    """Read modality CSV and coerce to DataFrame with columns ['t', 'val1', ...].

    Supports Empatica E4 format and generic CSVs with an explicit 'timestamp'
    or 't' column.
    """

    if not path.exists():
        raise FileNotFoundError(str(path))

    if _is_e4_csv_layout(path):
        # E4 layout: first line is start timestamp (unix seconds), second is sampling rate,
        # subsequent lines are values (1 or 3 columns depending on modality)
        with path.open("r") as f:
            start_ts = float(f.readline().strip())
            fs = float(f.readline().strip())
        # Load numeric data without headers
        data = pd.read_csv(path, header=None, skiprows=2)
        if data.shape[1] == 1:
            data.columns = ["val1"]
        elif data.shape[1] == 3:
            data.columns = ["val1", "val2", "val3"]
        else:
            # Fallback: name generically
            data.columns = [f"val{i+1}" for i in range(data.shape[1])]
        n = len(data)
        # Use absolute UNIX seconds for alignment with tags
        t = start_ts + np.arange(n, dtype=float) / fs
        df = pd.DataFrame({"t": t})
        for c in data.columns:
            df[c] = data[c].astype(float)
        return df

    # Generic CSV: try using explicit timestamps
    df = pd.read_csv(path)
    cols = [c.lower() for c in df.columns]
    if "t" in cols:
        # Normalize to 't'
        if "t" not in df.columns:
            # If different case
            tcol = df.columns[cols.index("t")]
        else:
            tcol = "t"
        t = df[tcol].astype(float).to_numpy()
        value_cols = [c for c in df.columns if c != tcol]
        out = pd.DataFrame({"t": t})
        if not value_cols:
            out["val1"] = 0.0
        else:
            for i, c in enumerate(value_cols):
                out[f"val{i+1}"] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return out
    if "timestamp" in cols:
        tcol = df.columns[cols.index("timestamp")]
        t = pd.to_numeric(df[tcol], errors="coerce").astype(float).to_numpy()
        value_cols = [c for c in df.columns if c != tcol]
        out = pd.DataFrame({"t": t})
        if not value_cols:
            out["val1"] = 0.0
        else:
            for i, c in enumerate(value_cols):
                out[f"val{i+1}"] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return out

    # Last resort: treat as raw numeric matrix without header (1, 3, or N columns)
    values = pd.read_csv(path, header=None)
    ncols = values.shape[1]
    if ncols == 1:
        values.columns = ["val1"]
    elif ncols == 3:
        values.columns = ["val1", "val2", "val3"]
    else:
        values.columns = [f"val{i+1}" for i in range(ncols)]
    out = pd.DataFrame({"t": np.arange(len(values), dtype=float)})
    for c in values.columns:
        out[c] = pd.to_numeric(values[c], errors="coerce").astype(float)
    return out


def read_tags_csv(path: Path) -> List[Tuple[float, float]]:
    """Read tag intervals from tags.csv.

    Returns a list of (start, end) intervals in seconds relative to session
    start. If only event instants are present, returns empty (unless later
    converted into heuristic intervals).
    """

    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        cols = [c.lower() for c in df.columns]
        if {"start", "end"}.issubset(set(cols)):
            scol = df.columns[cols.index("start")]
            ecol = df.columns[cols.index("end")]
            starts = pd.to_numeric(df[scol], errors="coerce").astype(float).to_numpy()
            ends = pd.to_numeric(df[ecol], errors="coerce").astype(float).to_numpy()
            return [(float(s), float(e)) for s, e in zip(starts, ends) if np.isfinite(s) and np.isfinite(e) and e >= s]
        # Empatica one-column tags with UNIX times; convert to seconds from start later if needed
        if len(df.columns) == 1:
            vals = pd.to_numeric(df.iloc[:, 0], errors="coerce").astype(float).to_numpy()
            if len(vals) == 0:
                return []
            # Return as absolute event times (UNIX seconds)
            return [(float(v), float(v)) for v in vals if np.isfinite(v)]
    except Exception:
        warnings.warn(f"Failed to read tags from {path}")
    return []


def _rename_modality_columns(modality_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Rename generic val-columns to unified sensor column names for each modality."""

    m = modality_name.upper()
    out = pd.DataFrame({"t": df["t"].astype(float)})
    if m == "ACC":
        out["ACC_X"] = df.get("val1", np.nan)
        out["ACC_Y"] = df.get("val2", np.nan)
        out["ACC_Z"] = df.get("val3", np.nan)
    elif m == "BVP":
        out["BVP"] = df.get("val1", np.nan)
    elif m == "EDA":
        out["EDA"] = df.get("val1", np.nan)
    elif m == "TEMP":
        out["TEMP"] = df.get("val1", np.nan)
    else:
        # Unknown modality; ignore
        pass
    return out


def merge_modalities(mods: Dict[str, pd.DataFrame], fs: float) -> pd.DataFrame:
    """Merge modalities by resampling to fs Hz on a unified time grid and aligning by 't'.

    - Inputs are modality DataFrames with columns ['t', 'val1', ...]
    - Returns DataFrame with columns ['t'] + SENSOR_COLUMNS
    """

    if not mods:
        raise ValueError("No modalities to merge")

    # Determine overlap time span across modalities using absolute timestamps
    t_starts: List[float] = []
    t_ends: List[float] = []
    for df in mods.values():
        if len(df) > 0:
            t_starts.append(float(df["t"].min()))
            t_ends.append(float(df["t"].max()))
    if not t_starts or not t_ends:
        raise ValueError("Invalid time range in modalities")

    t_min_overlap = max(t_starts)
    t_max_overlap = min(t_ends)

    if not (np.isfinite(t_min_overlap) and np.isfinite(t_max_overlap)):
        raise ValueError("Invalid time range in modalities")

    # If no overlap, fall back to the shortest modality span to avoid huge grids
    if t_max_overlap <= t_min_overlap:
        durations = [(float(df["t"].max()) - float(df["t"].min()), name) for name, df in mods.items() if len(df) > 0]
        durations.sort()
        if not durations:
            raise ValueError("Invalid time range in modalities")
        shortest_name = durations[0][1]
        df_short = mods[shortest_name]
        t_min_overlap = float(df_short["t"].min())
        t_max_overlap = float(df_short["t"].max())

    # Unified grid on the overlap [t_min_overlap, t_max_overlap]
    step = 1.0 / float(fs)
    t_grid = np.arange(t_min_overlap, t_max_overlap + 1e-9, step, dtype=float)
    merged = pd.DataFrame({"t": t_grid})

    for name, df in mods.items():
        df_named = _rename_modality_columns(name, df)
        t_src = df_named["t"].to_numpy(dtype=float)
        for col in [c for c in df_named.columns if c != "t"]:
            v = df_named[col].to_numpy(dtype=float)
            mask = np.isfinite(t_src) & np.isfinite(v)
            if mask.sum() < 2:
                merged[col] = np.full_like(t_grid, np.nan, dtype=float)
                continue
            t_valid = t_src[mask]
            v_valid = v[mask]
            # Bound the interpolation to the source range; use endpoint values for extrapolation
            v_interp = np.interp(t_grid, t_valid, v_valid, left=v_valid[0], right=v_valid[-1])
            merged[col] = v_interp

    # Ensure all columns present
    for sc in SENSOR_COLUMNS:
        if sc not in merged.columns:
            merged[sc] = np.nan

    return merged


def labels_from_intervals(t: NDArray[np.floating], intervals: List[Tuple[float, float]]) -> NDArray[np.int_]:
    """Create per-sample labels where any interval marks label=1 when t within [start, end]."""

    y = np.zeros_like(t, dtype=int)
    for s, e in intervals:
        if e < s:
            continue
        mask = (t >= float(s)) & (t <= float(e))
        y[mask] = 1
    return y


def _find_first_existing(base: Path, candidates: List[str]) -> Optional[Path]:
    for c in candidates:
        p = base / c
        if p.exists():
            return p
    return None


def standardize_dataset(
    dataset: str,
    raw_root: str | Path,
    out_csv: str | Path,
    fs: float = 4.0,
    allow_heur: bool = False,
    limit_subjects: Optional[int] = None,
    limit_seconds: Optional[float] = None,
    event_radius_s: Optional[float] = None,
    subject_offset: Optional[int] = None,
    append: bool = False,
    retain_neighborhood_s: Optional[float] = None,
    background_stride_s: Optional[float] = None,
) -> None:
    """Standardize raw dataset directories into a single tidy CSV.

    Output schema columns: subject_id, t, label, ACC_X, ACC_Y, ACC_Z, BVP, EDA, TEMP, label_source
    """

    set_global_determinism(RNG_SEED)
    raw_root_path = Path(raw_root)
    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Detect and order subjects deterministically
    detected = detect_subject_folders(dataset, raw_root_path)
    pairs: List[Tuple[str, Path]] = []
    for d in detected:
        sid = d.parent.name if dataset == "physionet_stress" else d.name
        pairs.append((sid, d))
    pairs.sort(key=lambda x: str(x[0]))
    start = int(subject_offset or 0)
    end = start + int(limit_subjects) if (limit_subjects is not None and limit_subjects > 0) else None
    pairs = pairs[start:end]

    # Prepare output file (truncate)
    first_write = True
    if append and out_csv_path.exists():
        first_write = False
    elif (not append) and out_csv_path.exists():
        try:
            out_csv_path.unlink()
        except Exception:
            pass

    for subject_id, subj_dir in tqdm(pairs, desc=f"Standardizing {dataset}", unit="subject"):

        # Locate modality files under this subject directory
        acc_path = _find_first_existing(subj_dir, ["ACC.csv", "acc.csv"])
        bvp_path = _find_first_existing(subj_dir, ["BVP.csv", "bvp.csv"])
        eda_path = _find_first_existing(subj_dir, ["EDA.csv", "eda.csv"])
        temp_path = _find_first_existing(subj_dir, ["TEMP.csv", "temp.csv", "Temperature.csv"])
        tags_path = _find_first_existing(subj_dir, ["tags.csv", "TAGS.csv"]) or _find_first_existing(
            subj_dir.parent if dataset == "physionet_stress" else subj_dir, ["tags.csv"]
        )

        mods: Dict[str, pd.DataFrame] = {}
        if acc_path is not None:
            mods["ACC"] = read_modality_csv(acc_path)
        if bvp_path is not None:
            mods["BVP"] = read_modality_csv(bvp_path)
        if eda_path is not None:
            mods["EDA"] = read_modality_csv(eda_path)
        if temp_path is not None:
            mods["TEMP"] = read_modality_csv(temp_path)

        if not mods:
            warnings.warn(f"Skipping subject {subject_id}: no modalities found")
            continue

        merged = merge_modalities(mods, fs=fs)
        if limit_seconds is not None and limit_seconds > 0:
            merged = merged[merged["t"] <= float(limit_seconds)].reset_index(drop=True)

        # Labels from tags if available
        label_source = np.array(["gold"] * len(merged), dtype=object)
        intervals = read_tags_csv(tags_path) if tags_path else []
        y = np.zeros(len(merged), dtype=int)
        t_arr = merged["t"].to_numpy(dtype=float)
        if intervals:
            # Split intervals into genuine (duration>0) vs events (duration==0)
            gold_intervals: List[Tuple[float, float]] = [(s, e) for (s, e) in intervals if e > s]
            event_points: List[float] = [s for (s, e) in intervals if e == s]
            # If only events present and heuristics not allowed, pair events into intervals (protocol-like)
            if not gold_intervals and event_points and not allow_heur:
                if len(event_points) >= 2:
                    paired = list(zip(event_points[0::2], event_points[1::2]))
                    gold_intervals = [(float(a), float(b)) for (a, b) in paired if b >= a]
            y_gold = labels_from_intervals(t_arr, gold_intervals) if gold_intervals else np.zeros_like(t_arr, dtype=int)
            y_heur = np.zeros_like(t_arr, dtype=int)
            if allow_heur and event_points and event_radius_s and event_radius_s > 0:
                exp_intervals = [(float(s - event_radius_s), float(s + event_radius_s)) for s in event_points]
                y_heur = labels_from_intervals(t_arr, exp_intervals)
            y = np.maximum(y_gold, y_heur)
            # Mark heuristic only where positive came from expanded events exclusively
            label_source = np.where((y == 1) & (y_gold == 0) & (y_heur == 1), "heuristic", label_source)
        elif allow_heur:
            # Heuristic: mark top 10% EDA as positive; not for reported results
            eda = merged["EDA"].to_numpy()
            if np.isfinite(eda).any():
                thresh = np.nanpercentile(eda, 90.0)
                y = (eda >= thresh).astype(int)
                label_source[:] = "heuristic"
        else:
            y[:] = 0

        # Optional neighborhood retention around events/intervals to bound dataset size
        keep_mask = np.ones(len(merged), dtype=bool)
        if retain_neighborhood_s is not None and retain_neighborhood_s > 0:
            neigh = np.zeros(len(merged), dtype=bool)
            # Gold intervals expanded by retain_neighborhood_s on both sides
            gold_intervals_all: List[Tuple[float, float]] = []
            if intervals:
                gold_intervals_all = [(s, e) for (s, e) in intervals if e > s]
            if gold_intervals_all:
                exp_gold = [(s - retain_neighborhood_s, e + retain_neighborhood_s) for (s, e) in gold_intervals_all]
                neigh |= labels_from_intervals(t_arr, exp_gold).astype(bool)
            # Event points expanded by retain_neighborhood_s
            event_points_all: List[float] = [s for (s, e) in intervals if e == s] if intervals else []
            if event_points_all:
                exp_events = [(float(s - retain_neighborhood_s), float(s + retain_neighborhood_s)) for s in event_points_all]
                neigh |= labels_from_intervals(t_arr, exp_events).astype(bool)
            keep_mask &= neigh
        # Periodic background sampling to include negatives deterministically
        if background_stride_s is not None and background_stride_s > 0:
            k = max(1, int(round(background_stride_s * fs)))
            idx = np.arange(len(merged))
            background_mask = (idx % k) == 0
            keep_mask |= background_mask

        df_subj = pd.DataFrame({"subject_id": subject_id, "t": merged["t"].astype(float), "label": y})
        for sc in SENSOR_COLUMNS:
            df_subj[sc] = merged[sc].astype(float)
        df_subj["label_source"] = label_source
        if keep_mask is not None:
            df_subj = df_subj.loc[keep_mask].reset_index(drop=True)
        # Sort per subject by time for determinism
        df_subj = df_subj.sort_values(["t"], kind="mergesort").reset_index(drop=True)
        # Stream-append to CSV to avoid high memory usage
        df_subj.to_csv(out_csv_path, index=False, mode="w" if first_write else "a", header=first_write)
        first_write = False

    if first_write:
        # Nothing was written
        raise RuntimeError("No data standardized; please check raw paths and dataset selection.")

    # Quick prevalence summary (helps catch all-zero label issues early)
    try:
        df_out = pd.read_csv(out_csv_path, usecols=["subject_id", "label", "label_source"])
        total = int(len(df_out))
        pos = int(df_out["label"].sum())
        heur_pos = int(((df_out["label"] == 1) & (df_out["label_source"] == "heuristic")).sum())
        print(f"Standardize summary: N={total}, positives={pos} (heuristic={heur_pos})")
    except Exception:
        pass


# -----------------------------
# Preflight viability checks
# -----------------------------


def preflight_viability(
    df: pd.DataFrame,
    win_s: int,
    stride_s: int,
    sensors: List[str],
    exclude_heuristic_from_metrics: bool = True,
) -> Tuple[bool, Dict[str, object]]:
    """Assess label/window viability quickly before training.

    Returns (ok, report). Report includes per-subject positives, windows, and LOSO fold class checks.
    """

    report: Dict[str, object] = {}
    # Basic label prevalence
    df_chk = df.copy()
    if "label_source" not in df_chk.columns:
        df_chk["label_source"] = "gold"
    if exclude_heuristic_from_metrics:
        df_chk = df_chk[~((df_chk["label"] == 1) & (df_chk["label_source"] == "heuristic"))].copy()
    prev_by_subj = (
        df_chk.groupby("subject_id")["label"].agg(["sum", "count"]).rename(columns={"sum": "pos", "count": "N"})
    )
    report["prevalence_by_subject"] = prev_by_subj.reset_index().to_dict(orient="list")

    # Window viability per subject
    has_any_windows = False
    loso_ok = True
    loso_details: List[Dict[str, object]] = []
    subs = list(dict.fromkeys(df_chk["subject_id"].astype(str).tolist()))
    for s in subs:
        df_s = df_chk[df_chk["subject_id"].astype(str) == s]
        wins = list(iter_windows(df_s, win_s=win_s, stride_s=stride_s, sensors=sensors))
        has_any_windows = has_any_windows or (len(wins) > 0)
        y_s = np.array([w.y for w in wins], dtype=int) if len(wins) else np.array([], dtype=int)
        loso_details.append({"subject": s, "num_windows": len(wins), "classes": sorted(np.unique(y_s).tolist()) if len(y_s) else []})
    report["loso_details"] = loso_details
    # LOSO viability: for each left-out subject, training must have at least one positive and one negative window
    for i, s in enumerate(subs):
        train_df = df_chk[df_chk["subject_id"].astype(str) != s]
        wins_tr = list(iter_windows(train_df, win_s=win_s, stride_s=stride_s, sensors=sensors))
        y_tr = np.array([w.y for w in wins_tr], dtype=int)
        if y_tr.size == 0 or len(np.unique(y_tr)) < 2:
            loso_ok = False
            break
    ok = has_any_windows and loso_ok and (prev_by_subj["pos"].sum() > 0)
    report["ok"] = ok
    report["has_any_windows"] = has_any_windows
    report["loso_ok"] = loso_ok
    report["total_positives"] = int(prev_by_subj["pos"].sum())
    return ok, report


# -----------------------------
# Windowing
# -----------------------------

def iter_windows(
    df: pd.DataFrame,
    win_s: int = 30,
    stride_s: int = 10,
    sensors: Optional[List[str]] = None,
) -> Iterator[Window]:
    """Yield windows using any-positive labeling policy.

    The input DataFrame must contain: subject_id, t, label and sensor columns.
    """

    if sensors is None:
        sensors = SENSOR_COLUMNS

    def _resample_to_fixed_length(
        t_segment: NDArray[np.floating],
        S_segment: NDArray[np.floating],
        t0: float,
        win_s_local: float,
        fs_target: float = 4.0,
    ) -> NDArray[np.floating]:
        """Resample a (C, N) segment onto a fixed-length grid of L samples at 4 Hz.

        Uses linear interpolation per-channel, with edge values extended to cover the window.
        """
        L = int(round(fs_target * float(win_s_local)))
        if L <= 1:
            L = 2
        t_grid = np.linspace(t0, t0 + float(win_s_local), num=L, endpoint=False, dtype=float)
        C, N = S_segment.shape
        X_fixed = np.zeros((C, L), dtype=float)
        if N < 1 or not np.isfinite(t_segment).any():
            return X_fixed
        # Ensure strictly increasing time for interp
        order = np.argsort(t_segment)
        t_src = np.asarray(t_segment, dtype=float)[order]
        t_src = t_src[np.isfinite(t_src)]
        if t_src.size == 0:
            return X_fixed
        for ci in range(C):
            v = np.asarray(S_segment[ci], dtype=float)[order]
            v = np.where(np.isfinite(v), v, np.nan)
            # If all NaN, leave zeros
            if not np.isfinite(v).any():
                continue
            # Simple forward-fill/backfill of NaNs in source
            v_ff = pd.Series(v).ffill().bfill().to_numpy()
            left = float(v_ff[0])
            right = float(v_ff[-1])
            # Interpolate with clamped edges
            X_fixed[ci] = np.interp(t_grid, t_src, v_ff[: t_src.shape[0]], left=left, right=right)
        return X_fixed

    for subject_id, df_sub in df.groupby("subject_id", sort=False):
        t = df_sub["t"].to_numpy(dtype=float)
        y = df_sub["label"].to_numpy(dtype=int)
        # Determine sampling frequency from time diffs (avoid division by zero)
        if len(t) < 2:
            continue
        dt = np.diff(t)
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt) == 0:
            continue
        fs_est = float(np.median(dt))
        step = float(np.median(np.diff(t)))
        if step <= 0:
            step = 0.25  # assume 4 Hz

        w = float(win_s)
        s = float(stride_s)
        start_t = float(t[0])
        end_t = float(t[-1])
        cur = start_t
        # Preload sensor matrix
        S = df_sub[sensors].to_numpy(dtype=float)
        while cur + w <= end_t + 1e-9:
            # Slice indices for current window
            mask = (t >= cur) & (t < cur + w)
            if not mask.any():
                cur += s
                continue
            t_seg = t[mask]
            S_seg = S[mask].T  # (C, N)
            Xw = _resample_to_fixed_length(t_seg, S_seg, t0=float(cur), win_s_local=w, fs_target=4.0)
            yw = int(y[mask].max())
            yield Window(subject=str(subject_id), t0=float(cur), X=Xw, y=yw)
            cur += s


def build_windows_by_subject(
    df: pd.DataFrame,
    win_s: int,
    stride_s: int,
    sensors: Optional[List[str]] = None,
) -> Dict[str, List[Window]]:
    """Precompute windows per subject with a progress bar to avoid recomputing per LOSO fold."""
    print("Building windows by subject")
    if sensors is None:
        sensors = SENSOR_COLUMNS
    out: Dict[str, List[Window]] = {}
    subjects = list(dict.fromkeys(df["subject_id"].astype(str).tolist()))
    print(f"Subjects: {len(subjects)}; building windows...")
    for sid in tqdm(subjects, desc="Collecting windows", unit="subject", dynamic_ncols=True):
        sub = df[df["subject_id"].astype(str) == sid]
        out[sid] = list(iter_windows(sub, win_s=win_s, stride_s=stride_s, sensors=sensors))
    return out


# -----------------------------
# Features & Models
# -----------------------------


class CompactFeatures:
    """Compact per-channel features: mean, std, min, max, slope, and simple FFT bandpowers.

    Produces a fixed-length feature vector for each window.
    """

    def __init__(self, fs: float = 4.0) -> None:
        self.fs = float(fs)

    def _bandpower(self, x: NDArray[np.floating], f_low: float, f_high: float) -> float:
        if len(x) == 0 or not np.isfinite(x).any():
            return 0.0
        # Zero-mean
        x = np.nan_to_num(x - np.nanmean(x), nan=0.0)
        n = len(x)
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fs)
        fft = np.fft.rfft(x)
        psd = (fft.real ** 2 + fft.imag ** 2) / max(n, 1)
        mask = (freqs >= f_low) & (freqs <= f_high)
        if not mask.any():
            return 0.0
        return float(np.trapz(psd[mask], freqs[mask]))

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        """Transform a window (C, T) into a feature vector.

        Features per channel: mean, std, min, max, slope, bp_0_0.5, bp_0.5_1.5
        """

        if X.ndim != 2:
            raise ValueError("X must be 2D (channels, time)")
        channels, _ = X.shape
        feats: List[float] = []
        for ci in range(channels):
            x = X[ci]
            mu = float(np.nanmean(x))
            sd = float(np.nanstd(x))
            mn = float(np.nanmin(x))
            mx = float(np.nanmax(x))
            # slope via linear fit
            t = np.arange(len(x), dtype=float) / self.fs
            if len(t) >= 2 and np.isfinite(x).any():
                A = np.vstack([t, np.ones_like(t)]).T
                try:
                    slope = float(np.linalg.lstsq(A, np.nan_to_num(x, nan=0.0), rcond=None)[0][0])
                except Exception:
                    slope = 0.0
            else:
                slope = 0.0
            bp1 = self._bandpower(x, 0.0, 0.5)
            bp2 = self._bandpower(x, 0.5, 1.5)
            feats.extend([mu, sd, mn, mx, slope, bp1, bp2])
        feat_arr = np.array(feats, dtype=float)
        # Sanitize non-finite and extreme values
        feat_arr = np.nan_to_num(feat_arr, nan=0.0, posinf=1e6, neginf=-1e6)
        feat_arr = np.clip(feat_arr, -1e6, 1e6)
        return feat_arr


class MiniRocketRidge:
    """MiniRocket + RidgeClassifierCV wrapper.

    Will fall back to raising ImportError if sktime is unavailable; callers
    should prefer `choose_model()` to select a viable model automatically.
    """

    def __init__(self) -> None:
        try:
            # Delayed import to avoid hard dependency
            from sktime.transformations.panel.rocket import MiniRocket  # type: ignore
            self._MiniRocket = MiniRocket
        except Exception as e:
            raise ImportError("sktime MiniRocket unavailable") from e
        self._transformer = None
        self._clf: Optional[RidgeClassifierCV] = None
        self._cache_shape: Optional[Tuple[int, int]] = None  # (C, T)

    def _to_sktime_panel(self, X: NDArray[np.floating]) -> pd.DataFrame:
        # X shape: (N, C, T) convert to nested DataFrame with C columns of pd.Series length T
        N, C, T = X.shape
        data = {}
        for c in range(C):
            series_list = [pd.Series(X[i, c, :]) for i in range(N)]
            data[f"dim_{c}"] = pd.Series(series_list)
        return pd.DataFrame(data)

    def fit(self, X: NDArray[np.floating], y: NDArray[np.int_]) -> "MiniRocketRidge":
        from sktime.transformations.panel.rocket import MiniRocket  # type: ignore

        N, C, T = X.shape
        panel = self._to_sktime_panel(X)
        # Cache transformer per (C, T)
        if self._transformer is None or self._cache_shape != (C, T):
            self._transformer = MiniRocket(random_state=RNG_SEED)
            Xt = self._transformer.fit_transform(panel)
            self._cache_shape = (C, T)
        else:
            Xt = self._transformer.transform(panel)
        self._clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 13))
        self._clf.fit(Xt, y)
        return self

    def predict_proba(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        if self._transformer is None or self._clf is None:
            raise RuntimeError("Model not fitted")
        panel = self._to_sktime_panel(X)
        Xt = self._transformer.transform(panel)
        # RidgeClassifierCV doesn't have predict_proba; approximate via decision_function -> sigmoid
        scores = self._clf.decision_function(Xt)
        # Platt scaling approximation
        probs_pos = 1.0 / (1.0 + np.exp(-scores))
        probs = np.vstack([1.0 - probs_pos, probs_pos]).T
        return probs


class CompactFeaturesLogReg:
    """Fallback model using compact features and logistic regression.

    Fast, deterministic, CPU-friendly. Produces predict_proba.
    """

    def __init__(self, fs: float = 4.0) -> None:
        self.fs = float(fs)
        self.feats = CompactFeatures(fs=fs)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            solver="lbfgs",
            penalty="l2",
            C=1.0,
            max_iter=1000,
            random_state=RNG_SEED,
        )

    def _windows_to_features(self, windows: List[Window]) -> NDArray[np.floating]:
        feat_rows: List[NDArray[np.floating]] = []
        for w in windows:
            feat_rows.append(self.feats.transform(w.X))
        return np.vstack(feat_rows)

    def fit(self, X_list: List[Window]) -> "CompactFeaturesLogReg":
        Xf = self._windows_to_features(X_list)
        y = np.array([w.y for w in X_list], dtype=int)
        Xs = self.scaler.fit_transform(Xf)
        self.clf.fit(Xs, y)
        return self

    def predict_proba(self, X_list: List[Window]) -> NDArray[np.floating]:
        Xf = self._windows_to_features(X_list)
        Xs = self.scaler.transform(Xf)
        return self.clf.predict_proba(Xs)

    # Feature-cache friendly APIs for cached training
    def fit_from_features(self, Xf: NDArray[np.floating], y: NDArray[np.int_]) -> "CompactFeaturesLogReg":
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        Xs = self.scaler.fit_transform(Xf)
        self.clf.fit(Xs, y)
        return self

    def predict_proba_from_features(self, Xf: NDArray[np.floating]) -> NDArray[np.floating]:
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        Xs = self.scaler.transform(Xf)
        return self.clf.predict_proba(Xs)
class OnlineCompactFeaturesLogReg:
    """Online (batched) training using CompactFeatures + SGDClassifier (logistic).

    Trains with partial_fit across subject/batch slices to keep memory bounded.
    """

    def __init__(self, fs: float = 4.0) -> None:
        self.fs = float(fs)
        self.feats = CompactFeatures(fs=fs)
        self.scaler = StandardScaler(with_mean=True, with_std=True)
        self.clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            max_iter=1,
            tol=None,
            random_state=RNG_SEED,
        )
        self._initialized = False

    def partial_fit_windows(self, windows: List[Window]) -> None:
        if not windows:
            return
        Xf_rows: List[NDArray[np.floating]] = []
        y_rows: List[int] = []
        for w in windows:
            Xf_rows.append(self.feats.transform(w.X))
            y_rows.append(int(w.y))
        Xf = np.vstack(Xf_rows).astype(np.float32)
        y = np.array(y_rows, dtype=int)
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        # Scale incrementally
        self.scaler.partial_fit(Xf)
        Xs = self.scaler.transform(Xf)
        if not self._initialized:
            self.clf.partial_fit(Xs, y, classes=np.array([0, 1], dtype=int))
            self._initialized = True
        else:
            self.clf.partial_fit(Xs, y)

    def predict_proba_windows(self, windows: List[Window]) -> NDArray[np.floating]:
        if not windows:
            return np.zeros((0, 2), dtype=float)
        Xf_rows: List[NDArray[np.floating]] = []
        for w in windows:
            Xf_rows.append(self.feats.transform(w.X))
        Xf = np.vstack(Xf_rows).astype(np.float32)
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        Xs = self.scaler.transform(Xf)
        scores = self.clf.decision_function(Xs)
        probs_pos = 1.0 / (1.0 + np.exp(-scores))
        return np.vstack([1.0 - probs_pos, probs_pos]).T


    # Feature-cache friendly APIs
    def fit_from_features(self, Xf: NDArray[np.floating], y: NDArray[np.int_]) -> "CompactFeaturesLogReg":
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        Xs = self.scaler.fit_transform(Xf)
        self.clf.fit(Xs, y)
        return self

    def predict_proba_from_features(self, Xf: NDArray[np.floating]) -> NDArray[np.floating]:
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=1e6, neginf=-1e6)
        Xf = np.clip(Xf, -1e6, 1e6)
        Xs = self.scaler.transform(Xf)
        return self.clf.predict_proba(Xs)


def choose_model(prefer_minirocket: bool = True, fs: float = 4.0):
    """Return a model instance, preferring MiniRocket when available."""

    if prefer_minirocket:
        try:
            return MiniRocketRidge()
        except Exception:
            warnings.warn("sktime MiniRocket not available, falling back to CompactFeatures+LogReg")
    return CompactFeaturesLogReg(fs=fs)


# -----------------------------
# Metrics
# -----------------------------


def _f1_at_optimal_threshold(y_true: NDArray[np.int_], y_prob: NDArray[np.floating]) -> Tuple[float, float]:
    thresholds = np.linspace(0.0, 1.0, 101)
    best_f1 = 0.0
    best_th = 0.5
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        f1 = skmetrics.f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_f1, best_th


def compute_metrics(
    y_true: NDArray[np.int_], y_prob: NDArray[np.floating]
) -> Dict[str, float]:
    """Compute primary metrics. AUPRC is primary for skewed data."""

    if y_true.size == 0 or y_prob.size == 0:
        return {"AUPRC": float("nan"), "AUROC": float("nan"), "F1_opt": float("nan"), "F1_opt_threshold": float("nan")}
    try:
        auprc = skmetrics.average_precision_score(y_true, y_prob)
    except Exception:
        auprc = float("nan")
    try:
        auroc = skmetrics.roc_auc_score(y_true, y_prob)
    except Exception:
        auroc = float("nan")
    try:
        f1, th = _f1_at_optimal_threshold(y_true, y_prob)
    except Exception:
        f1, th = float("nan"), float("nan")
    return {"AUPRC": float(auprc), "AUROC": float(auroc), "F1_opt": float(f1), "F1_opt_threshold": float(th)}


def time_to_detection(
    y_true_seq: NDArray[np.int_],
    y_prob_seq: NDArray[np.floating],
    stride_s: float,
    recall_target: float = 0.8,
) -> float:
    """Approximate TTD as earliest time when recall reaches the target given an optimal threshold.

    Returns NaN if not computable (e.g., no positives).
    """

    if y_true_seq.sum() == 0:
        return float("nan")
    # Find threshold delivering target recall
    thresholds = np.linspace(0.0, 1.0, 101)
    best_th = 0.5
    best_diff = 1e9
    for th in thresholds:
        y_pred = (y_prob_seq >= th).astype(int)
        rec = skmetrics.recall_score(y_true_seq, y_pred, zero_division=0)
        diff = abs(rec - recall_target)
        if diff < best_diff:
            best_diff = diff
            best_th = float(th)
    # Earliest detection time for a positive sequence
    y_pred = (y_prob_seq >= best_th).astype(int)
    # Time index (stride-based)
    indices = np.arange(len(y_pred))
    # For each contiguous positive block in ground truth, find first predicted positive
    pos_idx = np.where(y_true_seq == 1)[0]
    if len(pos_idx) == 0:
        return float("nan")
    onset = int(pos_idx[0])
    try:
        det_indices = np.where((indices >= onset) & (y_pred == 1))[0]
        if len(det_indices) == 0:
            return float("nan")
        return float((det_indices[0] - onset) * stride_s)
    except Exception:
        return float("nan")


# -----------------------------
# Training & Evaluation
# -----------------------------


def loso_splits(df: pd.DataFrame) -> Iterable[Tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Yield (train_idx, test_idx) arrays for Leave-One-Subject-Out splits."""

    subj = df["subject_id"].astype(str).to_numpy()
    unique_subjects = list(dict.fromkeys(subj))  # stable unique
    indices = np.arange(len(df))
    for s in unique_subjects:
        test_mask = subj == s
        train_mask = ~test_mask
        yield indices[train_mask], indices[test_mask]


def _collect_windows(
    df: pd.DataFrame, indices: NDArray[np.int_], win_s: int, stride_s: int, sensors: List[str]
) -> Tuple[List[Window], List[bool]]:
    # Slice by indices then regroup by subject for deterministic windowing
    sub = df.iloc[indices].copy()
    # Preserve time order
    sub = sub.sort_values(["subject_id", "t"], kind="mergesort")
    # Ensure label_source exists
    if "label_source" not in sub.columns:
        sub["label_source"] = "gold"
    windows: List[Window] = []
    heur_flags: List[bool] = []
    for subject_id, df_sub in sub.groupby("subject_id", sort=False):
        t = df_sub["t"].to_numpy(dtype=float)
        y = df_sub["label"].to_numpy(dtype=int)
        src = df_sub["label_source"].astype(str).to_numpy()
        if len(t) < 2:
            continue
        dt = np.diff(t)
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt) == 0:
            continue
        w = float(win_s)
        s = float(stride_s)
        start_t = float(t[0])
        end_t = float(t[-1])
        cur = start_t
        S = df_sub[sensors].to_numpy(dtype=float)
        while cur + w <= end_t + 1e-9:
            mask = (t >= cur) & (t < cur + w)
            if not mask.any():
                cur += s
                continue
            Xw = S[mask].T
            yw = int(y[mask].max())
            windows.append(Window(subject=str(subject_id), t0=float(cur), X=Xw, y=yw))
            # Mark window heuristic if any positive comes from heuristic source
            heur_pos = bool(((y[mask] == 1) & (src[mask] == "heuristic")).any())
            heur_flags.append(heur_pos)
            cur += s
    return windows, heur_flags


def train_eval(
    df: pd.DataFrame,
    out_dir: Path,
    win_s: int = 30,
    stride_s: int = 10,
    prefer_minirocket: bool = True,
    sensors: Optional[List[str]] = None,
    minimal_plots: bool = True,
    external_df: Optional[pd.DataFrame] = None,
    exclude_heuristic_from_metrics: bool = True,
    online: bool = False,
    online_epochs: int = 1,
    online_class_balanced: bool = False,
) -> Dict[str, float]:
    """Run LOSO training/evaluation and write minimal outputs.

    Saves:
    - metrics.csv with averaged metrics
    - pr_curve.png and latency.png (if minimal_plots)
    - model.pkl (last fold model)
    """

    set_global_determinism(RNG_SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sensors is None:
        sensors = SENSOR_COLUMNS

    # Aggregate probabilities across folds
    all_true: List[int] = []
    all_prob: List[float] = []
    all_heur: List[bool] = []
    latency_accum_ms: List[float] = []

    # Subjects and (optional) window cache
    subjects = list(dict.fromkeys(df["subject_id"].astype(str).tolist()))
    windows_by_subj: Dict[str, List[Window]] = {}
    if not online:
        print(f"Subjects: {len(subjects)}; building windows...")
        windows_by_subj = build_windows_by_subject(df, win_s=win_s, stride_s=stride_s, sensors=sensors)
        total_windows = sum(len(ws) for ws in windows_by_subj.values())
        print(f"Total windows: {total_windows} (win={win_s}s, stride={stride_s}s)")

    model = choose_model(prefer_minirocket=prefer_minirocket) if not online else OnlineCompactFeaturesLogReg()

    folds_subjects = subjects
    pbar = tqdm(enumerate(folds_subjects), total=len(folds_subjects), desc="LOSO folds", unit="fold", dynamic_ncols=True)
    last_model_obj = None
    # Build feature cache if using compact model (non-online)
    feature_cache: Dict[Tuple[str, float], NDArray[np.floating]] = {}
    y_cache: Dict[Tuple[str, float], int] = {}
    if (not online) and isinstance(model, CompactFeaturesLogReg):
        feats_extractor = model.feats
        print("Computing feature cache...")
        for sid, ws in tqdm(windows_by_subj.items(), desc="Features", unit="subj", dynamic_ncols=True):
            for w in ws:
                key = (w.subject, float(w.t0))
                if key in feature_cache:
                    continue
                feature_cache[key] = feats_extractor.transform(w.X)
                y_cache[key] = int(w.y)
    for fi, test_sid in pbar:
        # Collect windows for test; build train windows only if not online
        if online:
            test_df = df[df["subject_id"].astype(str) == test_sid]
            test_windows = list(iter_windows(test_df, win_s=win_s, stride_s=stride_s, sensors=sensors))
            train_windows: List[Window] = []
        else:
            test_windows = windows_by_subj.get(str(test_sid), [])
            train_windows = []
            for sid in subjects:
                if sid == test_sid:
                    continue
                train_windows.extend(windows_by_subj.get(str(sid), []))
        pbar.set_postfix({"test": str(test_sid), "n_test": len(test_windows)})
        # Early visibility
        if fi == 0 and not online:
            print(f"Fold 1: train_windows={len(train_windows)}, test_windows={len(test_windows)}")
        # Heuristic mask for test windows (align with exclude flag)
        test_heur = [False] * len(test_windows)

        # Skip folds only when there are no test windows. In online mode, train windows
        # are streamed per subject, so an empty train_windows list here is expected.
        if (not online and (len(train_windows) == 0 or len(test_windows) == 0)) or (online and len(test_windows) == 0):
            pbar.set_postfix({"skip": "empty"})
            continue

        if isinstance(model, OnlineCompactFeaturesLogReg):
            # Online/batched training by subject across epochs (streaming, RAM-bounded)
            pos_found = False
            neg_found = False
            epochs = max(1, int(online_epochs))
            for ep in range(epochs):
                for sid in subjects:
                    if sid == test_sid:
                        continue
                    sid_df = df[df["subject_id"].astype(str) == sid]
                    ws_sid = list(iter_windows(sid_df, win_s=win_s, stride_s=stride_s, sensors=sensors))
                    if not ws_sid:
                        continue
                    if online_class_balanced:
                        y_sid = np.array([w.y for w in ws_sid], dtype=int)
                        pos_idx = np.where(y_sid == 1)[0]
                        neg_idx = np.where(y_sid == 0)[0]
                        if len(pos_idx) > 0 and len(neg_idx) > 0:
                            rng = np.random.default_rng(RNG_SEED + ep)
                            up_idx = rng.choice(pos_idx, size=len(neg_idx), replace=True)
                            ws_sid = [ws_sid[i] for i in list(neg_idx) + list(up_idx)]
                    # Track class presence on first epoch
                    if ep == 0:
                        y_sid0 = np.array([w.y for w in ws_sid], dtype=int)
                        pos_found = pos_found or (y_sid0 == 1).any()
                        neg_found = neg_found or (y_sid0 == 0).any()
                    model.partial_fit_windows(ws_sid)
            if not (pos_found and neg_found):
                pbar.set_postfix({"skip": "single-class"})
                continue
            last_model_obj = model
            t0 = time.perf_counter()
            probs = model.predict_proba_windows(test_windows)[:, 1]
            t1 = time.perf_counter()
            if len(test_windows) > 0:
                latency_accum_ms.append(1000.0 * (t1 - t0) / len(test_windows))
        elif isinstance(model, CompactFeaturesLogReg):
            # Skip if training has a single class
            y_train_arr = np.array([w.y for w in train_windows], dtype=int)
            if len(np.unique(y_train_arr)) < 2:
                pbar.set_postfix({"skip": "single-class"})
                continue
            # Assemble feature matrices from cache
            X_train = np.vstack([feature_cache[(w.subject, float(w.t0))] for w in train_windows])
            y_train = np.array([y_cache[(w.subject, float(w.t0))] for w in train_windows], dtype=int)
            X_test = np.vstack([feature_cache[(w.subject, float(w.t0))] for w in test_windows])
            # Fit and predict using cached features
            model.fit_from_features(X_train, y_train)
            last_model_obj = model
            t0 = time.perf_counter()
            probs = model.predict_proba_from_features(X_test)[:, 1]
            t1 = time.perf_counter()
            if len(test_windows) > 0:
                latency_accum_ms.append(1000.0 * (t1 - t0) / len(test_windows))
        else:
            # MiniRocket path: build tensors (N, C, T)
            X_train = np.stack([w.X for w in train_windows], axis=0)
            y_train = np.array([w.y for w in train_windows], dtype=int)
            X_test = np.stack([w.X for w in test_windows], axis=0)
            y_test = np.array([w.y for w in test_windows], dtype=int)
            if len(np.unique(y_train)) < 2:
                pbar.set_postfix({"skip": "single-class"})
                continue
            t_fit0 = time.perf_counter()
            model.fit(X_train, y_train)
            last_model_obj = model
            t_inf0 = time.perf_counter()
            probs = model.predict_proba(X_test)[:, 1]
            t_inf1 = time.perf_counter()
            if len(test_windows) > 0:
                latency_accum_ms.append(1000.0 * (t_inf1 - t_inf0) / len(test_windows))

        y_test = np.array([w.y for w in test_windows], dtype=int)
        all_true.extend(list(map(int, y_test)))
        all_prob.extend(list(map(float, probs)))
        all_heur.extend(list(map(bool, test_heur)))

        # Update progress bar postfix
        try:
            auprc_fold = skmetrics.average_precision_score(y_test, probs)
            pbar.set_postfix({"AUPRC": f"{auprc_fold:.3f}"})
        except Exception:
            pass

    if len(all_true) == 0:
        raise RuntimeError("No windows available for training/evaluation. Increase subjects or duration.")
    y_true = np.array(all_true, dtype=int)
    y_prob = np.array(all_prob, dtype=float)
    mask_use = np.ones_like(y_true, dtype=bool)
    if exclude_heuristic_from_metrics and len(all_heur) == len(all_true):
        mask_use &= ~np.array(all_heur, dtype=bool)
    y_true_use = y_true[mask_use]
    y_prob_use = y_prob[mask_use]
    metrics = compute_metrics(y_true_use, y_prob_use)

    # TTD@80% recall on concatenated sequence (approximate, stride-based)
    try:
        metrics["TTD_80recall_sec"] = float(
            time_to_detection(y_true_seq=y_true, y_prob_seq=y_prob, stride_s=float(stride_s), recall_target=0.8)
        )
    except Exception:
        metrics["TTD_80recall_sec"] = float("nan")

    # Minimal plots
    if minimal_plots and y_true_use.size > 0 and np.isfinite(y_prob_use).any():
        # PR curve
        prec, rec, _ = skmetrics.precision_recall_curve(y_true_use, y_prob_use)
        plt.figure(figsize=(4, 3))
        plt.plot(rec, prec, label=f"AUPRC={metrics['AUPRC']:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall")
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(out_dir / "pr_curve.png", dpi=150)
        plt.close()

        # Latency: use measured average per-window inference time across folds
        measured_ms = float(np.nanmean(latency_accum_ms)) if len(latency_accum_ms) else float("nan")
        metrics["Latency_ms_per_window"] = measured_ms
        plt.figure(figsize=(3, 2.2))
        plt.bar(["Latency"], [measured_ms if np.isfinite(measured_ms) else 0.0])
        plt.ylabel("ms/window")
        plt.title("Inference Latency (measured)")
        plt.tight_layout()
        plt.savefig(out_dir / "latency.png", dpi=150)
        plt.close()

    # Save metrics and model
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    # Save last model
    try:
        import pickle

        with open(out_dir / "model.pkl", "wb") as f:
            pickle.dump(last_model_obj, f)
    except Exception:
        warnings.warn("Failed to serialize model checkpoint")

    # Optional external holdout evaluation using the last trained model
    if external_df is not None and last_model_obj is not None:
        try:
            ext_windows = list(iter_windows(external_df, win_s=win_s, stride_s=stride_s, sensors=sensors))
            y_true_ext = np.array([w.y for w in ext_windows], dtype=int)
            if hasattr(last_model_obj, "predict_proba"):
                if last_model_obj.__class__.__name__ == "CompactFeaturesLogReg":
                    y_prob_ext = last_model_obj.predict_proba(ext_windows)[:, 1]
                else:
                    X_ext = np.stack([w.X for w in ext_windows], axis=0)
                    y_prob_ext = last_model_obj.predict_proba(X_ext)[:, 1]
            else:
                y_prob_ext = np.zeros_like(y_true_ext, dtype=float)
            m_ext = compute_metrics(y_true_ext, y_prob_ext)
            try:
                m_ext["TTD_80recall_sec"] = float(
                    time_to_detection(y_true_seq=y_true_ext, y_prob_seq=y_prob_ext, stride_s=float(stride_s), recall_target=0.8)
                )
            except Exception:
                m_ext["TTD_80recall_sec"] = float("nan")
            pd.DataFrame([m_ext]).to_csv(out_dir / "metrics_external.csv", index=False)
        except Exception:
            warnings.warn("External holdout evaluation failed")

    return metrics


# -----------------------------
# Streaming
# -----------------------------


@dataclass
class Streamer:
    """Simple streaming risk estimator buffering the last win_s seconds.

    Emits JSON lines with fields: subject_id, t0, prob.
    """

    model: object
    win_s: int = 30
    stride_s: int = 10
    fs: float = 4.0
    sensors: List[str] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.sensors is None:
            self.sensors = SENSOR_COLUMNS
        self.buffer_t: List[float] = []
        self.buffer_S: List[List[float]] = [[] for _ in self.sensors]
        self._last_emit_t: float = -1e9

    def update(self, row: Dict[str, float], subject_id: str = "stream") -> Optional[str]:
        """Update buffer with a new row and return a JSONL string when emitting."""

        t = float(row.get("t", 0.0))
        self.buffer_t.append(t)
        for i, sc in enumerate(self.sensors):
            self.buffer_S[i].append(float(row.get(sc, np.nan)))

        # Keep only last win_s seconds
        t_min = t - float(self.win_s) - 1e-9
        while self.buffer_t and self.buffer_t[0] < t_min:
            self.buffer_t.pop(0)
            for i in range(len(self.buffer_S)):
                if self.buffer_S[i]:
                    self.buffer_S[i].pop(0)

        # Emit on stride
        if (t - self._last_emit_t) + 1e-9 < float(self.stride_s):
            return None
        self._last_emit_t = t

        # Form window when enough data
        if not self.buffer_t or (self.buffer_t[-1] - self.buffer_t[0]) + 1e-9 < float(self.win_s):
            return None
        # Resample buffered segment to fixed-length window at 4 Hz
        t_seg = np.array(self.buffer_t, dtype=float)
        S_seg = np.array(self.buffer_S, dtype=float)
        C, N = S_seg.shape
        L = int(round(self.fs * float(self.win_s)))
        if L <= 1:
            L = 2
        t_grid = np.linspace(self.buffer_t[0], self.buffer_t[0] + float(self.win_s), num=L, endpoint=False, dtype=float)
        X = np.zeros((C, L), dtype=float)
        order = np.argsort(t_seg)
        t_src = t_seg[order]
        for ci in range(C):
            v = S_seg[ci][order]
            v = pd.Series(v).ffill().bfill().to_numpy()
            X[ci] = np.interp(t_grid, t_src, v, left=float(v[0]), right=float(v[-1]))

        prob = None
        try:
            if isinstance(self.model, CompactFeaturesLogReg):
                w = Window(subject=subject_id, t0=float(self.buffer_t[0]), X=X, y=0)
                prob = float(self.model.predict_proba([w])[0, 1])
            else:
                # MiniRocket path: build N=1 sample
                Xn = X[None, :, :]
                prob = float(self.model.predict_proba(Xn)[0, 1])
        except Exception:
            prob = float("nan")

        rec = {"subject_id": subject_id, "t0": float(self.buffer_t[0]), "prob": prob}
        return json.dumps(rec)


if __name__ == "__main__":
    # Tiny synthetic smoke test for developers
    set_global_determinism(RNG_SEED)
    t = np.arange(0, 300, 0.25)
    df = pd.DataFrame({
        "subject_id": ["SYN"] * len(t),
        "t": t,
        "label": (t > 120).astype(int),
        "ACC_X": np.sin(0.1 * t),
        "ACC_Y": np.cos(0.1 * t),
        "ACC_Z": np.sin(0.07 * t),
        "BVP": np.sin(0.5 * t),
        "EDA": np.where(t > 120, 2.0, 1.0) + 0.05 * np.random.randn(len(t)),
        "TEMP": 30.0 + 0.01 * t,
    })
    out = train_eval(df, out_dir=Path("runs/smoke"), prefer_minirocket=False)
    print("Smoke metrics:", out)


