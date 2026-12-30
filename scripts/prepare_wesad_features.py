#!/usr/bin/env python3
"""Extract interpretable statistical window features from WESAD Empatica E4 Parquet windows.

Source dataset: LouisSimon/wesad-parquet (derived from WESAD, Schmidt et al., ICMI 2018).
Splits should always be performed by `user` (subject ID) to prevent subject leakage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _arr_stats(arr: object, prefix: str) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64)
    if vals.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_range": np.nan,
        }
    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    return {
        f"{prefix}_mean": float(np.mean(vals)),
        f"{prefix}_std": float(np.std(vals)),
        f"{prefix}_min": v_min,
        f"{prefix}_max": v_max,
        f"{prefix}_range": v_max - v_min,
    }


def _slope(arr: object) -> float:
    vals = np.asarray(arr, dtype=np.float64)
    if vals.size < 2:
        return 0.0
    x = np.linspace(0.0, 1.0, vals.size)
    return float(np.polyfit(x, vals, 1)[0])


def prepare_wesad(parquet_path: Path, out_csv: Path, *, binary_stress: bool = True) -> None:
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} windows from {parquet_path} | columns={list(df.columns)}")

    if "stress" not in df.columns or "user" not in df.columns:
        raise ValueError(f"Expected 'user' and 'stress' columns, found: {list(df.columns)}")

    rows: list[dict[str, float | int | str]] = []
    for rec in df.itertuples(index=False):
        raw_label = int(rec.stress)
        if binary_stress:
            # Map WESAD 1=baseline, 3=amusement -> non_stress (0); 2=stress -> stress (1)
            label = "stress" if raw_label == 2 else "no_stress"
        else:
            label_map = {1: "baseline", 2: "stress", 3: "amusement"}
            label = label_map.get(raw_label, str(raw_label))

        entry: dict[str, float | int | str] = {
            "subject_id": str(rec.user),
            "label": label,
        }
        entry.update(_arr_stats(rec.eda, "eda"))
        entry["eda_slope"] = _slope(rec.eda)
        entry.update(_arr_stats(rec.temp, "temp"))
        entry["temp_slope"] = _slope(rec.temp)
        entry.update(_arr_stats(rec.bvp, "bvp"))

        ax = np.asarray(rec.acc_x, dtype=np.float64)
        ay = np.asarray(rec.acc_y, dtype=np.float64)
        az = np.asarray(rec.acc_z, dtype=np.float64)
        mag = np.sqrt(ax**2 + ay**2 + az**2)
        entry.update(_arr_stats(mag, "acc_mag"))

        rows.append(entry)

    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(
        f"Wrote {len(out_df)} rows x {len(out_df.columns)} cols to {out_csv}\n"
        f"Subjects: {out_df['subject_id'].nunique()} | Labels: {out_df['label'].value_counts().to_dict()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare WESAD tabular features CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Path to WESAD parquet file.")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path.")
    parser.add_argument(
        "--multiclass",
        action="store_true",
        help="Keep baseline/stress/amusement labels instead of binary stress vs no_stress.",
    )
    args = parser.parse_args()
    prepare_wesad(args.input, args.output, binary_stress=not args.multiclass)


if __name__ == "__main__":
    main()
