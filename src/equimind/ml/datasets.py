"""Real dataset loading, schema validation, SHA-256 provenance, and group-aware splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from equimind.exceptions import DatasetValidationError

FeatureMode = Literal["text_only", "tabular_only", "multimodal"]


@dataclass
class LoadedDataset:
    df: pd.DataFrame
    dataset_name: str
    dataset_sha256: str
    text_column: str | None
    label_column: str
    group_column: str | None
    numeric_columns: list[str]
    categorical_columns: list[str]
    feature_mode: FeatureMode
    label_classes: list[str]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tabular_text_dataset(
    path: Path,
    *,
    label_column: str,
    text_column: str | None = None,
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    group_column: str | None = None,
    dataset_name: str | None = None,
    feature_mode: FeatureMode = "multimodal",
) -> LoadedDataset:
    """Load and validate a CSV or JSONL dataset without inventing missing labels or features."""
    if not path.exists():
        raise DatasetValidationError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise DatasetValidationError(
            f"Unsupported dataset format '{suffix}'. Supported: .csv, .jsonl, .json"
        )

    if df.empty:
        raise DatasetValidationError("Dataset is empty.")

    if label_column not in df.columns:
        raise DatasetValidationError(
            f"Label column '{label_column}' not found. Available columns: {list(df.columns)}"
        )

    if feature_mode in {"text_only", "multimodal"}:
        if text_column is None or text_column not in df.columns:
            raise DatasetValidationError(
                f"Text column '{text_column}' is required for feature_mode='{feature_mode}'. "
                f"Available columns: {list(df.columns)}"
            )
    else:
        text_column = None

    if group_column is not None and group_column not in df.columns:
        raise DatasetValidationError(
            f"Group column '{group_column}' not found. Available columns: {list(df.columns)}"
        )

    resolved_numeric: list[str] = []
    resolved_cat: list[str] = []

    if feature_mode in {"tabular_only", "multimodal"}:
        excluded = {label_column}
        if text_column:
            excluded.add(text_column)
        if group_column:
            excluded.add(group_column)

        if numeric_columns is not None:
            missing = [c for c in numeric_columns if c not in df.columns]
            if missing:
                raise DatasetValidationError(f"Numeric columns missing from dataset: {missing}")
            resolved_numeric = list(numeric_columns)
        else:
            for col in df.columns:
                if col in excluded:
                    continue
                if pd.api.types.is_numeric_dtype(df[col]):
                    resolved_numeric.append(col)

        if categorical_columns is not None:
            missing = [c for c in categorical_columns if c not in df.columns]
            if missing:
                raise DatasetValidationError(f"Categorical columns missing from dataset: {missing}")
            resolved_cat = list(categorical_columns)

        if feature_mode == "tabular_only" and not resolved_numeric and not resolved_cat:
            raise DatasetValidationError(
                "No numeric or categorical feature columns found for feature_mode='tabular_only'."
            )

    # Drop rows with missing target labels (strictly honest; never impute targets)
    df = df.dropna(subset=[label_column]).copy()
    df[label_column] = df[label_column].astype(str).str.strip()
    df = df[df[label_column] != ""]

    if text_column is not None:
        df = df.dropna(subset=[text_column]).copy()
        df[text_column] = df[text_column].astype(str).str.strip()
        df = df[df[text_column] != ""]

    if resolved_numeric:
        for col in resolved_numeric:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    label_classes = sorted(df[label_column].unique().tolist())
    if len(label_classes) < 2:
        raise DatasetValidationError(
            f"Need at least 2 distinct label classes for training, found: {label_classes}"
        )

    sha256 = compute_file_sha256(path)
    return LoadedDataset(
        df=df.reset_index(drop=True),
        dataset_name=dataset_name or path.stem,
        dataset_sha256=sha256,
        text_column=text_column,
        label_column=label_column,
        group_column=group_column,
        numeric_columns=resolved_numeric,
        categorical_columns=resolved_cat,
        feature_mode=feature_mode,
        label_classes=label_classes,
    )


def split_dataset(
    dataset: LoadedDataset,
    *,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Perform leak-free group split when group_column is present, else stratified split."""
    df = dataset.df
    if dataset.group_column is not None:
        groups = df[dataset.group_column].astype(str).values
        unique_groups = len(set(groups))
        if unique_groups < 2:
            raise DatasetValidationError(
                f"Group column '{dataset.group_column}' has fewer than 2 distinct groups."
            )
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_seed)
        train_idx, test_idx = next(splitter.split(df, df[dataset.label_column], groups))
        return (
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True),
            f"group_shuffle_split({dataset.group_column})",
        )

    y = df[dataset.label_column].values
    counts = pd.Series(y).value_counts()
    can_stratify = bool((counts >= 2).all()) and len(df) * test_size >= len(counts)
    stratify_arr = y if can_stratify else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify_arr,
    )
    strategy = "stratified_train_test_split" if can_stratify else "random_train_test_split"
    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        strategy,
    )


def infer_stress_tier_map(label_classes: list[str]) -> dict[str, str]:
    """Heuristically map common dataset label names to normalized StressTier values."""
    mapping: dict[str, str] = {}
    if len(label_classes) == 2:
        low_tokens = {
            "0",
            "no",
            "false",
            "non-stress",
            "non_stress",
            "baseline",
            "relaxed",
            "low",
            "calm",
        }
        high_tokens = {"1", "yes", "true", "stress", "stressed", "high", "amusement_off"}
        lower_set = {c.lower() for c in label_classes}
        if lower_set & low_tokens and lower_set & high_tokens:
            for c in label_classes:
                mapping[c] = "low" if c.lower() in low_tokens else "high"
            return mapping

    for c in label_classes:
        low = c.lower()
        if (
            any(
                t in low
                for t in (
                    "no_stress",
                    "non_stress",
                    "non-stress",
                    "baseline",
                    "relaxed",
                    "low",
                    "calm",
                )
            )
            or low == "0"
        ):
            mapping[c] = "low"
        elif any(
            t in low for t in ("medium", "moderate", "mild", "mid", "time_pressure", "interruption")
        ):
            mapping[c] = "moderate"
        elif any(t in low for t in ("stress", "high", "severe", "acute")) or low in {"1", "2"}:
            mapping[c] = "high"
        else:
            mapping[c] = "moderate"
    return mapping


def build_feature_frame(dataset: LoadedDataset, df: pd.DataFrame) -> pd.DataFrame:
    """Select only the declared feature columns for pipeline fit/predict."""
    cols: list[str] = []
    if dataset.text_column is not None:
        cols.append(dataset.text_column)
    cols.extend(dataset.numeric_columns)
    cols.extend(dataset.categorical_columns)
    return df[cols].copy()


def ensure_numeric_matrix(values: list[dict[str, float]], columns: list[str]) -> pd.DataFrame:
    """Construct a numeric DataFrame aligning incoming feature dict to model schema."""
    rows = [{col: row.get(col, np.nan) for col in columns} for row in values]
    return pd.DataFrame(rows, columns=columns, dtype=float)
