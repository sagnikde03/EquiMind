"""Training, cross-validation, and versioned packaging of interpretable classifiers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from equimind.domain.schemas import ModelMetadata, StressTier
from equimind.ml.datasets import (
    LoadedDataset,
    build_feature_frame,
    compute_file_sha256,
    infer_stress_tier_map,
    split_dataset,
)
from equimind.ml.metrics import compute_classification_metrics

AlgorithmName = Literal["logistic_regression", "linear_svc_calibrated", "sgd_log_loss"]


@dataclass
class TrainingOutcome:
    metadata: ModelMetadata
    model_dir: Path
    artifact_path: Path
    metadata_path: Path


def _build_preprocessor(dataset: LoadedDataset, *, max_features: int = 20000) -> ColumnTransformer:
    transformers: list[tuple[str, Any, Any]] = []

    if dataset.text_column is not None:
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=1,
                    strip_accents="unicode",
                ),
                dataset.text_column,
            )
        )

    if dataset.numeric_columns:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                dataset.numeric_columns,
            )
        )

    if dataset.categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                dataset.categorical_columns,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator(
    algorithm: AlgorithmName,
    *,
    c_reg: float,
    random_seed: int,
    class_weight: str | None,
    min_class_count: int = 3,
) -> Any:
    if algorithm == "logistic_regression":
        import inspect

        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kwargs: dict[str, Any] = (
            {"alpha": 1.0 / max(c_reg, 1e-9)} if "alpha" in lr_params else {"C": c_reg}
        )
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_seed,
            **reg_kwargs,
        )
    if algorithm == "linear_svc_calibrated":
        base = LinearSVC(
            C=c_reg,
            class_weight=class_weight,
            random_state=random_seed,
            max_iter=3000,
        )
        cal_cv = max(2, min(3, min_class_count))
        return CalibratedClassifierCV(estimator=base, cv=cal_cv, method="sigmoid")
    if algorithm == "sgd_log_loss":
        alpha = 1.0 / max(c_reg * 100.0, 1e-6)
        return SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_seed,
        )
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def train_and_register_classifier(
    dataset: LoadedDataset,
    *,
    output_root: Path,
    algorithm: AlgorithmName = "logistic_regression",
    c_reg: float = 1.0,
    max_text_features: int = 20000,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_seed: int = 42,
    class_weight: str | None = "balanced",
    stress_tier_map: dict[str, str] | None = None,
    model_id: str | None = None,
) -> TrainingOutcome:
    """Train, cross-validate, evaluate on a held-out split, and save a signed artifact."""
    train_df, test_df, split_strategy = split_dataset(
        dataset, test_size=test_size, random_seed=random_seed
    )

    x_train = build_feature_frame(dataset, train_df)
    y_train = train_df[dataset.label_column].astype(str).tolist()
    x_test = build_feature_frame(dataset, test_df)
    y_test = test_df[dataset.label_column].astype(str).tolist()

    labels = sorted(set(y_train) | set(y_test))
    resolved_tier_map_raw = stress_tier_map or infer_stress_tier_map(labels)
    resolved_tier_map = {
        label: StressTier(resolved_tier_map_raw.get(label, "moderate")) for label in labels
    }

    # Cross-validation strictly inside training split to avoid leakage
    min_class_count = int(train_df[dataset.label_column].value_counts().min())
    effective_folds = min(cv_folds, min_class_count)
    cv_metrics: dict[str, Any] = {
        "n_splits": 0,
        "macro_f1_scores": [],
        "mean_macro_f1": None,
        "std_macro_f1": None,
    }

    if effective_folds >= 2:
        if dataset.group_column is not None:
            groups_train = train_df[dataset.group_column].astype(str).values
            unique_groups = len(set(groups_train))
            effective_folds = min(effective_folds, unique_groups)
            if effective_folds >= 2:
                splitter: Any = StratifiedGroupKFold(n_splits=effective_folds)
                splits = list(splitter.split(x_train, y_train, groups_train))
            else:
                splits = []
        else:
            splitter = StratifiedKFold(
                n_splits=effective_folds, shuffle=True, random_state=random_seed
            )
            splits = list(splitter.split(x_train, y_train))

        fold_f1s: list[float] = []
        for tr_idx, va_idx in splits:
            fold_y_train = [y_train[i] for i in tr_idx]
            fold_min_count = min(fold_y_train.count(lbl) for lbl in set(fold_y_train))
            fold_pipe = Pipeline(
                steps=[
                    ("preprocess", _build_preprocessor(dataset, max_features=max_text_features)),
                    (
                        "classifier",
                        _build_estimator(
                            algorithm,
                            c_reg=c_reg,
                            random_seed=random_seed,
                            class_weight=class_weight,
                            min_class_count=fold_min_count,
                        ),
                    ),
                ]
            )
            fold_pipe.fit(x_train.iloc[tr_idx], fold_y_train)
            va_pred = fold_pipe.predict(x_train.iloc[va_idx]).tolist()
            va_true = [y_train[i] for i in va_idx]
            fold_m = compute_classification_metrics(va_true, va_pred, labels=labels)
            fold_f1s.append(float(fold_m["macro_f1"]))

        if fold_f1s:
            cv_metrics = {
                "n_splits": len(fold_f1s),
                "macro_f1_scores": [round(x, 6) for x in fold_f1s],
                "mean_macro_f1": round(float(np.mean(fold_f1s)), 6),
                "std_macro_f1": round(float(np.std(fold_f1s)), 6),
            }

    # Fit final pipeline on entire training split
    pipeline = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(dataset, max_features=max_text_features)),
            (
                "classifier",
                _build_estimator(
                    algorithm,
                    c_reg=c_reg,
                    random_seed=random_seed,
                    class_weight=class_weight,
                    min_class_count=min_class_count,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test).tolist()
    model_classes = [str(c) for c in pipeline.classes_]
    proba_raw = pipeline.predict_proba(x_test)

    # Align probabilities to sorted `labels`
    aligned_proba = np.zeros((len(y_test), len(labels)), dtype=np.float64)
    class_to_col = {c: i for i, c in enumerate(model_classes)}
    for j, label in enumerate(labels):
        if label in class_to_col:
            aligned_proba[:, j] = proba_raw[:, class_to_col[label]]

    test_metrics = compute_classification_metrics(
        y_test,
        y_pred,
        labels=labels,
        probabilities=aligned_proba,
    )

    timestamp = datetime.now(UTC)
    resolved_model_id = model_id or (
        f"{dataset.dataset_name}_{algorithm}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    )
    model_dir = output_root / resolved_model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact_filename = "model.joblib"
    artifact_path = model_dir / artifact_filename
    bundle = {
        "pipeline": pipeline,
        "text_column": dataset.text_column,
        "numeric_columns": dataset.numeric_columns,
        "categorical_columns": dataset.categorical_columns,
        "feature_mode": dataset.feature_mode,
        "classes": model_classes,
    }
    joblib.dump(bundle, artifact_path)
    artifact_sha256 = compute_file_sha256(artifact_path)

    metadata = ModelMetadata(
        model_id=resolved_model_id,
        model_version="1.0.0",
        algorithm=algorithm,
        created_at=timestamp,
        dataset_name=dataset.dataset_name,
        dataset_sha256=dataset.dataset_sha256,
        feature_mode=dataset.feature_mode,
        numeric_features=dataset.numeric_columns,
        categorical_features=dataset.categorical_columns,
        label_classes=model_classes,
        stress_tier_map=resolved_tier_map,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        artifact_filename=artifact_filename,
        artifact_sha256=artifact_sha256,
        split_strategy=split_strategy,
        random_seed=random_seed,
        hyperparameters={
            "C": c_reg,
            "max_text_features": max_text_features,
            "class_weight": class_weight,
            "test_size": test_size,
        },
    )

    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    return TrainingOutcome(
        metadata=metadata,
        model_dir=model_dir,
        artifact_path=artifact_path,
        metadata_path=metadata_path,
    )
