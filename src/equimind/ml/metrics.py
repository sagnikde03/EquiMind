"""Exact evaluation metrics, calibration error, bootstrap CIs, and McNemar's test."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def expected_calibration_error(
    y_true_indices: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == y_true_indices).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_indices)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)

    return round(float(ece), 6)


def multiclass_brier_score(y_true_indices: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute proper multiclass Brier score (mean squared error vs. one-hot targets)."""
    n_samples, n_classes = probabilities.shape
    if n_samples == 0:
        return 0.0
    if n_classes == 2:
        return round(float(brier_score_loss(y_true_indices, probabilities[:, 1])), 6)
    one_hot = np.zeros_like(probabilities, dtype=np.float64)
    one_hot[np.arange(n_samples), y_true_indices] = 1.0
    return round(float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 6)


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    *,
    labels: list[str],
    probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive, reproducible classification and calibration metrics."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(labels):
        per_class[label] = {
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "f1": round(float(f1_per_class[idx]), 6),
            "support": int(support[idx]),
        }

    metrics: dict[str, Any] = {
        "n_samples": len(y_true),
        "labels": labels,
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if probabilities is not None and len(labels) >= 2:
        label_to_idx = {label: i for i, label in enumerate(labels)}
        y_idx = np.array([label_to_idx[y] for y in y_true], dtype=np.int64)
        metrics["brier_score"] = multiclass_brier_score(y_idx, probabilities)
        metrics["ece"] = expected_calibration_error(y_idx, probabilities)
        if len(np.unique(y_idx)) == len(labels):
            try:
                if len(labels) == 2:
                    auc = roc_auc_score(y_idx, probabilities[:, 1])
                else:
                    auc = roc_auc_score(y_idx, probabilities, multi_class="ovr", average="macro")
                metrics["roc_auc"] = round(float(auc), 6)
            except ValueError:
                metrics["roc_auc"] = None
        else:
            metrics["roc_auc"] = None

    return metrics


def paired_bootstrap_macro_f1_diff(
    y_true: list[str],
    pred_a: list[str],
    pred_b: list[str],
    *,
    labels: list[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap confidence interval for Macro F1(A) - Macro F1(B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_bootstrap": n_bootstrap}

    yt = np.array(y_true, dtype=object)
    pa = np.array(pred_a, dtype=object)
    pb = np.array(pred_b, dtype=object)
    diffs = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(yt[idx], pa[idx], labels=labels, average="macro", zero_division=0)
        f1_b = f1_score(yt[idx], pb[idx], labels=labels, average="macro", zero_division=0)
        diffs[i] = f1_a - f1_b

    return {
        "mean_diff": round(float(np.mean(diffs)), 6),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 6),
        "n_bootstrap": n_bootstrap,
    }


def mcnemar_exact_test(
    y_true: list[str],
    pred_a: list[str],
    pred_b: list[str],
) -> dict[str, int | float]:
    """Exact two-sided McNemar test comparing correctness of two classifiers."""
    a_only = 0
    b_only = 0
    for yt, pa, pb in zip(y_true, pred_a, pred_b, strict=True):
        a_ok = pa == yt
        b_ok = pb == yt
        if a_ok and not b_ok:
            a_only += 1
        elif b_ok and not a_ok:
            b_only += 1

    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {
        "model_a_only_correct": a_only,
        "model_b_only_correct": b_only,
        "discordant_pairs": discordant,
        "exact_p_value": round(p_value, 8),
    }


def jensen_shannon_divergence(dist_p: dict[str, int], dist_q: dict[str, int]) -> float:
    """Compute base-2 Jensen-Shannon divergence in [0, 1] between two count distributions."""
    keys = sorted(set(dist_p.keys()) | set(dist_q.keys()))
    if not keys:
        return 0.0
    p = np.array([float(dist_p.get(k, 0)) for k in keys], dtype=np.float64)
    q = np.array([float(dist_q.get(k, 0)) for k in keys], dtype=np.float64)
    if p.sum() == 0 or q.sum() == 0:
        return 0.0
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return round(0.5 * _kl(p, m) + 0.5 * _kl(q, m), 6)
