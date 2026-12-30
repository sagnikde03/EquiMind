"""Real benchmark runner: classical classifier vs. zero-shot LLM on identical test splits."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import chi2_contingency

from equimind.domain.schemas import BehavioralFeatures, HeterogeneousInput, PhysiologicalFeatures
from equimind.features.serializer import (
    BEHAVIORAL_SPECS,
    PHYSIOLOGICAL_SPECS,
    serialize_heterogeneous_input,
)
from equimind.llm.prompts import ZERO_SHOT_PROMPT_VERSION, build_zero_shot_classification_prompt
from equimind.llm.providers import LLMClient
from equimind.ml.datasets import LoadedDataset, build_feature_frame, split_dataset
from equimind.ml.metrics import (
    compute_classification_metrics,
    jensen_shannon_divergence,
    mcnemar_exact_test,
    paired_bootstrap_macro_f1_diff,
)
from equimind.ml.registry import LoadedModelArtifact


class ZeroShotPrediction(BaseModel):
    """Strict schema returned by the zero-shot LLM baseline."""

    model_config = ConfigDict(extra="forbid")

    predicted_label: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=3, max_length=500)


def _row_to_serialized_prompt(dataset: LoadedDataset, row: dict[str, Any]) -> str:
    phys_kwargs: dict[str, Any] = {}
    phys_extra: dict[str, float] = {}
    beh_kwargs: dict[str, Any] = {}
    beh_extra: dict[str, float | str] = {}

    for col in dataset.numeric_columns:
        val = row.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        fval = float(val)
        if col in PHYSIOLOGICAL_SPECS:
            phys_kwargs[col] = fval
        elif col in BEHAVIORAL_SPECS:
            beh_kwargs[col] = fval
        else:
            phys_extra[col] = fval

    text_val = (
        str(row.get(dataset.text_column, "")).strip()
        if dataset.text_column
        else "Tabular observation only."
    )
    if not text_val:
        text_val = "Tabular observation only."

    payload = HeterogeneousInput(
        text=text_val,
        physiological=PhysiologicalFeatures(**phys_kwargs, extra=phys_extra)
        if (phys_kwargs or phys_extra)
        else None,
        behavioral=BehavioralFeatures(**beh_kwargs, extra=beh_extra)
        if (beh_kwargs or beh_extra)
        else None,
    )
    bundle = serialize_heterogeneous_input(payload)
    return bundle.combined_input_text


async def run_classifier_vs_zeroshot_benchmark(
    *,
    dataset: LoadedDataset,
    artifact: LoadedModelArtifact,
    llm_client: LLMClient,
    llm_model: str,
    test_size: float = 0.2,
    random_seed: int = 42,
    max_samples: int | None = None,
    concurrency: int = 4,
    eval_entire_file: bool = False,
) -> dict[str, Any]:
    """Run a real head-to-head comparison on the exact same held-out test split."""
    if eval_entire_file:
        test_df = dataset.df.copy().reset_index(drop=True)
        split_strategy = "official_external_test_file"
    else:
        _, test_df, split_strategy = split_dataset(
            dataset, test_size=test_size, random_seed=random_seed
        )
    if max_samples is not None and max_samples < len(test_df):
        if len(dataset.label_classes) >= 2:
            # Stratified deterministic subsample for balanced small evaluation caps
            rng = np.random.default_rng(random_seed)
            indices: list[int] = []
            per_class = max(1, max_samples // len(dataset.label_classes))
            for lbl in dataset.label_classes:
                cls_idx = test_df.index[test_df[dataset.label_column].astype(str) == lbl].to_numpy()
                take = min(len(cls_idx), per_class)
                indices.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
            test_df = test_df.iloc[sorted(indices)].reset_index(drop=True)
        else:
            test_df = test_df.iloc[:max_samples].reset_index(drop=True)

    y_true = test_df[dataset.label_column].astype(str).tolist()
    labels = sorted(set(y_true) | set(artifact.metadata.label_classes))

    # Classical classifier predictions on exact test split
    pipeline = artifact.bundle["pipeline"]
    x_test = build_feature_frame(dataset, test_df)
    cls_pred = [str(x) for x in pipeline.predict(x_test).tolist()]
    proba_raw = pipeline.predict_proba(x_test)
    model_classes = [str(c) for c in pipeline.classes_]
    aligned_proba = np.zeros((len(y_true), len(labels)), dtype=np.float64)
    col_map = {c: i for i, c in enumerate(model_classes)}
    for j, lbl in enumerate(labels):
        if lbl in col_map:
            aligned_proba[:, j] = proba_raw[:, col_map[lbl]]

    classifier_metrics = compute_classification_metrics(
        y_true, cls_pred, labels=labels, probabilities=aligned_proba
    )

    # Zero-shot LLM predictions (real API calls with bounded concurrency)
    system_prompt = build_zero_shot_classification_prompt(labels)
    sem = asyncio.Semaphore(max(1, concurrency))
    llm_preds: list[str] = [""] * len(test_df)
    llm_errors = 0
    invalid_labels = 0
    total_tokens = 0
    latencies: list[float] = []
    sample_errors: list[str] = []

    async def _eval_row(idx: int, row_dict: dict[str, Any]) -> None:
        nonlocal llm_errors, invalid_labels, total_tokens
        user_prompt = _row_to_serialized_prompt(dataset, row_dict)
        async with sem:
            try:
                pred, completion = await llm_client.complete_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=ZeroShotPrediction,
                    model=llm_model,
                    temperature=0.0,
                )
                latencies.append(completion.latency_ms)
                if completion.usage.total_tokens is not None:
                    total_tokens += completion.usage.total_tokens
                label_clean = pred.predicted_label.strip()
                if label_clean in labels:
                    llm_preds[idx] = label_clean
                else:
                    invalid_labels += 1
                    llm_preds[idx] = "__invalid__"
            except Exception as exc:
                llm_errors += 1
                llm_preds[idx] = "__error__"
                msg = f"{type(exc).__name__}: {str(exc)[:240]}"
                if msg not in sample_errors and len(sample_errors) < 5:
                    sample_errors.append(msg)

    records = [{str(k): v for k, v in rec.items()} for rec in test_df.to_dict(orient="records")]
    await asyncio.gather(*(_eval_row(i, rec) for i, rec in enumerate(records)))

    all_failed = llm_errors == len(y_true)
    if all_failed:
        eval_status = "failed_all_llm_calls"
        llm_metrics: dict[str, Any] = {
            "n_samples": len(y_true),
            "labels": labels,
            "macro_f1": None,
            "weighted_f1": None,
            "accuracy": None,
            "balanced_accuracy": None,
        }
        comparison: dict[str, Any] = {
            "status": eval_status,
            "macro_f1_delta_classifier_minus_llm": None,
            "paired_bootstrap_95ci": None,
            "mcnemar_exact_test": None,
        }
    else:
        eval_status = "partial_errors" if llm_errors > 0 else "ok"
        llm_metrics = compute_classification_metrics(y_true, llm_preds, labels=labels)
        bootstrap_ci = paired_bootstrap_macro_f1_diff(
            y_true, cls_pred, llm_preds, labels=labels, n_bootstrap=1000, seed=random_seed
        )
        mcnemar = mcnemar_exact_test(y_true, cls_pred, llm_preds)
        comparison = {
            "status": eval_status,
            "macro_f1_delta_classifier_minus_llm": round(
                float(classifier_metrics["macro_f1"]) - float(llm_metrics["macro_f1"]), 6
            ),
            "paired_bootstrap_95ci": bootstrap_ci,
            "mcnemar_exact_test": mcnemar,
        }
        if llm_errors > 0:
            ok_idx = [i for i, p in enumerate(llm_preds) if p != "__error__"]
            yt_ok = [y_true[i] for i in ok_idx]
            cls_ok = [cls_pred[i] for i in ok_idx]
            llm_ok = [llm_preds[i] for i in ok_idx]
            cls_ok_metrics = compute_classification_metrics(yt_ok, cls_ok, labels=labels)
            llm_ok_metrics = compute_classification_metrics(yt_ok, llm_ok, labels=labels)
            comparison["completed_subset_only"] = {
                "n_samples": len(ok_idx),
                "classifier_macro_f1": cls_ok_metrics["macro_f1"],
                "llm_macro_f1": llm_ok_metrics["macro_f1"],
                "macro_f1_delta": round(
                    float(cls_ok_metrics["macro_f1"]) - float(llm_ok_metrics["macro_f1"]), 6
                ),
                "mcnemar_exact_test": mcnemar_exact_test(yt_ok, cls_ok, llm_ok),
            }

    return {
        "report_id": str(uuid4()),
        "report_type": "classifier_vs_zeroshot_llm",
        "status": eval_status,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": dataset.dataset_name,
            "sha256": dataset.dataset_sha256,
            "split_strategy": split_strategy,
            "test_samples": len(y_true),
            "labels": labels,
        },
        "classifier": {
            "model_id": artifact.metadata.model_id,
            "algorithm": artifact.metadata.algorithm,
            "metrics": classifier_metrics,
        },
        "zero_shot_llm": {
            "provider": llm_client.provider_name,
            "model": llm_model,
            "prompt_version": ZERO_SHOT_PROMPT_VERSION,
            "metrics": llm_metrics,
            "errors": llm_errors,
            "sample_errors": sample_errors,
            "invalid_label_outputs": invalid_labels,
            "total_tokens": total_tokens or None,
            "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
        },
        "comparison": comparison,
    }


def analyze_routing_shift(
    conditioned_counts: dict[str, int],
    unconditioned_counts: dict[str, int],
) -> dict[str, Any]:
    """Quantify whether classifier-conditioned routing alters the response distribution."""
    categories = sorted(set(conditioned_counts.keys()) | set(unconditioned_counts.keys()))
    cond_total = sum(conditioned_counts.values())
    uncond_total = sum(unconditioned_counts.values())

    js_div = jensen_shannon_divergence(conditioned_counts, unconditioned_counts)
    chi2_result: dict[str, float | int | bool | None] = {
        "chi2_statistic": None,
        "p_value": None,
        "dof": None,
        "valid_sample_size": False,
    }

    if len(categories) >= 2 and cond_total > 0 and uncond_total > 0:
        table = np.array(
            [
                [conditioned_counts.get(k, 0) for k in categories],
                [unconditioned_counts.get(k, 0) for k in categories],
            ],
            dtype=np.float64,
        )
        # Drop all-zero columns (shouldn't occur)
        nonzero_cols = table.sum(axis=0) > 0
        table = table[:, nonzero_cols]
        if table.shape[1] >= 2:
            chi2, p_val, dof, _ = chi2_contingency(table)
            chi2_result = {
                "chi2_statistic": round(float(chi2), 6),
                "p_value": round(float(p_val), 8),
                "dof": int(dof),
                "valid_sample_size": bool(cond_total >= 10 and uncond_total >= 10),
            }

    return {
        "categories": categories,
        "conditioned_total": cond_total,
        "unconditioned_total": uncond_total,
        "conditioned_counts": conditioned_counts,
        "unconditioned_counts": unconditioned_counts,
        "jensen_shannon_divergence": js_div,
        "chi_square_test": chi2_result,
    }
