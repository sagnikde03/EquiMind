"""Agent 1: Interpretable classical stress classifier with dual-branch late fusion."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from equimind.domain.schemas import (
    BranchPrediction,
    FeatureAttribution,
    HeterogeneousInput,
    InputAgentResult,
    StressTier,
)
from equimind.exceptions import ModelNotLoadedError
from equimind.features.serializer import (
    BEHAVIORAL_SPECS,
    PHYSIOLOGICAL_SPECS,
    extract_tabular_dict,
    serialize_heterogeneous_input,
)
from equimind.ml.registry import LoadedModelArtifact


def _shannon_entropy(probs: np.ndarray) -> float:
    safe = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(safe * np.log2(safe)))


def _extract_linear_coef_vector(
    classifier: Any, class_idx: int, n_classes: int
) -> np.ndarray | None:
    """Retrieve coefficient vector aligned with `class_idx` from linear classifiers."""
    coef: np.ndarray | None = None
    if hasattr(classifier, "coef_"):
        raw = np.asarray(classifier.coef_, dtype=np.float64)
        coef = raw
    elif hasattr(classifier, "calibrated_classifiers_"):
        fold_coefs: list[np.ndarray] = []
        for cal in classifier.calibrated_classifiers_:
            est = getattr(cal, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                fold_coefs.append(np.asarray(est.coef_, dtype=np.float64))
        if fold_coefs:
            coef = np.mean(np.stack(fold_coefs, axis=0), axis=0)

    if coef is None:
        return None

    if coef.ndim == 2 and coef.shape[0] == 1 and n_classes == 2:
        row_vec = coef[0] if class_idx == 1 else -coef[0]
        return np.asarray(row_vec, dtype=np.float64)
    if coef.ndim == 2 and class_idx < coef.shape[0]:
        return np.asarray(coef[class_idx], dtype=np.float64)
    return None


def _parse_feature_source(
    feature_name: str,
    raw_tabular: dict[str, float],
) -> tuple[str, str, float | str | None]:
    if feature_name.startswith("text__"):
        token = feature_name.removeprefix("text__")
        return f"text:{token}", "text", token
    if feature_name.startswith("num__"):
        col = feature_name.removeprefix("num__")
        if col in PHYSIOLOGICAL_SPECS:
            return col, "physiological", raw_tabular.get(col)
        if col in BEHAVIORAL_SPECS:
            return col, "behavioral", raw_tabular.get(col)
        return col, "physiological", raw_tabular.get(col)
    if feature_name.startswith("cat__"):
        col = feature_name.removeprefix("cat__")
        return col, "context", None
    return feature_name, "context", None


def _branch_label(artifact: LoadedModelArtifact) -> str:
    mode = artifact.metadata.feature_mode
    if mode == "tabular_only":
        return "physiological"
    if mode == "multimodal":
        return "multimodal"
    return "text"


def _aggregate_by_tier(
    classes: list[str],
    probs: dict[str, float],
    tier_map: dict[str, StressTier],
) -> dict[str, float]:
    buckets: dict[str, float] = {"low": 0.0, "moderate": 0.0, "high": 0.0}
    for cls in classes:
        tier = tier_map.get(cls, StressTier.MODERATE)
        key = tier.value if tier.value in buckets else "moderate"
        buckets[key] += probs.get(cls, 0.0)
    total = sum(buckets.values())
    if total > 0:
        return {k: v / total for k, v in buckets.items() if v > 0 or k in {"low", "high"}}
    return {"low": 0.5, "high": 0.5}


class InputAgent:
    """Runs interpretable classification with optional dual-branch (text + physiological) fusion."""

    def __init__(
        self,
        artifact: LoadedModelArtifact | None,
        *,
        phys_artifact: LoadedModelArtifact | None = None,
        uncertainty_threshold: float = 0.55,
        top_k_attributions: int = 8,
    ) -> None:
        self.artifact = artifact
        self.phys_artifact = phys_artifact
        self.uncertainty_threshold = uncertainty_threshold
        self.top_k_attributions = top_k_attributions

    @property
    def is_ready(self) -> bool:
        return self.artifact is not None or self.phys_artifact is not None

    def set_artifact(self, artifact: LoadedModelArtifact | None) -> None:
        self.artifact = artifact

    def set_phys_artifact(self, artifact: LoadedModelArtifact | None) -> None:
        self.phys_artifact = artifact

    def _build_inference_row(
        self,
        artifact: LoadedModelArtifact,
        payload: HeterogeneousInput,
        raw_tabular: dict[str, float],
    ) -> tuple[pd.DataFrame, float, int]:
        bundle = artifact.bundle
        text_col: str | None = bundle.get("text_column")
        num_cols: list[str] = list(bundle.get("numeric_columns", []))
        cat_cols: list[str] = list(bundle.get("categorical_columns", []))

        row: dict[str, Any] = {}
        if text_col is not None:
            # Pass raw user prose to text classifiers so boilerplate NL signal
            # templates never pollute TF-IDF bag-of-words features.
            row[text_col] = payload.text

        present_numeric = 0
        for col in num_cols:
            if col in raw_tabular:
                row[col] = raw_tabular[col]
                present_numeric += 1
            else:
                row[col] = np.nan

        for col in cat_cols:
            row[col] = payload.behavioral.extra.get(col) if payload.behavioral else None

        missing_ratio = ((len(num_cols) - present_numeric) / len(num_cols)) if num_cols else 0.0
        return pd.DataFrame([row]), missing_ratio, present_numeric

    def _compute_attributions(
        self,
        artifact: LoadedModelArtifact,
        df_row: pd.DataFrame,
        pred_idx: int,
        n_classes: int,
        raw_tabular: dict[str, float],
        stress_tier: StressTier,
    ) -> list[FeatureAttribution]:
        pipeline = artifact.bundle["pipeline"]
        preprocessor = pipeline.named_steps["preprocess"]
        classifier = pipeline.named_steps["classifier"]

        coef_vec = _extract_linear_coef_vector(classifier, pred_idx, n_classes)
        if coef_vec is None:
            return []

        transformed = preprocessor.transform(df_row)
        arr = (
            transformed.toarray()[0]
            if sparse.issparse(transformed)
            else np.asarray(transformed, dtype=np.float64)[0]
        )

        if arr.shape[0] != coef_vec.shape[0]:
            return []

        contributions = arr * coef_vec
        non_zero_idx = np.where(np.abs(contributions) > 1e-8)[0]
        if non_zero_idx.size == 0:
            return []

        feature_names = list(preprocessor.get_feature_names_out())
        top_order = non_zero_idx[np.argsort(np.abs(contributions[non_zero_idx]))[::-1]][
            : self.top_k_attributions
        ]

        sign_flip = -1.0 if stress_tier == StressTier.LOW else 1.0
        attributions: list[FeatureAttribution] = []
        for idx in top_order:
            fname = str(feature_names[int(idx)])
            display_name, source, raw_val = _parse_feature_source(fname, raw_tabular)
            contrib_val = float(contributions[int(idx)])
            stress_aligned = contrib_val * sign_flip
            if stress_aligned > 0:
                direction: str = "increases_stress"
            elif stress_aligned < 0:
                direction = "decreases_stress"
            else:
                direction = "neutral"
            attributions.append(
                FeatureAttribution(
                    feature_name=display_name,
                    source=source,  # type: ignore[arg-type]
                    raw_value=raw_val,
                    contribution=round(contrib_val, 5),
                    direction=direction,  # type: ignore[arg-type]
                )
            )
        return attributions

    def _run_branch(
        self,
        artifact: LoadedModelArtifact,
        payload: HeterogeneousInput,
        raw_tabular: dict[str, float],
        *,
        require_numeric_overlap: bool = False,
    ) -> tuple[BranchPrediction, float]:
        t0 = time.perf_counter()
        branch = _branch_label(artifact)
        num_cols: list[str] = list(artifact.bundle.get("numeric_columns", []))
        df_row, missing_ratio, present_numeric = self._build_inference_row(
            artifact, payload, raw_tabular
        )

        if require_numeric_overlap and num_cols and present_numeric == 0:
            return (
                BranchPrediction(
                    branch=branch,  # type: ignore[arg-type]
                    model_id=artifact.metadata.model_id,
                    algorithm=artifact.metadata.algorithm,
                    status="skipped_missing_features",
                    skip_reason=(
                        f"Provided signals did not match any of the {len(num_cols)} expected "
                        f"features for {artifact.metadata.model_id} (e.g., {', '.join(num_cols[:4])})."
                    ),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                ),
                1.0,
            )

        pipeline = artifact.bundle["pipeline"]
        meta = artifact.metadata
        classes = [str(c) for c in pipeline.classes_]
        proba = np.asarray(pipeline.predict_proba(df_row)[0], dtype=np.float64)
        pred_idx = int(np.argmax(proba))
        predicted_label = classes[pred_idx]
        confidence = float(proba[pred_idx])
        entropy = _shannon_entropy(proba)
        stress_tier = meta.stress_tier_map.get(predicted_label, StressTier.UNKNOWN)

        attrs = self._compute_attributions(
            artifact=artifact,
            df_row=df_row,
            pred_idx=pred_idx,
            n_classes=len(classes),
            raw_tabular=raw_tabular,
            stress_tier=stress_tier,
        )
        return (
            BranchPrediction(
                branch=branch,  # type: ignore[arg-type]
                model_id=meta.model_id,
                algorithm=meta.algorithm,
                status="executed",
                predicted_label=predicted_label,
                stress_tier=stress_tier,
                probabilities={
                    cls: round(float(p), 6) for cls, p in zip(classes, proba, strict=True)
                },
                confidence=round(confidence, 6),
                entropy=round(entropy, 6),
                top_attributions=attrs,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            ),
            missing_ratio,
        )

    def run(self, payload: HeterogeneousInput) -> InputAgentResult:
        """Execute feature serialization, single/dual-branch classification, and attribution."""
        primary = self.artifact or self.phys_artifact
        if primary is None:
            raise ModelNotLoadedError(
                "No trained Input Agent classifier is loaded. Train a model first with "
                "`equimind train --data <path.csv> --label-col <col> --text-col <col>`."
            )

        start = time.perf_counter()
        serialized = serialize_heterogeneous_input(payload)
        raw_tabular = extract_tabular_dict(payload.physiological, payload.behavioral)

        branch_results: list[BranchPrediction] = []
        primary_pred, primary_missing_ratio = self._run_branch(
            primary,
            payload,
            raw_tabular,
            require_numeric_overlap=(primary.metadata.feature_mode == "tabular_only"),
        )
        branch_results.append(primary_pred)

        phys_pred: BranchPrediction | None = None
        if (
            self.phys_artifact is not None
            and self.phys_artifact.metadata.model_id != primary.metadata.model_id
        ):
            phys_pred, _ = self._run_branch(
                self.phys_artifact,
                payload,
                raw_tabular,
                require_numeric_overlap=True,
            )
            branch_results.append(phys_pred)

        executed = [b for b in branch_results if b.status == "executed"]
        if not executed:
            # All branches lacked matching features; fallback honestly to running primary with median imputation
            primary_pred, primary_missing_ratio = self._run_branch(
                primary, payload, raw_tabular, require_numeric_overlap=False
            )
            branch_results[0] = primary_pred
            executed = [primary_pred]

        fusion_applied = len(executed) >= 2
        if fusion_applied:
            # Inverse-entropy certainty-weighted late fusion across normalized StressTier probabilities
            raw_weights: list[float] = []
            tier_dists: list[dict[str, float]] = []
            art_map = {primary.metadata.model_id: primary}
            if self.phys_artifact is not None:
                art_map[self.phys_artifact.metadata.model_id] = self.phys_artifact

            for br in executed:
                art = art_map[br.model_id]
                n_cls = max(len(art.metadata.label_classes), 2)
                max_ent = math.log2(n_cls)
                norm_ent = (br.entropy or 0.0) / max_ent if max_ent > 0 else 1.0
                certainty = max(0.05, 1.0 - norm_ent)
                raw_weights.append(certainty)
                tier_dists.append(
                    _aggregate_by_tier(
                        art.metadata.label_classes, br.probabilities, art.metadata.stress_tier_map
                    )
                )

            w_sum = sum(raw_weights)
            norm_weights = [w / w_sum for w in raw_weights]
            fused_tiers: dict[str, float] = {}
            all_keys = sorted(set().union(*(d.keys() for d in tier_dists)))
            for k in all_keys:
                fused_tiers[k] = sum(
                    w * d.get(k, 0.0) for w, d in zip(norm_weights, tier_dists, strict=True)
                )

            for br, w in zip(executed, norm_weights, strict=True):
                br.weight = round(w, 4)

            ordered = sorted(fused_tiers.items(), key=lambda kv: kv[1], reverse=True)
            best_tier_key, confidence = ordered[0]
            proba_arr = np.asarray([fused_tiers[k] for k in all_keys], dtype=np.float64)
            entropy = _shannon_entropy(proba_arr)
            max_entropy = math.log2(max(len(all_keys), 2))
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
            stress_tier = StressTier(best_tier_key)
            predicted_label = best_tier_key
            probabilities = {k: round(float(v), 6) for k, v in fused_tiers.items()}
            # Combine top exact attributions from each active branch
            top_attrs: list[FeatureAttribution] = []
            for br in executed:
                top_attrs.extend(br.top_attributions[:5])
            model_id = "+".join(b.model_id for b in executed)
            algorithm = "entropy_weighted_late_fusion"
            fusion_method = "inverse_normalized_entropy_weighted_tier_fusion"
        else:
            only = executed[0]
            only.weight = 1.0
            meta = (
                primary.metadata
                if only.model_id == primary.metadata.model_id
                else (self.phys_artifact.metadata if self.phys_artifact else primary.metadata)
            )
            predicted_label = only.predicted_label or "unknown"
            stress_tier = only.stress_tier or StressTier.UNKNOWN
            probabilities = only.probabilities
            confidence = only.confidence or 0.0
            entropy = only.entropy or 0.0
            max_entropy = math.log2(max(len(probabilities), 2))
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
            top_attrs = only.top_attributions
            model_id = meta.model_id
            algorithm = meta.algorithm
            fusion_method = None

        reasons: list[str] = []
        if confidence < self.uncertainty_threshold:
            reasons.append(
                f"Low classifier confidence ({confidence:.2f} < {self.uncertainty_threshold:.2f})"
            )
        if norm_entropy > 0.95:
            reasons.append(f"High predictive entropy ({norm_entropy:.2f})")
        if not fusion_applied and primary_missing_ratio > 0.5:
            reasons.append(
                f"Missing {primary_missing_ratio * 100:.0f}% of tabular features expected by model"
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return InputAgentResult(
            model_id=model_id,
            model_version=primary.metadata.model_version,
            model_sha256=primary.metadata.artifact_sha256,
            algorithm=algorithm,
            predicted_label=predicted_label,
            stress_tier=stress_tier,
            probabilities=probabilities,
            confidence=round(confidence, 6),
            entropy=round(entropy, 6),
            is_uncertain=bool(reasons),
            uncertainty_reason="; ".join(reasons) if reasons else None,
            top_attributions=top_attrs,
            serialized_features=serialized,
            fusion_applied=fusion_applied,
            fusion_method=fusion_method,
            branch_results=branch_results,
            latency_ms=round(elapsed_ms, 3),
        )
