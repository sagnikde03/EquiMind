#!/usr/bin/env python3
"""Run a real head-to-head benchmark: WESAD classical linear model vs. zero-shot LLM.

Uses strictly held-out WESAD subjects from `group_shuffle_split(subject_id)` and converts
each window's physiological summary stats into structured natural-language descriptions
via EquiMind's deterministic serializer before calling the configured LLM provider.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from equimind.config import get_settings
from equimind.db.repository import save_evaluation_report
from equimind.db.session import Database
from equimind.eval.benchmark import run_classifier_vs_zeroshot_benchmark
from equimind.llm.providers import build_llm_client
from equimind.ml.datasets import load_tabular_text_dataset
from equimind.ml.registry import ModelRegistry


async def main() -> None:
    settings = get_settings()
    settings.ensure_directories()

    csv_path = Path("data/raw/wesad/wesad_features.csv")
    ds = load_tabular_text_dataset(
        csv_path,
        label_column="label",
        group_column="subject_id",
        feature_mode="tabular_only",
        dataset_name="wesad_e4",
    )
    registry = ModelRegistry(settings.model_dir)
    artifact = registry.load_model("wesad_logreg_phys")
    if artifact is None:
        raise RuntimeError("Train `wesad_logreg_phys` first.")

    llm_client = build_llm_client(settings)
    report = await run_classifier_vs_zeroshot_benchmark(
        dataset=ds,
        artifact=artifact,
        llm_client=llm_client,
        llm_model=settings.resolved_judge_model,
        test_size=0.2,
        random_seed=42,
        max_samples=20,
        concurrency=2,
    )

    cls_f1 = report["classifier"]["metrics"]["macro_f1"]
    llm_f1 = report["zero_shot_llm"]["metrics"]["macro_f1"]
    errs = report["zero_shot_llm"]["errors"]
    mcn = report["comparison"].get("mcnemar_exact_test")
    p_val = mcn["exact_p_value"] if mcn else None
    summary = (
        f"WESAD serialized physiological windows (n={report['dataset']['test_samples']}, "
        f"status={report['status']}): wesad_logreg_phys macro_f1={cls_f1} vs "
        f"zero-shot {settings.llm_provider}/{settings.resolved_judge_model} macro_f1={llm_f1} "
        f"(errors={errs}, McNemar p={p_val})."
    )

    import json

    out_path = settings.reports_dir / f"{report['report_id']}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    db = Database(settings.database_url)
    db.create_schema()
    with db.session() as session:
        save_evaluation_report(
            session,
            report_id=report["report_id"],
            report_type="wesad_classifier_vs_zeroshot_llm",
            title=f"WESAD Serialized Signals (n=20): logistic_regression vs zero-shot {settings.resolved_judge_model}",
            dataset_sha256=ds.dataset_sha256,
            summary_text=summary,
            report_json=report,
        )
    db.dispose()

    print(summary)
    print("Saved:", out_path)


if __name__ == "__main__":
    asyncio.run(main())
