"""Typer CLI for training, inspecting, evaluating, and serving EquiMind."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from equimind.agents.input_agent import InputAgent
from equimind.config import get_settings
from equimind.db.repository import save_evaluation_report, upsert_model_metadata
from equimind.db.session import Database
from equimind.domain.schemas import HeterogeneousInput
from equimind.eval.benchmark import run_classifier_vs_zeroshot_benchmark
from equimind.llm.providers import build_llm_client
from equimind.ml.datasets import FeatureMode, load_tabular_text_dataset
from equimind.ml.registry import ModelRegistry
from equimind.ml.trainer import AlgorithmName, train_and_register_classifier

app = typer.Typer(
    name="equimind",
    help="EquiMind hybrid multi-agent stress-aware support toolkit.",
    no_args_is_help=True,
)
console = Console()


@app.command("train")
def train_cmd(
    data: Path = typer.Option(..., "--data", help="Path to real CSV or JSONL dataset."),
    label_col: str = typer.Option(..., "--label-col", help="Target stress label column name."),
    text_col: str | None = typer.Option(None, "--text-col", help="Text column name (if present)."),
    group_col: str | None = typer.Option(
        None, "--group-col", help="Optional subject/group column for leak-free splitting."
    ),
    numeric_cols: str | None = typer.Option(
        None, "--numeric-cols", help="Comma-separated numeric feature columns (optional)."
    ),
    feature_mode: FeatureMode = typer.Option(
        "multimodal", "--feature-mode", help="text_only | tabular_only | multimodal"
    ),
    algorithm: AlgorithmName = typer.Option(
        "logistic_regression",
        "--algorithm",
        help="logistic_regression | linear_svc_calibrated | sgd_log_loss",
    ),
    c_reg: float = typer.Option(1.0, "--c-reg", help="Inverse regularization strength."),
    test_size: float = typer.Option(0.2, "--test-size", help="Held-out test split fraction."),
    cv_folds: int = typer.Option(5, "--cv-folds", help="Cross-validation folds on training split."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    dataset_name: str | None = typer.Option(None, "--name", help="Human-readable dataset name."),
    model_id: str | None = typer.Option(None, "--model-id", help="Explicit model ID override."),
    class_weight: Literal["balanced", "none"] = typer.Option(
        "balanced", "--class-weight", help="Class weighting strategy."
    ),
) -> None:
    """Train, cross-validate, evaluate, and register an interpretable Input Agent classifier."""
    settings = get_settings()
    settings.ensure_directories()

    parsed_numeric = (
        [c.strip() for c in numeric_cols.split(",") if c.strip()] if numeric_cols else None
    )
    dataset = load_tabular_text_dataset(
        data,
        label_column=label_col,
        text_column=text_col,
        numeric_columns=parsed_numeric,
        group_column=group_col,
        dataset_name=dataset_name,
        feature_mode=feature_mode,
    )

    outcome = train_and_register_classifier(
        dataset,
        output_root=settings.model_dir,
        algorithm=algorithm,
        c_reg=c_reg,
        test_size=test_size,
        cv_folds=cv_folds,
        random_seed=seed,
        class_weight=None if class_weight == "none" else "balanced",
        model_id=model_id,
    )

    db = Database(settings.database_url)
    db.create_schema()
    with db.session() as session:
        upsert_model_metadata(session, outcome.metadata)
    db.dispose()

    tm = outcome.metadata.test_metrics
    cvm = outcome.metadata.cv_metrics
    console.print(f"[green]Registered model:[/green] {outcome.metadata.model_id}")
    console.print(f"  Algorithm:       {outcome.metadata.algorithm}")
    console.print(f"  Split strategy:  {outcome.metadata.split_strategy}")
    console.print(f"  Dataset SHA-256: {outcome.metadata.dataset_sha256[:16]}...")
    console.print(f"  Artifact SHA-256:{outcome.metadata.artifact_sha256[:16]}...")
    console.print(
        f"  CV Macro F1:     {cvm.get('mean_macro_f1')} ± {cvm.get('std_macro_f1')} "
        f"(folds={cvm.get('n_splits')})"
    )
    console.print(
        f"  Test Macro F1:   [bold]{tm['macro_f1']}[/bold] | Accuracy: {tm['accuracy']} | "
        f"Balanced Acc: {tm['balanced_accuracy']} | ECE: {tm.get('ece')}"
    )


@app.command("models")
def list_models_cmd() -> None:
    """List all registered trained classifier artifacts."""
    settings = get_settings()
    registry = ModelRegistry(settings.model_dir)
    models = registry.list_models()
    if not models:
        console.print("[yellow]No trained models found in[/yellow]", settings.model_dir)
        return

    table = Table(title="Registered Input Agent Classifiers")
    table.add_column("Model ID", style="cyan")
    table.add_column("Algorithm")
    table.add_column("Mode")
    table.add_column("Dataset")
    table.add_column("Test Macro F1", justify="right")
    table.add_column("ECE", justify="right")
    for m in models:
        table.add_row(
            m.model_id,
            m.algorithm,
            m.feature_mode,
            m.dataset_name,
            str(m.test_metrics.get("macro_f1", "n/a")),
            str(m.test_metrics.get("ece", "n/a")),
        )
    console.print(table)


@app.command("classify")
def classify_cmd(
    text: str = typer.Argument(..., help="User message to classify."),
    model_id: str | None = typer.Option(None, "--model-id", help="Model ID (defaults to latest)."),
) -> None:
    """Run Input Agent classification and print exact signed attributions."""
    settings = get_settings()
    registry = ModelRegistry(settings.model_dir)
    artifact = registry.load_model(model_id)
    agent = InputAgent(artifact, uncertainty_threshold=settings.uncertainty_threshold)
    result = agent.run(HeterogeneousInput(text=text))
    console.print_json(data=result.model_dump(mode="json"))


@app.command("eval-compare")
def eval_compare_cmd(
    data: Path = typer.Option(..., "--data", help="Path to real CSV/JSONL dataset."),
    label_col: str = typer.Option(..., "--label-col", help="Target label column."),
    text_col: str | None = typer.Option(None, "--text-col", help="Text column name."),
    group_col: str | None = typer.Option(None, "--group-col", help="Optional group column."),
    feature_mode: FeatureMode = typer.Option("multimodal", "--feature-mode"),
    model_id: str | None = typer.Option(
        None, "--model-id", help="Registered model ID to evaluate."
    ),
    max_samples: int | None = typer.Option(
        None, "--max-samples", help="Cap test samples to control real LLM API cost."
    ),
    test_size: float = typer.Option(0.2, "--test-size"),
    full_test_file: bool = typer.Option(
        False,
        "--full-test-file",
        help="Evaluate on the entire CSV/JSONL (e.g. official external test split).",
    ),
    seed: int = typer.Option(42, "--seed"),
    concurrency: int = typer.Option(4, "--concurrency"),
    save_json: Path | None = typer.Option(None, "--out", help="Optional JSON output path."),
) -> None:
    """Compare trained classical classifier vs. real zero-shot LLM on the same test split."""
    settings = get_settings()
    settings.ensure_directories()

    dataset = load_tabular_text_dataset(
        data,
        label_column=label_col,
        text_column=text_col,
        group_column=group_col,
        feature_mode=feature_mode,
    )
    registry = ModelRegistry(settings.model_dir)
    artifact = registry.load_model(model_id)
    if artifact is None:
        console.print("[red]No trained model found. Run `equimind train` first.[/red]")
        raise typer.Exit(code=1)

    llm_client = build_llm_client(settings)
    report = asyncio.run(
        run_classifier_vs_zeroshot_benchmark(
            dataset=dataset,
            artifact=artifact,
            llm_client=llm_client,
            llm_model=settings.resolved_judge_model,
            test_size=test_size,
            random_seed=seed,
            max_samples=max_samples,
            concurrency=concurrency,
            eval_entire_file=full_test_file,
        )
    )

    cls_f1 = report["classifier"]["metrics"]["macro_f1"]
    llm_f1 = report["zero_shot_llm"]["metrics"]["macro_f1"]
    mcnemar_obj = report["comparison"]["mcnemar_exact_test"]
    p_val = mcnemar_obj["exact_p_value"] if mcnemar_obj else None
    err_count = report["zero_shot_llm"]["errors"]
    summary = (
        f"Dataset={dataset.dataset_name} (n={report['dataset']['test_samples']}, status={report['status']}): "
        f"{artifact.metadata.algorithm} macro_f1={cls_f1} vs "
        f"zero-shot {settings.llm_provider}/{settings.resolved_judge_model} macro_f1={llm_f1} "
        f"(errors={err_count}, McNemar p={p_val})."
    )

    db = Database(settings.database_url)
    db.create_schema()
    with db.session() as session:
        save_evaluation_report(
            session,
            report_id=report["report_id"],
            report_type=report["report_type"],
            title=f"{dataset.dataset_name}: {artifact.metadata.algorithm} vs zero-shot {settings.resolved_judge_model}",
            dataset_sha256=dataset.dataset_sha256,
            summary_text=summary,
            report_json=report,
        )
    db.dispose()

    out_path = save_json or (settings.reports_dir / f"{report['report_id']}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    console.print("[green]Evaluation complete:[/green]", summary)
    console.print(f"Saved report JSON to {out_path}")


@app.command("serve")
def serve_cmd(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the EquiMind FastAPI server."""
    settings = get_settings()
    uvicorn.run(
        "equimind.api.app:create_app",
        factory=True,
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
