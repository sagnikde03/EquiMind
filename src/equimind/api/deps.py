"""Application container and FastAPI dependency injection."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request, status

from equimind.agents.input_agent import InputAgent
from equimind.agents.judge_agent import JudgeAgent
from equimind.agents.orchestrator import EquiMindOrchestrator
from equimind.agents.output_agent import OutputAgent
from equimind.config import Settings
from equimind.db.repository import upsert_model_metadata
from equimind.db.session import Database
from equimind.exceptions import LLMNotConfiguredError
from equimind.llm.providers import build_llm_client
from equimind.ml.registry import ModelRegistry


@dataclass
class AppContainer:
    settings: Settings
    db: Database
    registry: ModelRegistry
    input_agent: InputAgent
    judge_agent: JudgeAgent | None
    output_agent: OutputAgent | None
    orchestrator: EquiMindOrchestrator
    llm_configured: bool


def build_container(settings: Settings) -> AppContainer:
    """Initialize DB, model registry, Input Agent, and optional real LLM agents."""
    settings.ensure_directories()
    db = Database(settings.database_url)
    db.create_schema()

    registry = ModelRegistry(settings.model_dir)
    manifests = registry.list_models()
    loaded_artifact = None
    loaded_phys_artifact = None

    if settings.active_model_id:
        loaded_artifact = registry.load_model(settings.active_model_id)
    else:
        text_candidates = [m for m in manifests if m.feature_mode in {"text_only", "multimodal"}]
        if text_candidates:
            loaded_artifact = registry.load_model(text_candidates[0].model_id)
        elif manifests:
            loaded_artifact = registry.load_model(manifests[0].model_id)

    phys_candidates = [m for m in manifests if m.feature_mode == "tabular_only"]
    if phys_candidates and (
        loaded_artifact is None or phys_candidates[0].model_id != loaded_artifact.metadata.model_id
    ):
        loaded_phys_artifact = registry.load_model(phys_candidates[0].model_id)

    with db.session() as session:
        for meta in manifests:
            upsert_model_metadata(session, meta)

    input_agent = InputAgent(
        loaded_artifact,
        phys_artifact=loaded_phys_artifact,
        uncertainty_threshold=settings.uncertainty_threshold,
    )

    judge_agent: JudgeAgent | None = None
    output_agent: OutputAgent | None = None
    llm_configured = False
    try:
        llm_client = build_llm_client(settings)
        judge_agent = JudgeAgent(
            llm_client=llm_client,
            model_name=settings.resolved_judge_model,
            temperature=settings.llm_temperature,
        )
        output_agent = OutputAgent(
            llm_client=llm_client,
            model_name=settings.resolved_output_model,
            temperature=settings.output_temperature,
        )
        llm_configured = True
    except LLMNotConfiguredError:
        llm_configured = False

    orchestrator = EquiMindOrchestrator(
        input_agent=input_agent,
        judge_agent=judge_agent,
        output_agent=output_agent,
        require_classifier=True,
    )

    return AppContainer(
        settings=settings,
        db=db,
        registry=registry,
        input_agent=input_agent,
        judge_agent=judge_agent,
        output_agent=output_agent,
        orchestrator=orchestrator,
        llm_configured=llm_configured,
    )


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Enforce X-API-Key authentication whenever EQUIMIND_API_KEY is configured."""
    container = get_container(request)
    expected = container.settings.api_key
    if expected is None:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
