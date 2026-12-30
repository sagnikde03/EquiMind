"""Versioned model artifact registry with strict SHA-256 integrity verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from equimind.domain.schemas import ModelMetadata
from equimind.exceptions import ModelArtifactError
from equimind.ml.datasets import compute_file_sha256


@dataclass
class LoadedModelArtifact:
    metadata: ModelMetadata
    bundle: dict[str, Any]
    model_dir: Path


class ModelRegistry:
    """Filesystem-backed versioned classifier registry with integrity checks."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir

    def list_models(self) -> list[ModelMetadata]:
        """List all registered model manifests ordered newest first."""
        if not self.root_dir.exists():
            return []
        manifests: list[ModelMetadata] = []
        for meta_path in self.root_dir.glob("*/metadata.json"):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                manifests.append(ModelMetadata.model_validate(raw))
            except Exception:
                continue
        manifests.sort(key=lambda m: m.created_at, reverse=True)
        return manifests

    def load_model(self, model_id: str | None = None) -> LoadedModelArtifact | None:
        """Load a specific model artifact or the newest available model with checksum check."""
        manifests = self.list_models()
        if not manifests:
            return None

        if model_id is None:
            selected = manifests[0]
        else:
            matches = [m for m in manifests if m.model_id == model_id]
            if not matches:
                raise ModelArtifactError(
                    f"Model artifact '{model_id}' not found in {self.root_dir}"
                )
            selected = matches[0]

        model_dir = self.root_dir / selected.model_id
        artifact_path = model_dir / selected.artifact_filename
        if not artifact_path.exists():
            raise ModelArtifactError(f"Artifact binary missing: {artifact_path}")

        actual_sha = compute_file_sha256(artifact_path)
        if actual_sha != selected.artifact_sha256:
            raise ModelArtifactError(
                f"SHA-256 verification failed for '{selected.model_id}': "
                f"expected {selected.artifact_sha256}, got {actual_sha}"
            )

        bundle: dict[str, Any] = joblib.load(artifact_path)
        return LoadedModelArtifact(metadata=selected, bundle=bundle, model_dir=model_dir)
