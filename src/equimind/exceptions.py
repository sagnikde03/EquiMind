"""Custom domain exceptions for explicit, honest failure handling."""

from __future__ import annotations


class EquiMindError(Exception):
    """Base exception for all EquiMind domain errors."""

    def __init__(
        self, message: str, *, code: str = "equimind_error", status_code: int = 500
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ModelNotLoadedError(EquiMindError):
    """Raised when inference is requested without a trained classifier artifact."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_not_loaded", status_code=503)


class ModelArtifactError(EquiMindError):
    """Raised when a model artifact is missing, corrupted, or fails checksum verification."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_artifact_error", status_code=500)


class LLMNotConfiguredError(EquiMindError):
    """Raised when an LLM call is attempted without valid provider credentials."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="llm_not_configured", status_code=503)


class LLMProviderError(EquiMindError):
    """Raised when an upstream LLM provider call fails after retries."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="llm_provider_error", status_code=502)


class LLMValidationError(EquiMindError):
    """Raised when an LLM response fails strict schema validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="llm_schema_validation_error", status_code=502)


class DatasetValidationError(EquiMindError):
    """Raised when an uploaded or referenced dataset does not satisfy the schema."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="dataset_validation_error", status_code=422)
