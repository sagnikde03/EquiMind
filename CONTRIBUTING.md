# Contributing to EquiMind

Thank you for contributing to EquiMind.

## Core Engineering Principles

1. **No fabricated data or outputs:** Do not commit synthetic datasets disguised as real benchmarks, hardcoded evaluation metrics, or mock LLM fallback responses in production code.
2. **Independent auditability:** Keep deterministic safety checks, classical classification, contextual reasoning, routing policy, and natural-language generation cleanly separated and traceable.
3. **Strict quality gates:** Every pull request must pass linting, formatting, strict typechecking, tests, and the frontend production build.

## Development Workflow

```bash
# Install backend + dev tools and frontend dependencies
make dev-install

# Run checks before opening a pull request
make lint
make typecheck
make test
make build
```

## Pull Request Checklist

- Include unit or integration tests (using isolated `tmp_path` fixtures and `respx` for HTTP wire tests).
- Update documentation if environment variables, CLI flags, or API endpoints change.
- Ensure no `.env` files, API keys, raw datasets, or generated model binaries are staged in git.
