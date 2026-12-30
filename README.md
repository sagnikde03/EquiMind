# EquiMind

**EquiMind** is a production-grade, auditable **hybrid multi-agent architecture** for stress-aware conversational support. It separates structured stress classification from semantic LLM reasoning, deterministic routing policy, and response generation so every component can be independently inspected, calibrated, benchmarked, and deployed.

---

## Architecture

```text
Heterogeneous Input (text + optional physiological & behavioral signals + context tags)
  │
  ├─► Stage 0: Deterministic Safety Gate (non-LLM rule check)
  │              └─► immediate escalation with verified crisis helplines
  │
  ├─► Agent 1: Input Agent (dual-branch interpretable classical classifiers)
  │              ├─► Text branch (TF-IDF + linear model; raw text only to avoid template leakage)
  │              ├─► Physiological branch (tabular linear model when sensor features match)
  │              ├─► Inverse-normalized-entropy weighted late fusion when both branches execute
  │              ├─► exact signed linear attributions (coef_i · x_i) & uncertainty flag
  │              └─► deterministic physiological/behavioral -> natural-language serializer
  │
  ├─► Agent 2: Judge Agent (structured LLM contextual reasoning + session history)
  │              ├─► emotional cues, stressors, risk level & classifier agreement check
  │              └─► deterministic routing policy
  │                    (conditioned vs. unconditioned ablation modes)
  │
  └─► Agent 3: Output Agent (strategy-conditioned LLM response generation + history)
                 ├─► distinct response strategy template per route
                 └─► post-generation safety & medical-claim checks
```

### Core Capabilities

- **Multi-turn conversational support:** Persistent sessions pass recent conversation history into the Judge and Output agents, tracking turn-by-turn stress tier trajectories.
- **Dual-branch interpretable classification:** Runs both a text classifier and a physiological classifier together when matching sensor features are provided, reporting per-branch weights, probabilities, and exact linear attributions. When sensor inputs do not match the physiological model's schema, that branch explicitly skips (`skipped_missing_features`) instead of fabricating values.
- **Classifier-conditioned routing & disagreement detection:** Deterministic policy rules support `conditioned` and `unconditioned` modes, enabling statistical tracking of routing distribution shifts (Jensen-Shannon divergence and Chi-square test). When the Judge Agent detects domain shift or low classifier confidence, routing shifts to `clarifying_inquiry`.
- **Pilot user-study feedback module:** Optional per-turn 1–5 ratings (satisfaction, helpfulness, empathy, perceived relevance) stored alongside routing mode and exportable as CSV.
- **Zero fabricated outputs:** No synthetic bundled datasets, no hardcoded metrics, and no mock LLM responses. Missing classifier artifacts or LLM credentials return explicit HTTP `503` errors (`model_not_loaded` / `llm_not_configured`).

---

## Verified Benchmark Results (Real Public Datasets)

All results below were generated directly by this codebase on real public datasets (zero synthetic evaluation data). Exact JSON reports with SHA-256 dataset/artifact hashes are produced under `artifacts/reports/` (gitignored) when you reproduce the commands below.

### 1. Dreaddit (Text — Turcan & McKeown, 2019)

Split: `dreaddit-train.csv` (`n=2,838`, leak-free `group_shuffle_split(post_id)`) evaluated on the **official unseen `dreaddit-test.csv` (`n=715`)**:

| Model | Algorithm | Macro F1 | Accuracy | Balanced Acc | ROC-AUC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dreaddit_logreg_text` | `logistic_regression` | **0.7230** | 0.7245 | 0.7229 | **0.8183** | 0.1791 | 0.0589 |
| `dreaddit_linsvc_text` | `linear_svc_calibrated` | 0.7148 | 0.7175 | 0.7151 | 0.8173 | **0.1759** | **0.0268** |

- Paired comparison (`linsvc` vs. `logreg`): exact McNemar `p = 0.3833` (95% bootstrap CI `[-0.0216, +0.0039]`).

### 2. WESAD (Wearable Physiological — Schmidt et al., ICMI 2018)

Source: `LouisSimon/wesad-parquet` (`wesad_4_3_120.parquet`, **11,044 4-second Empatica E4 windows**, **15 subjects**; `no_stress`: 7,722, `stress`: 3,322). Full **15-subject Leave-One-Subject-Out (LOSO)** evaluation with `logistic_regression`:

| Evaluation | Macro F1 | Accuracy | Balanced Acc | ROC-AUC | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled LOSO (`n=11,044`) | **0.8754** | 0.8928 | 0.8845 | **0.9408** | **0.0350** |
| Mean per-subject (15 subjects) | **0.8788 ± 0.1585** | — | — | — | — |

Per-subject Macro F1 range: `0.4208` (min) to `1.0000` (max).

### 3. Classical vs. Zero-Shot LLM (`gemini-3.5-flash-lite`)

Small stratified runs executed against a live free-tier Gemini API key (`partial_errors` due to HTTP 429 rate limits are reported transparently alongside completed-only subsets):

| Dataset (Held-out Subset) | Classical Macro F1 | Zero-Shot Gemini (All Rows) | Gemini Completed-Only | HTTP 429 Errors | McNemar `p` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dreaddit (`n=40`) | 0.7494 | 0.6081 | 22/30 acc (73.3%) | 10 | 0.0768 (all 40) |
| WESAD serialized NL (`n=20`) | 1.0000* | 0.6117 | 0.7544 F1 (`n=14`) | 6 | 0.0039 (all 20) / 0.25 (`n=14`) |

*\*Note: This 20-window WESAD subset came from an easier 3-subject held-out split; use the 15-subject LOSO Macro F1 (**0.8754**) as the representative physiological metric.*

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **API & Orchestration** | Python 3.12, FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2.0, structlog, httpx, Typer + Rich |
| **ML & Evaluation** | scikit-learn (`ColumnTransformer`, TF-IDF, `StandardScaler`, `CalibratedClassifierCV`), scipy (exact McNemar test, Chi-square, Jensen-Shannon divergence), joblib with SHA-256 verification |
| **LLM Providers** | Google Gemini, OpenAI, Anthropic, and any OpenAI-compatible server (strict JSON schema validation, `Retry-After`-aware backoff, SHA-256 prompt/response auditing) |
| **Database** | PostgreSQL 16 (production Compose stack) / SQLite (standalone CLI & dev) |
| **Frontend** | React 19, TypeScript 5.7, Vite 6, Tailwind CSS v4, Recharts, Lucide Icons |
| **Deployment & CI** | Multi-stage Dockerfiles, Nginx reverse proxy with security headers, Docker Compose, GitHub Actions |

---

## Repository Layout

```text
.
├── src/equimind/
│   ├── agents/          # Input Agent (dual-branch fusion), Judge Agent, Output Agent, Routing, Orchestrator
│   ├── api/             # FastAPI app factory, routes, dependencies, response schemas
│   ├── db/              # SQLAlchemy 2.0 models (traces, models, eval reports, feedback), repository
│   ├── domain/          # Shared Pydantic v2 schemas and enums
│   ├── eval/            # Classical vs. zero-shot LLM benchmark runner & routing-shift analytics
│   ├── features/        # Deterministic physiological/behavioral -> natural-language serializer
│   ├── llm/             # Multi-provider async HTTP clients & versioned prompt templates
│   ├── ml/              # Dataset loaders, leak-free splitting, trainer, metrics, SHA-256 registry
│   ├── safety/          # Deterministic crisis & post-generation guardrails
│   ├── cli.py           # Typer CLI (train, models, classify, eval-compare, serve)
│   └── config.py        # Typed environment configuration
├── frontend/            # React 19 + TypeScript + Vite dashboard (Chat + X-Ray, Audit, Eval Charts)
├── scripts/
│   ├── download_dreaddit.sh       # Fetch official Dreaddit dataset into data/raw/dreaddit/
│   ├── prepare_wesad_features.py  # Extract tabular features from WESAD Empatica E4 Parquet
│   └── eval_wesad_zeroshot.py     # Paired WESAD classical vs. zero-shot LLM benchmark
├── tests/               # Unit, wire-protocol (respx), dual-branch fusion, and API E2E tests
├── Dockerfile.backend   # Multi-stage non-root API image
├── Dockerfile.frontend  # Multi-stage Nginx static + reverse-proxy image
├── docker-compose.yml   # Full stack: PostgreSQL 16 + API + Nginx Web UI
└── .github/workflows/   # CI pipeline (ruff, strict mypy, pytest, TypeScript, Vite build)
```

---

## Quick Start

### 1. Clone and configure environment

```bash
git clone https://github.com/sagnikde03/EquiMind.git
cd EquiMind
cp .env.example .env
```

Edit `.env` to set:
- `POSTGRES_PASSWORD` — strong database password (for Docker Compose)
- `EQUIMIND_API_KEY` — API key protecting `/api/v1/*` routes (`openssl rand -hex 32`)
- `EQUIMIND_CORS_ORIGINS` — your deployed frontend origin (comma-separated)
- LLM credentials matching `EQUIMIND_LLM_PROVIDER` (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_COMPATIBLE_BASE_URL`)

### 2. Install CLI & train real Input Agent models

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[wesad]"

# Text branch: download official Dreaddit and train with post-grouped splitting
./scripts/download_dreaddit.sh
equimind train \
  --data data/raw/dreaddit/dreaddit-train.csv \
  --label-col label \
  --text-col text \
  --group-col post_id \
  --feature-mode text_only \
  --algorithm linear_svc_calibrated \
  --c-reg 0.5 \
  --cv-folds 5 \
  --name dreaddit \
  --model-id dreaddit_linsvc_text

# Physiological branch: convert WESAD Empatica E4 Parquet and train with subject-grouped splitting
python scripts/prepare_wesad_features.py \
  --input data/raw/wesad/wesad_4_3_120.parquet \
  --output data/raw/wesad/wesad_features.csv

equimind train \
  --data data/raw/wesad/wesad_features.csv \
  --label-col label \
  --group-col subject_id \
  --feature-mode tabular_only \
  --algorithm logistic_regression \
  --cv-folds 5 \
  --name wesad_e4 \
  --model-id wesad_logreg_phys
```

### 3. Deploy with Docker Compose

```bash
docker compose up --build -d
```

- **Web UI & API Gateway:** served by Nginx on port `${WEB_BIND_PORT:-80}` (proxies `/api/` to `api:8000`)
- **Database:** PostgreSQL 16 with persistent volume `pgdata`
- **Artifacts & Data:** mounted from `./artifacts` and `./data`
- **TLS:** place your reverse proxy, load balancer, or ingress controller in front of the `web` service for HTTPS termination.

Verify deployment health:

```bash
curl -fsS https://<YOUR_DOMAIN>/api/v1/health
```

If deploying the frontend separately from the API, set `VITE_API_BASE_URL=https://<API_DOMAIN>` at frontend build time and configure `EQUIMIND_CORS_ORIGINS=https://<FRONTEND_DOMAIN>` on the API.

---

## CLI & Evaluation Commands

```bash
# List registered models and metrics
equimind models

# Standalone Input Agent inference + exact linear attributions
equimind classify "<user message>"

# Paired classical vs. zero-shot LLM benchmark on an external test file
equimind eval-compare \
  --data data/raw/dreaddit/dreaddit-test.csv \
  --label-col label \
  --text-col text \
  --feature-mode text_only \
  --model-id dreaddit_linsvc_text \
  --full-test-file \
  --max-samples 100 \
  --concurrency 2

# WESAD serialized physiological zero-shot benchmark
python scripts/eval_wesad_zeroshot.py

# Run the FastAPI server directly
equimind serve
```

---

## API Reference

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Public | DB status, dual-branch model readiness, LLM config status |
| `POST` | `/api/v1/support/analyze` | `X-API-Key` | Full multi-turn pipeline (`conditioned` or `unconditioned`) |
| `POST` | `/api/v1/input-agent/classify` | `X-API-Key` | Standalone Input Agent (single or dual-branch fusion) |
| `GET` | `/api/v1/sessions` | `X-API-Key` | List persisted multi-turn sessions |
| `GET` | `/api/v1/sessions/{session_id}/turns` | `X-API-Key` | Ordered turn history for a session |
| `POST` | `/api/v1/feedback` | `X-API-Key` | Save 1–5 pilot-study participant ratings for a trace |
| `GET` | `/api/v1/feedback/summary` | `X-API-Key` | Aggregate ratings overall and by routing mode |
| `GET` | `/api/v1/feedback/export.csv` | `X-API-Key` | Export pilot-study ratings as CSV |
| `GET` | `/api/v1/models` | `X-API-Key` | List registered versioned classifier artifacts |
| `POST` | `/api/v1/models/{model_id}/activate` | `X-API-Key` | Activate `text`, `physiological`, or `auto` branch model |
| `GET` | `/api/v1/audit/traces` | `X-API-Key` | Paginated audit traces with mode/strategy filters |
| `GET` | `/api/v1/audit/traces/{trace_id}` | `X-API-Key` | Complete JSON trace replay |
| `GET` | `/api/v1/audit/summary` | `X-API-Key` | Aggregate latency, escalation, and agreement stats |
| `GET` | `/api/v1/eval/reports` | `X-API-Key` | Persisted evaluation reports |
| `GET` | `/api/v1/eval/routing-shift` | `X-API-Key` | Live JS divergence & Chi-square across routing modes |

---

## Development & Quality Checks

```bash
make dev-install   # Install backend dev deps + frontend packages
make lint          # ruff check & format check
make typecheck     # mypy --strict on src/
make test          # pytest suite (isolated tmp_path fixtures & respx)
make build         # TypeScript check & Vite production bundle
```

---

## Disclaimer & License

**Clinical disclaimer:** EquiMind is a research and engineering platform for stress-aware conversational support. It is **not** a medical device, diagnostic tool, or substitute for licensed mental health care or emergency services.

See [SECURITY.md](SECURITY.md) for security and disclosure policies, [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines, and [LICENSE](LICENSE) (MIT).
