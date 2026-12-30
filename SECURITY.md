# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in EquiMind, please do **not** open a public issue with exploit details or exposed secrets. Instead, report it privately through GitHub Security Advisories for this repository so maintainers can verify and patch the issue before disclosure.

## Secrets & Credentials

- Never commit `.env` files, LLM API keys, database passwords, or `EQUIMIND_API_KEY` values.
- `.env` is ignored by `.gitignore`; only `.env.example` (containing blank placeholders) belongs in version control.
- Always enable `EQUIMIND_API_KEY` and terminate TLS behind a reverse proxy when exposing the API on a public network.
- Rotate any API key immediately if it is accidentally pasted into logs, issues, commits, or screenshots.

## Data Privacy & Artifact Integrity

- EquiMind stores SHA-256 hashes of input text (`input_text_sha256`), prompts, and raw LLM responses alongside structured audit traces. Avoid logging raw user PII externally when deploying in regulated environments.
- Every trained `joblib` classifier artifact is verified against its manifest SHA-256 digest before deserialization. Only load model artifacts from trusted sources.

## Clinical Safety Notice

EquiMind is **not** a medical device, diagnostic service, or emergency care system. Deterministic crisis guardrails provide verified helpline referrals when high-risk phrases are detected, but automated screening cannot guarantee detection of all crisis situations.
