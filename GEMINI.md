# Antigravity Root Rules

Source of truth: [AGENTS.md](./AGENTS.md) and [docs/CHECKPOINT.md](./docs/CHECKPOINT.md).
Workflow skill: `.agents/skills/dev-workflow/SKILL.md`.
Domain rules: `.agents/rules/bsim-bulk.md`, `.agents/rules/python-style.md`.

- Read target modules and tests before editing.
- Run `ruff check .`, `ruff format --check .`, `mypy src tests`, and `pytest` after every change.

# Cloud Run Deployment Rules
- Bind the HTTP server to 0.0.0.0 and read PORT from environment variables (default 8080).
- Keep the app stateless; do not rely on local container disk across restarts.
- Include a /healthz route returning HTTP 200.
- Use the official google-genai SDK and read GEMINI_API_KEY from environment variables; never hardcode keys.
- Include a clean Dockerfile and requirements.txt.
