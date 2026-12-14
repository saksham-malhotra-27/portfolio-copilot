# Portfolio Copilot

A terminal chat agent, built with LangGraph, for researching Indian mutual funds and stocks. It fetches price history, computes returns and risk (CAGR, volatility, max drawdown, rolling returns), and explains the numbers. It is not financial advice.

## Run

```bash
# .env: DATABASE_URL=postgresql://postgres:postgres@localhost:5432/portfolio
#       GOOGLE_API_KEY=... (or ANTHROPIC_API_KEY=...)
docker compose up -d db
uv sync
uv run portfolio-copilot   # --provider anthropic | --model NAME | --thread ID
```

Or run everything in Docker with `docker compose run --rm agent`.

Other settings are grouped and optional, set with `__` between names, for example `EMBEDDING__TYPE=gemini` or `LLM__MODEL=...`. See `src/portfolio_copilot/config.py`.

Ingest SEBI circulars for search (needs Ollama running locally): `uv run ingest-circulars --limit 5`.
Measure search quality on the golden questions: `uv run evaluate-retrieval`.

## Test

```bash
uv run pytest -m "not integration"   # unit tests, no network needed
uv run pytest -m integration         # needs Postgres and internet
```
