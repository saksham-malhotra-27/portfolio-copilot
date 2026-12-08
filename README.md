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

## Test

```bash
uv run pytest -m "not integration"   # unit tests, no network needed
uv run pytest -m integration         # needs Postgres and internet
```
