<h1 align="center">Portfolio Copilot</h1>

<p align="center">
  <strong>A LangGraph research agent for Indian mutual funds, stocks and SEBI circulars.</strong>
</p>

<p align="center">
  <a href="https://github.com/saksham-malhotra-27/portfolio-copilot/actions/workflows/ci.yml"><img src="https://github.com/saksham-malhotra-27/portfolio-copilot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<p align="center">
  <a href="#overview">About</a> •
  <a href="#key-features">Features</a> •
  <a href="#tech-stack">Tech Stack</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#getting-started">Getting Started</a> •
  <a href="#low-level-design">LLD</a>
</p>

---

## Overview

Ask about a fund or stock in your terminal. The agent fetches price history, computes returns and risk with tools, and explains the numbers in plain language. It also answers SEBI mutual fund rule questions from the circulars, citing the circular and clause.

Research only, not financial advice.

---

## Key Features

### The Agent
- **Supervisor routing**: each question goes to the analysis agent, the rules agent, both, or a polite out of scope reply. Routing uses structured output, with a general agent as the fallback.
- **Fund and stock rankings**: ranks the Direct Growth funds of a SEBI category (from AMFI's daily NAV file), the stocks of any NSE index (members fetched live from niftyindices.com) or a given list of tickers. The agent picks the metric: CAGR, absolute return, volatility, max drawdown, return per unit of risk, rolling return consistency, or for stocks P/E, forward P/E, price to book, dividend yield, ROE, debt to equity and market cap. Only the data the metric needs is fetched, stock fundamentals are cached in Postgres for a day, the AMFI scheme list and index members are refetched daily, and skipped candidates are listed with the reason.
- **Tool-based analytics**: CAGR, volatility, max drawdown and rolling returns, computed in code, never by the LLM.
- **Resumable conversations**: every turn is checkpointed in Postgres; continue with `--thread`.
- **Long threads stay short**: once a thread passes about 8,000 tokens, older messages are folded into a running summary by the router's model, keeping the newest 6 word for word (`--summary-trigger-tokens`, `--summary-keep-messages`).
- **Token totals**: after each turn the CLI prints that turn's and the thread's input and output tokens; the answer and memory evals print them per case and per run.
- **Timeouts**: every LLM call fails after 60 seconds and retries twice (`LLM__TIMEOUT_SECONDS`, `LLM__MAX_RETRIES`).
- **Long-term memory**: your name, holdings, risk appetite, horizon and answer preferences are saved in a Postgres LangGraph store and known in every new thread. The agent says what it saved; see or clear it with `--show-memory` and `--forget-memory`.
- **Choice of LLM**: Gemini, Claude, OpenAI, Grok or any tool-calling model on OpenRouter (beta). `--pick-model` lists only providers with a key set, then that provider's live models, with prices for OpenRouter. The supervisor can route with a separate, cheaper model (`--router-provider`, `--router-model`, or the second question in `--pick-model`); by default it uses the agents' model.
- **Price cache**: served from Postgres, refreshed when stale, with a fallback when an API fails.

### SEBI Circular Search
- **Regulatory answers with citations**: the agent searches the circulars and cites the circular number and clause.
- **Clause-aware chunking**: circulars are split by numbered clauses, and each chunk carries its heading trail.
- **Boilerplate cleanup**: letterhead lines that appear in at least 15% of circulars and are longer than 15 characters (sign offs, signer titles, addressee lists) are dropped before chunking (`CHUNKING__BOILERPLATE_MIN_SHARE`, `CHUNKING__BOILERPLATE_MIN_CHARS`).
- **Vector or hybrid search**: `RAG_SEARCH__MODE=hybrid` merges vector search with Postgres full text search by Reciprocal Rank Fusion. Vector stays the default, since hybrid found more circulars in the top 10 but ranked the first right one lower (see Retrieval strategy).
- **Local embeddings**: Ollama `nomic-embed-text` on the GPU, at no API cost.
- **Incremental ingestion**: unchanged circulars are skipped by content hash.
- **Retrieval evaluation**: hit rate and MRR on a golden question set.
- **Routing evaluation**: accuracy, false refusals and a confusion table for the supervisor on labelled cases in `evals/routing_cases.yaml`.
- **Answer evaluation**: real turns on `evals/answer_cases.yaml`, scored by code checks (right tools called, every percentage traceable to a tool output, cited circulars actually returned, every named fund covered) and a separate judge model for no advice and grounding.
- **Memory evaluation**: scripted multi-thread conversations in `evals/memory_cases.yaml`, checking what gets saved, updated, removed and recalled, and that research questions save nothing.
- **Tracing**: optional self-hosted Langfuse, one session per conversation thread.

---

## Tech Stack

- **Agent**: [LangGraph](https://langchain-ai.github.io/langgraph/), [LangChain](https://www.langchain.com/)
- **LLMs**: Gemini, Claude
- **Database**: [PostgreSQL](https://www.postgresql.org/) with [pgvector](https://github.com/pgvector/pgvector), psycopg 3
- **Embeddings**: [Ollama](https://ollama.com/) (`nomic-embed-text`), Gemini as an alternative
- **Market data**: [mfapi.in](https://www.mfapi.in/), Yahoo Finance
- **Observability**: [Langfuse](https://langfuse.com/), self-hosted
- **Tooling**: uv, pydantic-settings, pytest, ruff, Docker Compose, GitHub Actions

---

## Architecture

### Agent flow

```mermaid
flowchart TD
  Q([User question]) --> M["Summarise<br/>only long threads"] --> S{Supervisor}
  S -->|analysis or both| A["Analysis agent<br/>fund and stock tools"]
  S -->|rules| R["Rules agent<br/>SEBI circular search"]
  S -->|out of scope| O["Fixed reply<br/>no LLM call"]
  S -->|unreadable route| G["General agent<br/>all tools"]
  A -->|both| R
  A --> F([Final answer to the user])
  R --> F
  O --> F
  G --> F
```

Inside every agent, a private tool loop:

```mermaid
flowchart LR
  I([Conversation]) --> L[LLM] -->|tool calls| T[Tools] --> L
  L -->|answer| E([Final answer only])
```

Tool calls stay in the agent's own state. Only the final answer is written to the shared conversation, which Postgres checkpoints after every step.

### Ingestion pipeline

```mermaid
flowchart LR
  A[(SEBI corpus)] --> B[Clean and split into clauses]
  B --> C[Chunk]
  C --> D[Embed with Ollama]
  D --> E[(pgvector)]
  E --> F[Vector or hybrid search and eval]
```

## Project Structure

```text
src/portfolio_copilot/
├── models/        # pydantic models, by context
│   ├── market/         # prices, funds, tool reports
│   ├── circulars/      # circulars, sections, chunks, search results
│   ├── memory/         # user profile
│   ├── llm/            # model options for the picker
│   ├── agents/         # routing decisions, token totals
│   └── evals/          # eval cases, turn records, results and summaries
├── clients/       # outside systems, by context
│   ├── market/         # mfapi.in, Yahoo, AMFI
│   ├── circulars/      # circular dataset source
│   ├── llm/            # chat models, embeddings, provider model lists
│   ├── http.py         # shared HTTP client
│   └── tracing.py      # Langfuse
├── repositories/  # Postgres, by context
│   ├── market/         # price cache
│   ├── circulars/      # circular schema and chunk store
│   ├── conversations/  # LangGraph checkpointer
│   ├── memory/         # LangGraph store for user memories
│   └── pool.py         # the data pool and the LangGraph pool
├── services/      # business logic, by context
│   ├── market/         # prices, fundamentals, scheme search, returns, risk, and ranking/ (metric table, candidate sources, shared pipeline)
│   ├── circulars/      # chunking and boilerplate cleanup, ingestion, vector and hybrid retrieval
│   ├── memory/         # user profile updates
│   └── llm/            # provider and model selection
├── tools/         # LangChain tools the agents call, thin wrappers over services, including memory tools
├── agents/        # prompts, supervisor, agent subgraphs, thread summariser, token counting, app graph
├── evals/         # eval scoring: shared helpers, turn runner, retrieval, routing, answer and memory evals
├── jobs/          # one off commands: ingest circulars, and evals/ for retrieval, routing, answer and memory evals
├── cli/           # terminal chat, the model picker and memory commands
├── expiring_cache.py  # @cache_for_hours for lists refetched daily
├── shared_resources.py  # thread-safe lazy singletons for pools and clients
├── config.py      # settings grouped by component
└── constants.py   # values shared across layers
```

Each layer only imports from the layers listed above it, so tools call services, and services call clients and repositories. `evals/` sits above `agents/`, because it runs the real graph and reads tool outputs. Inside a layer, code is grouped by context, so a new feature for circulars goes in `services/circulars/` and `repositories/circulars/`.

---

## Getting Started

### Prerequisites
- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Docker
- An API key for Gemini, Anthropic, OpenAI, xAI or OpenRouter
- [Ollama](https://ollama.com/) with `nomic-embed-text`, for circular search

### Installation
1. **Set environment variables** in `.env`
   ```bash
   DATABASE_URL=postgresql://postgres:postgres@localhost:5432/portfolio
   GOOGLE_API_KEY=...   # and/or ANTHROPIC_API_KEY, OPENAI_API_KEY, XAI_API_KEY, OPENROUTER_API_KEY
   ```

2. **Start Postgres and install**
   ```bash
   docker compose up -d db
   uv sync
   ```

3. **Chat**
   ```bash
   uv run portfolio-copilot   # --pick-model | --provider openai | --model NAME | --router-model NAME | --summary-trigger-tokens N | --thread ID | --user ID
   uv run portfolio-copilot --show-memory   # or --forget-memory
   ```

4. **Ingest and evaluate circulars**
   ```bash
   uv run ingest-circulars --limit 5
   uv run evaluate-retrieval   # --mode vector | hybrid
   ```

   **Evaluate routing** (calls the LLM once per case, so it runs locally and never in CI)
   ```bash
   uv run evaluate-routing   # --tag multi-part | --repeats 3 | --interval 5 | --provider anthropic
   uv run evaluate-answers   # --tag rules | --limit 5 | --judge-provider openrouter --judge-model NAME
   uv run evaluate-memory    # --tag recall | --limit 3 | --interval 5
   ```

5. **Test**
   ```bash
   uv run pytest -m "not integration"   # no network needed
   uv run pytest -m integration         # needs Postgres and internet
   uv run pytest -m live                # only the tests that call mfapi.in and Yahoo
   ```

6. **Trace runs (optional)**: start a local Langfuse, then add its keys to `.env`
   ```bash
   docker compose --profile observability up -d langfuse-web langfuse-worker
   ```
   ```bash
   LANGFUSE_PUBLIC_KEY=pk-lf-local
   LANGFUSE_SECRET_KEY=sk-lf-local
   ```
   Open http://localhost:3000 and log in as `admin@example.com` / `localpassword`. Each chat thread shows up as one session. Without the keys, tracing is off.

Optional settings are grouped with `__`, for example `LLM__MODEL=...`, `LLM__ROUTER_MODEL=...` or `EMBEDDING__TYPE=gemini`. See `src/portfolio_copilot/config.py`.

---

## Low Level Design

| Pattern | Where |
|---|---|
| Strategy | `Embedder`, `DocumentSource`, `ChunkStore`, `Retriever` protocols; `RANK_METRICS` in `services/market/ranking/metrics.py`, each rule naming the data it needs |
| Factory | `build_embedder`, `build_source`, `get_chunk_store`, `create_llm` |
| Template Method | `rank_candidates` in `services/market/ranking/pipeline.py` runs the same steps for every `CandidateSource` (fund category, NSE index, ticker list) |
| Registry | `PROVIDERS` in `clients/llm/chat_models.py`, `AGENT_SPECS` in `agents/workers.py`, `ROUTE_PLANS` in `agents/supervisor.py` |
| Dependency injection | `ingest_circulars(source, store, embedder)`, `evaluate_questions(retriever)` |
| Composition | `Settings` built from one settings group per component |
| Lazy singleton | `@cache` on `get_settings` and `get_embedder`; thread-safe `SharedResource` on the pools and the HTTP client |
| Decorator | `tenacity` `@retry` on embedding API calls; `@cache_for_hours` in `expiring_cache.py` on the AMFI scheme list and NSE index members |
| Strategy (search mode) | `SEARCHERS` in `services/circulars/retrieval.py` maps `SearchMode` to `vector_search` or `hybrid_search` |
| Read-through cache | `get_cached_prices` |

### Settings

`Settings` subclasses pydantic's `BaseSettings` and is composed of one group per component. Each factory receives only its own group.

```mermaid
classDiagram
  direction LR
  BaseSettings <|-- Settings
  Settings *-- LLMSettings
  Settings *-- EmbeddingSettings
  Settings *-- SourceSettings
  Settings *-- RagEvalSettings
  Settings *-- PoolSettings
  EmbeddingSettings *-- OllamaSettings
  class Settings {
    +database_url
    +google_api_key
    +anthropic_api_key
    +openai_api_key
    +xai_api_key
    +openrouter_api_key
  }
  class EmbeddingSettings {
    +type: EmbedderType
    +model
    +dimensions
  }
  class SourceSettings {
    +type: DocumentSourceType
    +corpus_path
  }
```

### Ingestion strategies

`build_embedder` and `build_source` pick the implementation from the `type` in settings. `ingest_circulars` only knows the interfaces.

```mermaid
classDiagram
  direction TB
  class ingest_circulars {
    <<function>>
  }
  class DocumentSource {
    <<interface>>
    +iter_circulars()
  }
  class Embedder {
    <<interface>>
    +embed_documents(texts)
    +embed_query(text)
  }
  class ChunkStore {
    <<interface>>
    +get_content_hash(circular_number)
    +save_document(document, sections, embedding_model)
  }
  ingest_circulars --> DocumentSource
  ingest_circulars --> Embedder
  ingest_circulars --> ChunkStore
  DocumentSource <|.. ParquetCircularSource
  Embedder <|.. OllamaEmbedder
  Embedder <|.. GeminiEmbedder
  ChunkStore <|.. PostgresChunkStore
```

### Retrieval strategy

Any search style that matches `Retriever` can be evaluated. `RAG_SEARCH__MODE` picks the one the agent uses, and the eval takes `--mode vector|hybrid`.

Hybrid search runs vector search and a keyword search (a generated `tsvector` column with a GIN index, any question word may match) and merges them by Reciprocal Rank Fusion: each chunk scores the sum of 1 / (60 + rank) over the lists it appears in.

Measured on the 45 golden questions with an ingested circular (all circulars / current only):

| Mode | hit@5 | hit@10 | MRR |
|---|---|---|---|
| vector | 0.76 / 0.38 | 0.82 / 0.38 | 0.55 / 0.32 |
| hybrid | 0.80 / 0.36 | 0.91 / 0.38 | 0.51 / 0.32 |

```mermaid
classDiagram
  direction LR
  class evaluate_questions {
    <<function>>
  }
  class Retriever {
    <<interface>>
    +__call__(question, k, current_only)
  }
  evaluate_questions --> Retriever
  Retriever <|.. vector_search
  Retriever <|.. hybrid_search
```

### LLM registry

`create_llm` and the model picker look up the provider in `PROVIDERS` instead of branching on it. Each spec carries its own live model list function.

```mermaid
classDiagram
  direction LR
  class create_llm {
    <<function>>
  }
  class PROVIDERS {
    <<registry>>
    +GOOGLE: ProviderSpec
    +ANTHROPIC: ProviderSpec
    +OPENAI: ProviderSpec
    +XAI: ProviderSpec
    +OPENROUTER: ProviderSpec
  }
  class ProviderSpec {
    +display_name
    +default_model
    +api_key_setting
    +list_models(api_key)
    +is_beta
  }
  class pick_model {
    <<function>>
  }
  create_llm --> PROVIDERS : looks up provider
  pick_model --> PROVIDERS : lists providers with a key
  PROVIDERS o-- ProviderSpec
```
