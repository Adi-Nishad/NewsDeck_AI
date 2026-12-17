# NewsDeck AI

[![CI](https://github.com/Adi-Nishad/NewsDeck_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Adi-Nishad/NewsDeck_AI/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

NewsDeck AI is an agentic system that turns news coverage of a topic into a **cited PowerPoint deck** and a Markdown report. It ingests articles from RSS feeds, finds the relevant passages with hybrid search, and runs a LangGraph workflow in which a planner, parallel writers and a citation checker build the deck together.

> **Core rule: no claim without a source.** Every bullet links to the article passage behind it. A claim the checker cannot verify is taken off its slide and listed under *Needs Review*, with the reason.

| A section, with linked citations | Planted false claims, caught by the checker |
|---|---|
| ![Section slide with citations](docs/images/section.png) | ![Needs Review slide](docs/images/needs_review.png) |

Full sample decks are in [`examples/`](examples/).

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[RSS feeds<br/>NewsAPI] --> B[Extract<br/>and clean] --> C[De-duplicate<br/>URL, hash, near-copy] --> D[Chunk<br/>and embed]
    end
    D --> E[(PostgreSQL<br/>pgvector)]
    E --> F[Hybrid search<br/>vector + BM25 + RRF]
    subgraph LangGraph
        G[Retrieve] --> H[Planner]
        H --> W1[Writer 1] & W2[Writer 2] & W3[Writer N]
        W1 & W2 & W3 --> K[Citation<br/>checker]
        K --> L[Assemble]
    end
    F --> G
    F -.focused search.-> W1 & W2 & W3
    L --> M[.pptx deck]
    L --> N[Markdown report]
    L --> O[(Citation trace)]
```

## Tech stack

| Layer | Choice |
|---|---|
| API | FastAPI, Pydantic v2 |
| Agents | LangGraph, with `Send` fan-out for parallel writers |
| LLM | AWS Bedrock Converse API, with a primary and a backup model |
| Embeddings | Amazon Titan Text Embeddings V2, or BGE-small locally |
| Storage | PostgreSQL 16, pgvector (HNSW), SQLAlchemy 2 async, Alembic |
| Keyword search | BM25 (`rank-bm25`) |
| Ingestion | `httpx`, `feedparser`, `trafilatura` |
| Output | `python-pptx`, Markdown |

## Quick start

You need Python 3.11 or newer, and Docker for the database.

```bash
git clone https://github.com/Adi-Nishad/NewsDeck_AI.git && cd NewsDeck_AI
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env             # set LLM_PROVIDER=fake to try it without AWS

docker compose up -d             # without Docker: python scripts/dev_db.py (Python 3.11 or 3.12)
alembic upgrade head
uvicorn app.main:app
```

Then ingest some news and ask for a deck. Interactive API docs are at `http://localhost:8000/docs`.

```bash
curl -X POST localhost:8000/ingest/run

curl -X POST localhost:8000/decks -H 'Content-Type: application/json' -d '{
  "topic": "UK inflation and interest rates",
  "date_from": "2026-12-10", "date_to": "2026-12-17", "num_sections": 4
}'
# {"job_id": "..."}

curl localhost:8000/decks/$JOB_ID
curl -o deck.pptx "localhost:8000/decks/$JOB_ID/download?format=pptx"
curl localhost:8000/decks/$JOB_ID/trace
```

### Using AWS Bedrock

Set `LLM_PROVIDER=bedrock`, `AWS_PROFILE`, `BEDROCK_PRIMARY_MODEL_ID` and `BEDROCK_BACKUP_MODEL_ID` in `.env`. Both models, and Titan embeddings, must be enabled in your account under Bedrock > Model access. Start from an empty database when you change embedding provider, because vectors from different models cannot be compared.

Every deck is saved in the project's `output/` folder, named after its topic. You can also skip the API, and generate one straight from the command line:

```bash
python scripts/demo.py "UK inflation and interest rates"
open output/                     # macOS; the .pptx and .md files are here
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and database check |
| `POST` | `/ingest/run` | Run ingestion; returns counts of new, duplicate and failed items |
| `GET` | `/articles?q=&from=&to=&limit=` | List or search stored articles |
| `POST` | `/decks` | Start a deck job (2 to 8 sections, up to 90 days) |
| `GET` | `/decks/{job_id}` | Status, flagged-claim count, errors |
| `GET` | `/decks/{job_id}/download?format=pptx\|md` | Download the deck or the report |
| `GET` | `/decks/{job_id}/trace` | Every bullet with its source passages and the checker's verdict |

## Design decisions

**Why hybrid search?** Embeddings find paraphrases but are weak on exact names, codes and acronyms. BM25 is the reverse. Reciprocal Rank Fusion merges the two by rank, so their incompatible scores never need calibrating. [`tests/test_hybrid.py`](tests/test_hybrid.py) has one query that only BM25 finds and one that only vectors find; hybrid search finds both.

**Why a separate citation checker?** A writer asked to grade its own work tends to agree with itself. The checker sees only the claim and the cited passages. Plain code runs first: a missing citation, an unknown passage ID or a figure absent from the source is rejected without a model call. The LLM judges what is left. If the checker is unavailable, the claim is rejected, not waved through.

**Why build the .pptx with plain code?** Models return validated JSON and never touch the file. Layout, numbering and links come from one slide plan shared by the deck, the report and the trace, so `[3]` means the same article in all of them.

**How does failover work?** Throttling, timeouts and 5xx errors are retried up to three times with jittered exponential backoff. If the primary model still fails, or fails permanently (for example, a wrong model ID), the call moves to the backup. Every attempt is stored in `llm_calls` with its latency, tokens, error and `was_fallback` flag.

**What if one writer fails?** Its slide says the section could not be generated, the error is recorded on the job, and the rest of the deck is still built.

**What about prompt injection?** Article text is untrusted. It is passed inside delimited tags, with instructions to treat it as data, and whatever a writer produces still has to pass the citation checker.

## Tests

```bash
LLM_PROVIDER=fake pytest
```

No AWS access or internet is needed. The database tests run against a real Postgres with pgvector: an embedded one by default, or the database in `TEST_DATABASE_URL`, whose tables are truncated. The fake provider is a deterministic extractive stand-in, so the entire graph runs in tests, including the failure paths.

## Project layout

```
app/
  ingestion/   feeds, extraction, de-duplication, chunking
  retrieval/   pgvector, BM25, rank fusion
  llm/         Bedrock client, failover, embeddings, offline provider
  agents/      planner, writer, citation checker, LangGraph wiring
  output/      slide plan, PowerPoint and Markdown builders
  api/         FastAPI routes
  jobs.py      background deck jobs
```

## Current limits

- The sample decks use the offline extractive provider. The Bedrock path is covered by tests of retries, failover and error handling against a scripted transport, not by a live benchmark.
- Deck jobs run inside the API process. A restart marks unfinished jobs as failed, and running several workers would need a job queue.
- The seed feeds are in English.
