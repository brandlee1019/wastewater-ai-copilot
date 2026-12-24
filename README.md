# Industrial Wastewater AI Operations & Process Copilot

An end-to-end **AI Agent & Operations Copilot** for industrial wastewater Fenton chemical dosing. It combines **hybrid RAG process knowledge retrieval**, **LightGBM time-series dosing forecasting & decision-trace replay**, **LangGraph ReAct orchestration with human-in-the-loop safety gates**, **FastAPI/SSE async service delivery**, and **automated end-to-end evaluation**.

> **Data & Privacy Notice:** All telemetry datasets and process logs bundled in this repository (`data/sample/`) are **synthetically generated** for reproducible offline execution. No proprietary plant data, credentials, or production configurations are included.

---

## Architecture Overview

```mermaid
flowchart TD
    Client["External Clients / Control Room UI / Scripts"]
    API["FastAPI Service Layer\nREST + SSE Streaming + Rate Limits + /healthz /readyz"]
    Graph["LangGraph Orchestration Layer (DeepSeek)\nReAct StateGraph · Diagnostic Planning · Context Compression · HITL Interrupt"]
    Store["PostgreSQL / SQLite\nPersistent Checkpoints & Idempotent Write Ledger"]
    Obs["Langfuse SDK\nMetadata-Only Distributed Tracing"]
    MCP["MCP Server (Tool Protocol Layer)"]
    Tools1["Telemetry Query & Lag Analysis\n(Synthetic CSV / MySQL)"]
    Tools2["LightGBM Dosing Predictor\n& Safety Clamping Controller"]
    Tools3["Hybrid RAG Knowledge Base\n(pgvector / SQLite · FastEmbed · BM25 · CrossEncoder)"]

    Client -->|"HTTP / SSE / WebSocket"| API
    API --> Graph
    Graph <--> Store
    Graph -.->|"Redacted Metadata"| Obs
    Graph <-->|"JSON-RPC (MCP)"| MCP
    MCP --> Tools1
    MCP --> Tools2
    MCP --> Tools3
```

---

## Core Capabilities

1. **Hybrid RAG & Incremental Indexing (`src/wastewater_copilot/rag/`)**
   - Markdown heading-aware chunking preserving section paths, tables, code blocks, and document versions.
   - Transactional document-level incremental re-indexing with stale-chunk invalidation (`SqliteVectorStore` by default; `PgVectorStore` via `COPILOT_PGVECTOR_DSN`).
   - Dual-path retrieval with FastEmbed (`BAAI/bge-small-zh-v1.5`) and domain-dictionary BM25, plus RRF fusion and optional CrossEncoder reranking (`BAAI/bge-reranker-base`).

2. **Agent Orchestration & Context Management (`src/wastewater_copilot/graph.py`, `orchestration.py`)**
   - DeepSeek + LangGraph ReAct state graph with conditional routing (`tools` / `approval` / `END`).
   - Structured multi-step diagnostic planning & completeness checks for cross-tool fault diagnosis.
   - MCP tool integration with 4-layer parameter validation, `max_steps` braking, and read-only timeout retries (write tools never auto-retry).
   - Structured `task_context` state for multi-turn parameter inheritance and turn-level context compression preserving `AIMessage`/`ToolMessage` pairing and full checkpoint audit trails.

3. **Human-in-the-Loop Safety, Observability & Deployment (`service.py`, `web.py`, `sinks.py`, `observability.py`)**
   - Pre-write `interrupt()` approval gate freezing parameters into a SHA-256 `approval_id`, backed by database unique-key idempotency (`ON CONFLICT(approval_id) DO NOTHING`) and PostgreSQL/SQLite crash recovery.
   - Metadata-only Langfuse Trace/Span instrumentation (raw prompts, plant data, and error bodies stay strictly local).
   - Async FastAPI task API (`POST /api/v1/turns`, SSE `GET /events` with `Last-Event-ID` resume, `POST /approvals`, `POST /sessions/{id}/resume`), concurrency caps, sliding-window rate limiting (`429 + Retry-After`), session mutual exclusion (`409`), and Docker Compose packaging.

4. **End-to-End Evaluation & Regression (`evaluation.py`, `diagnostics.py`, `judge.py`)**
   - Automated trajectory evaluation checking tool calls, parameters, approval compliance, dry-run actions, latency percentiles (`P50`/`P95`), and token usage.
   - Failure attribution separating expected approval rejections from true tool errors, feeding a zero-error failure-case regression suite.
   - Two-dimensional LLM-as-a-Judge rubric (`correctness` & `citation_support`) calibrated with group-split anti-leakage checks and Balanced Accuracy selection on an independent holdout set.

---

## Benchmark Highlights

| Area | Experiment | Measured Result |
|---|---|---|
| **Hybrid RAG (28 queries)** | `dense` (default) vs `hybrid + rerank` (CPU) | `dense`: **0.89 Hit@3**, **0.82 MRR**, **146 ms** avg<br>`hybrid+rerank`: **1.00 Hit@3**, **0.92 MRR**, **1830 ms** avg |
| **Diagnostic Planning** | Baseline ReAct vs Planned Cross-Tool Diagnosis | LLM turns **9 → 6 (-33%)**, latency **-26.8%**, tool errors **1 → 0** |
| **Context Compression** | 4-Turn Follow-up Session (Uncompressed vs Compressed) | Single-session input tokens **-21.5%** (total tokens **-18.6%**) |
| **Service Load Test** | 8 Concurrent Requests (`max=12` vs `max=4` cap) | P95 stabilized at **1312 ms** (vs **1860 ms** uncapped), excess safely shed with `429` |
| **LLM-as-a-Judge** | Rubric Prompt on Independent Holdout (12 cases) | **12/12** correctness agreement, **12/12** citation-support agreement, **0** format errors |

---

## Quick Start

### 1. Install Dependencies (using `uv`)

```bash
cp .env.example .env
# Set DEEPSEEK_API_KEY in your environment (never commit secrets)
uv sync --extra dev --extra web --extra observability
```

### 2. Run Offline Test Suite (No API Key Required)

```bash
uv run --extra dev --extra web --extra observability pytest -q
```

### 3. Run Offline Dosing Prediction & Trace

```bash
uv run python scripts/run_hs_offline.py --as-of "2026-04-08 14:00"
```

### 4. Start FastAPI + SSE Service & Demo UI

```bash
uv run --extra web python -m wastewater_copilot.web
# Demo UI:      http://127.0.0.1:8765
# OpenAPI Docs: http://127.0.0.1:8765/docs
# Health Check: http://127.0.0.1:8765/healthz
```

### 5. Docker Deployment (Optional `pgvector` + PostgreSQL Checkpoints)

```bash
docker compose up --build
# With PostgreSQL + pgvector:
docker compose --profile postgres up --build
```

---

## Project Structure

```text
├── src/wastewater_copilot/
│   ├── rag/                # Markdown chunking, SQLite/pgvector store, BM25/Dense/RRF/CrossEncoder
│   ├── hs/                 # Fenton dosing feature engineering, LightGBM predictor & safety controller
│   ├── data/               # Sensor schema & CSV/MySQL data source abstraction
│   ├── mcp_server.py       # Audited MCP server exposing telemetry, forecasting, and RAG tools
│   ├── graph.py            # LangGraph ReAct StateGraph, HITL approval, retries & checkpointer
│   ├── orchestration.py    # Diagnostic planner, state inheritance & turn-level context compression
│   ├── service.py          # Async TurnManager, SSE streaming, concurrency & sliding-window rate limits
│   ├── web.py              # FastAPI REST/SSE API, WebSocket demo & health/readiness probes
│   ├── observability.py    # Metadata-only Langfuse tracing wrapper
│   ├── evaluation.py       # Automated trajectory evaluation & baseline reporting
│   ├── diagnostics.py      # Failure attribution (expected rejection vs tool errors)
│   └── judge.py            # Two-dimensional LLM-as-a-Judge calibration & holdout validation
├── data/sample/            # Synthetic telemetry CSV & sample algorithm log
├── models/                 # Bundled LightGBM dosing regressor
├── knowledge/              # Sanitized process SOPs & troubleshooting guides
├── eval/                   # Retrieval, Agent regression & Judge demo suites
├── scripts/                # Offline predictor, load test & benchmark scripts
├── tests/                  # Automated test suite
├── Dockerfile
└── docker-compose.yml
```
