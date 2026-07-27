# Offline Data Analysis Chatbot

A local, offline, single-user data-analysis chatbot.  
Load a CSV/XLSX → hold a conversation → get answers + charts.

> **All numbers computed by deterministic code.**  
> A local LLM only interprets messages and writes replies.

---

## Prerequisites

| Requirement      | Version  | Notes                                |
| ---------------- | -------- | ------------------------------------ |
| Python           | ≥ 3.12   | CPython                              |
| Node.js          | ≥ 18     | For frontend dev server              |
| Ollama           | latest   | <https://ollama.com/download>        |
| RAM              | ≥ 16 GB  | 8b model needs ~6 GB; rest for data  |
| Disk             | ~5 GB    | Model weights + deps + datasets      |

## Quickstart

```bash
# 1. Clone
git clone <repo-url> && cd <repo>

# 2. One-command setup (idempotent)
make setup

# 3. Start dev servers (backend :8000 + frontend :5173)
make dev

# 4. Open the app
#    http://localhost:5173
```

## Pipeline Diagram

```
┌──────────┐
│  User    │
│  Message  │
└────┬─────┘
     │
     ▼
┌──────────────┐   code-first,
│ Turn Router  │   LLM fallback
└────┬─────────┘
     │
     ▼
┌──────────────┐   LLM call 1
│  Planner     │   (intent → Plan)
└────┬─────────┘
     │
     ▼
┌──────────────┐   code
│  Validator   │   (drop bad refs)
└────┬─────────┘
     │
     ▼
┌──────────────┐   code
│  Executor    │   (Polars/DuckDB)
└────┬─────────┘
     │
     ▼
┌──────────────┐   code
│ ChartBuilder │   (ShapeProfile → ChartSpec)
└────┬─────────┘
     │
     ▼
┌──────────────┐   LLM call 2
│  Replier     │   (results → summary)
└────┬─────────┘
     │
     ▼
┌──────────────┐   code
│   Guard      │   (strip invented numbers)
└────┬─────────┘
     │
     ▼
┌──────────┐
│  Chat    │
│  Response │
└──────────┘
```

## Commands

| Command       | What it does                                    |
| ------------- | ----------------------------------------------- |
| `make setup`  | Install everything (idempotent)                 |
| `make dev`    | Start backend + frontend dev servers            |
| `make test`   | Run pytest with coverage                        |
| `make check`  | Ruff + mypy                                     |
| `make reset`  | Wipe cache, venvs, node_modules                 |

## Troubleshooting

### Ollama not reachable

```
Error: Cannot connect to http://127.0.0.1:11434
```

1. Install Ollama: <https://ollama.com/download>
2. Start the service: `ollama serve`
3. Pull the model: `ollama pull llama3.1:8b`

### Port already in use

```bash
# Kill the process on port 8000
lsof -ti:8000 | xargs kill -9   # macOS/Linux
netstat -ano | findstr :8000      # Windows → kill PID via Task Manager
```

### Out of memory

Reduce `MAX_ROWS` in `.env` or close other applications.  
The 8b model uses ~6 GB RAM; the rest is for data.

### Tests fail in CI

CI runs without Ollama. Tests that need LLM use `FakeLLMClient`.
If a test marked `xfail` starts passing, remove the marker.

## Project Structure

```
backend/         Python — FastAPI + Polars + DuckDB
frontend/        React 18 + Vite + TypeScript + Recharts
tests/           pytest test suite
scripts/         Setup & utility scripts
datasets/        Sample and user datasets
docs/            Documentation
```

## License

Private — all rights reserved.
