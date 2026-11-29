# Predict Corridor Backend

Super Utility Intelligence Platform — **Predict Corridor API** (this repository is the backend only).

The web UI lives in a **separate** frontend repository (`predict-corridor`). This API typically runs on **`:8001`**; the FE expects `VITE_API_BASE_URL=http://localhost:8001/api`.

## What it is

- Delhi industrial corridor POC (Zones A–D)
- **9 live utilities:** water, power, gas, communications, road, buildings, renewables, airport, rail
- **Port is out of scope** — not simulated, not in live ops, not a platform page

### Honesty (read before demos)

- Live utility health / alerts are largely **rule-based** on Postgres telemetry — not ML inventing percentages
- Forecast / PdM panels need **trained artifacts**; **GET never trains** (Train is an explicit POST where offered)
- Overall utility % is often a **fleet average** — a stressed zone can look worse than the headline %
- Reports are **moment-in-time** compositions from live dashboards / OI — not certified audit or a warehouse export
- Cross-utility dependency edges are **illustrative POC**, not verified topology
- Chat is a **grounded co-pilot**; OpenAI only phrases facts from a live context pack (optional)

## Stack

- Python **3.12** · FastAPI · SQLAlchemy 2 · PostgreSQL · Alembic
- Optional LLM: `OPENAI_API_KEY` + `AGENT_LLM_MODEL` (default `gpt-4o-mini`)
- `openai` is pinned in `pyproject.toml` — without key/credits/package, chat still returns a grounded **Basic summary** (`llm_used=false`), never crashes
- MQTT is **off** by default (`MQTT_ENABLED=false`)

## Quick start

```bash
cd predict-corridor-backend
python -m venv .venv
# Windows:
.venv\Scripts\activate

pip install -e .
copy .env.example .env
# Edit .env: DATABASE_URL, optional OPENAI_API_KEY / AGENT_LLM_MODEL
# NEVER commit .env

# Postgres via Podman/Docker on localhost:5432 (see docker/docker-compose.yml)
# Example:
#   docker compose -f docker/docker-compose.yml up -d postgres
#   # or: podman compose -f docker/docker-compose.yml up -d postgres

alembic upgrade head
python -m app.db.seed

uvicorn app.main:app --port 8001
```

- Health: http://127.0.0.1:8001/api/health
- Prefer `uvicorn app.main:app --port 8001` **without** `--reload` for stable demos on Windows if Ctrl+C is flaky
- Do not start a second uvicorn on `:8001` (Windows `Errno 10048`) — free the port first

## Running in terminals (typical layout)

| Terminal | Repo | Role |
|---|---|---|
| 1 | infra | Postgres (Podman/Docker) on `:5432` |
| 2 | **this** backend | `uvicorn app.main:app --port 8001` |
| 3 | **this** backend (optional) | Master corridor sim **OR** one single-utility sim — not both for the same utility |
| 4 | frontend repo | `npm run dev` → http://localhost:8080 (separate clone) |

Under UI load: prefer **one browser tab**. Master sim + many FE polls can pressure the DB pool.

**S0b pool (current):** `pool_size=20`, `max_overflow=30`, `pool_timeout=60`.

## Master corridor simulator (all 9 live utilities)

Orchestrates existing per-utility CLI subprocesses. Does not invent a Port simulator.

```bash
# Recommended under UI
python -m app.simulator.corridor --mode mixed --interval 15

# One-shot / limited
python -m app.simulator.corridor --once
python -m app.simulator.corridor --ticks 10 --utilities water,power,rail

# Weather flag forwarded only to children that support it (e.g. rail)
python -m app.simulator.corridor --no-weather
```

Modes: `normal` | `degrading` | `mixed`

- Default story: **mixed** (A/B healthier · C/D stressed where `--mode` is supported)
- Water has no `--mode` — the orchestrator omits it for that child
- Prefer `--interval 15` when the UI is open

### Windows stop tip

Ctrl+C on the master may leave orphan children holding DB connections. Kill leftovers:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'app\.simulator' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
```

Free the API port if needed:

```powershell
Get-NetTCPConnection -LocalPort 8001 -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess -Unique |
  ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
```

## Single-utility simulators

Use these instead of the master when debugging one utility. Same venv / backend cwd.

```bash
python -m app.simulator.water --interval 5
python -m app.simulator.power --mode mixed --interval 15
python -m app.simulator.gas --mode mixed --interval 15
python -m app.simulator.communications --mode mixed --interval 15
python -m app.simulator.road --mode mixed --interval 15
python -m app.simulator.buildings --mode mixed --interval 15
python -m app.simulator.renewables --mode mixed --interval 15
python -m app.simulator.airport --mode mixed --interval 15
python -m app.simulator.rail --mode mixed --interval 15
```

Common flags (where supported): `--once`, `--ticks N`, `--seed`, `--mode normal|degrading|mixed`  
Rail also: `--no-weather`

## Useful API areas

| Area | Notes |
|---|---|
| Health | `GET /api/health` |
| Dashboards / utilities / assets / alerts | Live Postgres-backed surfaces |
| Recommendations | FE poll uses **`?mode=fast`** (rule + cross_utility; skips heavy ML/weather stampede). Full mode is slower/optional |
| Reports | Catalog + `GET /api/reports/{id}/snapshot` + `.../snapshot.pdf` — moment-in-time; Excel/CSV not live |
| Chat | `POST /api/chat` — grounded co-pilot; refuse off-topic; optional OpenAI phrasing |
| GIS / Twin | FE-heavy; still need live asset/telemetry APIs from this backend |

### Chat (`POST /api/chat`)

- Context from live utilities / light posture / recommendations `mode=fast` / platform route map
- Weather/env only when asked; soft-fail on provider timeout
- Off-topic refused
- OpenAI phrases answers when key + credits + `openai` package are available; else deterministic Basic summary
- Never invents health/assets; never trains ML; never creates work orders from chat in this POC

Example:

```bash
curl.exe -X POST http://127.0.0.1:8001/api/chat -H "Content-Type: application/json" -d "{\"message\":\"What utilities are live on this platform?\"}"
```

## Configuration

Copy `.env.example` → `.env`. Placeholders only — **never commit secrets**.

Key vars:

- `DATABASE_URL` — Postgres connection string
- `ENABLED_UTILITIES` — plugin list (default includes all 9 live kinds)
- `OPENAI_API_KEY` — optional; leave empty for deterministic chat
- `AGENT_LLM_MODEL` — default `gpt-4o-mini`
- Corridor location / Open-Meteo weather & air-quality settings (see `.env.example`)

## Notes

- Telemetry latest-row path is optimized for dashboards/reports — do not regress that path casually
- Agents / LangGraph / Langfuse remain reserved / optional where present — chat does not require them to answer
