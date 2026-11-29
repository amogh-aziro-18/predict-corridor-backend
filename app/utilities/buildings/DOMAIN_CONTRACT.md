# U1 — Buildings Domain Contract (FROZEN)

**Status:** U1.0 architecture contract · **U1.0.1** topology / mixed-zone amendment · **U1.13 ML closed (tier A live)**  
**Scope:** POC only — not a full BMS / life-safety / facilities OS  
**ML tier:** **A — HVAC predictive decision support** (Prophet forecast + XGBoost PdM) — **U1.13.0–U1.13.6 done**

This document freezes the Buildings domain before plugin, seed, simulator, or frontend work
(U1.0–U1.12 operational surface is live; U1.13 ML tier A is live). Water, Power, Gas,
Communications, and Road behavior must remain unchanged.

---

## 0. Platform ML ladder (all utilities)

Future utilities (U2+) **must** complete this ladder at their Phase 0 / ML phase.
Do **not** blindly clone one peer — pick targets and deps that fit the domain.

| Step | Name | Decision / deliverable |
|---|---|---|
| **M0** | Contract | Pick tier **A** (Prophet+XGBoost), **B** (Prophet only), or **C** (skip). Name target metric(s), asset types in scope, OOS discretes, horizon, readiness gate, FE surfaces. |
| **M1** | Dataset + readiness | Loader from telemetry; resample; POC readiness (span + min points — peer constants pattern). |
| **M2** | Forecast model | Prophet (or chosen forecaster) on continuous decision metric; **train ≠ GET**; Persistence/unavailable honesty if cold. |
| **M3** | PdM model (tier A only) | XGBoost (or peer) on asset class with feature matrix from domain metrics; labeling **POC-assumed**. |
| **M4** | APIs | `/predictions/{util}/forecast/*` + `/predictions/{util}/maintenance/*` (mirror Gas/Road URL style for that util). |
| **M5** | OI bridge | Model-backed recommendation drafts; distinct from rule-based; **human-initiated WO only**. |
| **M6** | FE | CC + `/ai` panels; GET never trains; show artifact/readiness honesty. |
| **M7** | Tests + closure | Unit/API tests; smoke train-when-ready; update util contract “ML done”. |

### Selection rules (do not blindly copy one utility)

| Need | Prefer copy-from |
|---|---|
| Per-asset short-horizon forecast + readiness | Road (`ml/road`, `road_forecasts`) |
| Utility/zone demand-style Prophet + status | Gas/Power forecast routers |
| PdM features/labels/XGBoost + OI model drafts | Gas (`ml/gas`, gas maintenance + OI) |
| Rules-only / no ML | Communications (tier C) |
| Discrete 0–1 faults as ML targets | **Never** — keep rules/alerts |

Each new utility’s **M0** must name:

- Target metric
- Entity grain (asset vs zone)
- Deps narrative (ML does **not** replace `SUPPLIES` impact)
- Weather/env still **must not** mutate health

---

## 1. Domain scope

### In scope (initial POC)

| Asset type key | Role | GIS | Mock label (FE catalog) |
|---|---|---|---|
| `admin_block` | Corridor admin / facility block | Point (lat/lon) | Admin Block |
| `hvac_plant` | HVAC / climate plant | Point (lat/lon) | HVAC Plant |
| `fire_system` | Fire panel / life-safety system | Point (lat/lon) | Fire System |
| `utility_block` | Shared building utility / services block | Point (lat/lon) | Utility Block |

**Topology (seed intent for U1.2) — LOCKED (U1.0.1):**

- **16 assets:** zones **A, B, C, D** × one of each type (`admin_block`, `hvac_plant`, `fire_system`, `utility_block`).
- Corridor demo intent: **2 normal + 2 abnormal** zones under simulator `mixed` mode (see §5).
- Mock `utl-buildings` is honest offline scaffolding (U1.12) — **this contract wins** for seed/sim.

**Deterministic ID pattern (intent only — do not invent live rows in U1.0):**

| Type | Prefix | Examples (A / B / C / D) |
|---|---|---|
| `admin_block` | `ADM-` | `ADM-A-01`, `ADM-B-01`, `ADM-C-01`, `ADM-D-01` |
| `hvac_plant` | `HVAC-` | `HVAC-A-01`, `HVAC-B-01`, `HVAC-C-01`, `HVAC-D-01` |
| `fire_system` | `FIRE-` | `FIRE-A-01`, `FIRE-B-01`, `FIRE-C-01`, `FIRE-D-01` |
| `utility_block` | `UTIL-` | `UTIL-A-01`, `UTIL-B-01`, `UTIL-C-01`, `UTIL-D-01` |

Follow peer seed catalog conventions when U1.2 seeds. IDs above are the frozen naming pattern only.

### Explicitly out of scope (U1)

- Full BMS / BACnet / KNX / access-control fleets
- Floor-plan polygons, multi-floor topology, CAD geometry
- Occupancy analytics, energy-billing grade metering
- **ML OOS (see §12):** `fire_panel_ok`, `service_up` as ML targets; admin/util as PdM entities; fire “prediction”; billing energy; BACnet
- Digital Twin parameter wiring (implemented U1.9 — threshold what-if only; ML panels are separate)
- Plugin registration / `ENABLED_UTILITIES` / registry changes (done U1.1)

---

## 2. Metric contract (ONLY these five)

All `Telemetry.value` values are **float**. No string statuses.

| Key | Unit | Nature | Typical assets |
|---|---|---|---|
| `space_temp_c` | °C | Continuous | `admin_block`, `hvac_plant` |
| `hvac_load_pct` | % | Continuous | `hvac_plant` (optional on `admin_block` only if a later sub-phase needs it — **not** in U1 default subsets) |
| `power_draw_kw` | kW | Continuous | all four types |
| `fire_panel_ok` | 0–1 | Discrete state | `fire_system` (`1.0` ok / `0.0` fault-alarm) |
| `service_up` | 0–1 | Discrete state | `utility_block`, `admin_block` (`1.0` up / `0.0` down) |

### Per-type metric subsets (U1.1 `ASSET_TYPE_METRICS` intent)

| Asset type | Metrics |
|---|---|
| `admin_block` | `space_temp_c`, `power_draw_kw`, `service_up` |
| `hvac_plant` | `space_temp_c`, `hvac_load_pct`, `power_draw_kw` |
| `fire_system` | `fire_panel_ok`, `power_draw_kw` |
| `utility_block` | `service_up`, `power_draw_kw` |

### Deferred / not suitable (do not add in U1)

Occupancy counts, CO₂ ppm, humidity %, damper positions, string `panel_status` / `service_status`, BACnet object IDs, energy kWh cumulative billing series.

---

## 3. Health model

Reuse peer condition vocabulary:

`healthy` | `warning` | `high_risk` | `critical` | `unavailable`

| Rule (conceptual) | Condition |
|---|---|
| `fire_panel_ok == 0` | `critical` or `unavailable` |
| `service_up == 0` | `unavailable` |
| Extreme `space_temp_c` / high `hvac_load_pct` / high `power_draw_kw` | `warning` → `high_risk` → `critical` |
| Nominal continuous metrics + discrete OK/up | `healthy` |

**Thresholds:** When implemented in `health.py`, label every numeric band:

> **POC ASSUMPTION — NOT ENGINEERING STANDARD**

Calibrate bands to the Buildings simulator baselines/clamps so all states are demonstrable (same provenance pattern as Gas / Communications / Road `health.py`).

**Live condition remains rules-only** (`health.py`). ML (tier A) does **not** replace rule-based health.

---

## 4. Operational pipeline (initial)

```
Telemetry → Rule-based Health → Alerts → OI → Recommendations
```

U1.13+ (after M5) adds a **parallel** model-backed OI path:

```
Telemetry → ML artifacts → Model-backed recommendation drafts
```

- Rule-based and model-backed drafts are distinct; FE labels **RULE-BASED** vs **MODEL-BASED**.
- No automatic Work Orders from either path.
- Existing WO schema is reusable (`utility` string).
- Technicians use `utility_kinds` including `buildings` (see §8b).

---

## 5. Simulator (intent for U1.3)

Document only in U1.0 — implement in U1.3. (Implemented.)

- Tick cadence ~5 s
- CLI modes: `normal` | `degrading` | `mixed`
- Sticky FSM for `fire_panel_ok` / `service_up` (not a per-tick random boolean)
- Gradual drift for continuous metrics under degradation intensity
- **Package layout:** copy Gas / Road simulator package pattern — **not** Water `ScenarioEngine` special-case

### Mixed-zone demo map — LOCKED (U1.0.1)

Peer parity with Gas / Communications / Road. Telemetry **drivers only**; health / alerts remain rule-based when those phases land.

| Zone | Intensity under `mixed` |
|---|---|
| `zone-a` | `NORMAL` |
| `zone-b` | `NORMAL` |
| `zone-c` | `DEGRADING` |
| `zone-d` | `STRONG_DEGRADING` |

> **POC ASSUMPTION — corridor demo topology**  
> Two normal (A/B) + two abnormal (C/D) zones for corridor demos — not a facilities-engineering standard.

---

## 6. Digital Twin (frozen targets — implemented U1.9)

Parameter-first DT parameters (**max 5**, from §2):

1. `space_temp_c`
2. `hvac_load_pct`
3. `power_draw_kw`
4. `fire_panel_ok`
5. `service_up`

No random sliders. Deterministic threshold what-if only.  
**ML panels are separate surfaces** — Twin does not consume Prophet/XGBoost artifacts.

---

## 7. Dependencies (U1.10)

- Current `DependencyType` supports **`supplies` only**.
- U1.10 adds illustrative Power → Buildings edges:
  - `DEP-POC-007`: `FDR-A-01` → `HVAC-A-01`
  - `DEP-POC-008`: `FDR-C-01` → `HVAC-C-01`
- Honesty: illustrative POC — **not** verified electrical topology.
- Buildings is **dependent-only** — **must not** be a `SUPPLIES` **source** in U1.
- Impact = potentially affected; does **not** mutate live health / telemetry.
- **ML does not invent new topology** — Power→Buildings impact unchanged by U1.13.

---

## 8. Frontend (U1.12 live · U1.13.5 ML panels done)

Route: `/buildings` (U1.12 done · U1.13.5 ML panels live)

Live sections: status, zones, telemetry, health, alerts, recommendations, GIS, Digital Twin, Operations, Mission Control + `LIVE_UTILITY_KINDS` + merge honesty.

**U1.13.5 FE (live):**

- `/buildings` + `/ai` Buildings context — **HVAC load forecast panel** + **HVAC PdM panel**
- Keep rule-based recommendations; add model-backed PdM drafts via OI
- Label **MODEL-BASED · XGBoost** vs **RULE-BASED · condition**
- GET never trains; Train is operator-initiated; show artifact/readiness honesty
- Unavailable artifact → clear empty state (**not** fake curves)
- Persistence fallback adopted (Road pattern) — `fallback_used` honesty on forecast GET

### 8b. Technicians / WOs (U1.7)

- Buildings specialists: `TEC-B-BLD-01`…`TEC-B-BLD-04` with `utility_kinds: ["buildings"]`.
  (Water already owns `TEC-B-01` / `TEC-B-02` — same ID disambiguation as Comm `TEC-C-COM-*`.)
- Seed WOs: `WO-SEED-006` (HVAC-C-01, high), `WO-SEED-007` (FIRE-A-01, medium) — open/unassigned.
- `TEC-M-01` does **not** include `buildings` (specialist-only assign path).
- Human-initiated WOs only — **no auto-WO from alerts/OI/ML**.

---

## 8c. Weather / environment

- Asset `weather_exposure` / flood metadata only (seed profile fields when U1.2 runs).
- Weather / environment **must not** mutate Buildings health (rules or ML).

---

## 9. Implementation principles

1. Reuse generic Asset / Sensor / Telemetry / Alert / WO / GIS point infrastructure.
2. Follow peer plugin package layout under `app/utilities/buildings/`.
3. Buildings-specific behavior stays in this domain package.
4. Do **not** change Water / Power / Gas / Communications / Road behavior.
5. Do not invent metrics outside §2.
6. Buildings remains a SUPPLIES **target only** — never a SUPPLIES source (U1.10).
7. Preserve existing API and migration conventions.
8. Register plugin only when U1.1 implements it (`bootstrap_plugins` + `ENABLED_UTILITIES`).
9. ML (U1.13) follows §0 ladder + §12 locks — does **not** replace rule health.

---

## 10. Suggested U1 phase sequence

| Phase | Content |
|---|---|
| **U1.0** | This contract (done) |
| U1.1 | Plugin + metrics (done) |
| U1.2 | Seed (16 assets · zones A–D) (done) |
| U1.3 | Simulator (Gas/Road layout · mixed A/B NORMAL · C DEGRADING · D STRONG_DEGRADING) (done) |
| U1.4 | Health (done) |
| U1.5 | Alerts + OI (done) |
| U1.6 | Dashboard API (done) |
| U1.7 | Technicians + optional WO seeds (done) |
| U1.8 | GIS (done) |
| U1.9 | Digital Twin parameters (done) |
| U1.10 | Dependencies (Power → Buildings) (done) |
| U1.11 | Resilience slice (done) |
| U1.12 | FE `/buildings` + Mission Control + live-utilities + merge honesty (done) |
| **U1.13.0** | ML contract amendment (tier C → A; §0 ladder; §12 locks) — **done** |
| **U1.13.1** | Dataset + readiness (`app/ml/buildings/`) — Road-like gate: 2h span + ≥10 resampled points; horizon stub 1h @ 1min — **done** |
| **U1.13.2** | Prophet HVAC load forecast + APIs — GET never trains; Persistence fallback when no artifact — **done** |
| **U1.13.3** | XGBoost HVAC PdM + APIs — single artifact `xgboost_buildings_hvac_pdm.pkl` — **done** |
| **U1.13.4** | OI model-backed drafts (`buildings_xgboost_maintenance_risk`) — **done** |
| **U1.13.5** | FE panels (`/buildings`, `/ai`) — **done** |
| **U1.13.6** | Tests + train-when-ready / ML closure — **done (this phase)** |
| U1.14 / U1.15 | Full Buildings operational + ML corridor smoke (after 13.6) |

---

## 11. Repository anchors (verified at contract / U1.13.0 time)

| Item | Location / fact |
|---|---|
| `UtilityKind.BUILDINGS` | Exists in `app/domain/enums.py` (`"buildings"`) |
| Plugin folder | `app/utilities/buildings/` (live through U1.12) |
| Live FE kinds | `LIVE_UTILITY_KINDS` includes `buildings` (U1.12) |
| Mock Buildings types | `Admin Block`, `HVAC Plant`, `Fire System`, `Utility Block` (`predict-corridor/src/lib/mock/corridor.ts`) |
| Mock Buildings honesty | `utl-buildings` offline scaffold (~16 assets, unavailable) — not live KPIs |
| Mixed demo map | §5 LOCKED: A/B `NORMAL` · C `DEGRADING` · D `STRONG_DEGRADING` |
| Telemetry value type | `float` (`app/domain/models/telemetry.py`) |
| Dependency type | `supplies` only (`DependencyType`) |
| Five live non-Buildings utilities | Water + Power + Gas + Communications + Road — **unchanged** by U1.13 |
| ML package | `app/ml/buildings/` — dataset, Prophet, XGBoost PdM (U1.13.1–13.3) |
| Forecast artifact | Per-HVAC `prophet_buildings_hvac_load_{asset_id}.pkl` |
| PdM artifact | Single shared `xgboost_buildings_hvac_pdm.pkl` |
| OI rule code | `buildings_xgboost_maintenance_risk` (source=`maintenance`) |
| FE panels | `BuildingsHvacLoadForecastPanel` + `BuildingsHvacPredictiveMaintenancePanel` on `/buildings` + `/ai` |

---

## 12. Buildings ML locks — tier A (U1.13 closed)

**ML tier: A — HVAC predictive decision support — LIVE (U1.13.0–U1.13.6)**

| Item | Lock |
|---|---|
| Forecast target | `hvac_load_pct` on `hvac_plant` only (`HVAC-*-01`) |
| Forecast model | Prophet (Road/Gas pattern); **GET never trains**; Persistence fallback when no Prophet artifact |
| Optional secondary | `space_temp_c` forecast — **OOS for U1.13** (deferred) |
| PdM scope | `hvac_plant` only |
| PdM features (from existing metrics) | `hvac_load_pct`, `space_temp_c`, `power_draw_kw` (+ short rolling stats as Gas does) |
| PdM labels | POC synthetic/risk labeling from Buildings health stress bands — **POC ASSUMPTION, not certified RUL** |
| PdM artifact | **Single** corridor file `xgboost_buildings_hvac_pdm.pkl` (not per-asset) |
| Explicit OOS for ML | `fire_panel_ok`, `service_up`, admin/util as PdM entities, fire “prediction”, billing energy, BACnet |
| Live condition | Still rules-only `health.py` — ML does **not** replace rule health |
| Twin | Still threshold what-if; ML panels are separate surfaces |
| Deps | Power→Buildings impact unchanged; ML does **not** invent new topology |
| WO | No auto-create from ML; **human-initiated only** |
| OI | `buildings_xgboost_maintenance_risk` drafts; fire/service remain `buildings_*` rule codes |

### APIs (live)

| Surface | Path | Grain / peer |
|---|---|---|
| Forecast | `/predictions/buildings/forecast/...` (status, readiness, train, get) | Per `hvac_plant` — **Road-like** |
| PdM | `/predictions/buildings/maintenance/...` (train, status, list/get) | Shared HVAC model — **Gas-like** |

### Honesty

- Unavailable artifact → clear empty state (**not** fake curves).
- Persistence fallback adopted (U1.13.2) — `fallback_used=true` when Prophet artifact missing.
- **GET forecast / GET predict never train**; Train is explicit POST only.
- Fire/service remain **rules-only** (alerts + OI telemetry drafts).
- Mission Control Buildings health remains **rule scores** — not ML risk.

### M0 summary (Buildings) — closed

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **live** |
| Target metric | `hvac_load_pct` (forecast); PdM features from `hvac_load_pct` / `space_temp_c` / `power_draw_kw` |
| Entity grain | **Asset** (`hvac_plant` / `HVAC-*-01`) |
| OOS discretes | `fire_panel_ok`, `service_up` — rules/alerts only |
| Horizon / readiness | `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`; forecast horizon `1h @ 1min` |
| FE surfaces | `/buildings` + `/ai` Buildings context — **done** |
| Deps | ML does not replace `SUPPLIES` impact |
| Weather/env | Must not mutate Buildings health |
| Closure | **U1.13.6** — focused tests + ML smoke; next U1.14/U1.15 full corridor smoke then U2 |

---

*U1.13.6 — Buildings ML tier A closed. Rules health unchanged; Prophet per-HVAC; single XGBoost PdM artifact; OI model drafts; FE panels on `/buildings` + `/ai`.*
