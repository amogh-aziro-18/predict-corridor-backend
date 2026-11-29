# U3 — Airport Domain Contract (FROZEN)

**Status:** **Airport U3 closed** — ops U3.1–U3.12 + ML U3.13.0–U3.13.6 + corridor smoke **U3.14 done**  
**Scope:** POC only — not a certified airside / ICAO / ATC / AODB / airline-ops OS  
**ML tier (M0):** **A — terminal HVAC forecast + fuel-farm PdM** (Prophet + XGBoost) — paths / readiness / sequence frozen in §12; runtime + FE + closure + corridor smoke complete

This document freezes Airport domain locks. Ops through U3.12, ML through U3.13.6, and corridor
smoke U3.14 are **done**. Water, Power, Gas, Communications, Road, Buildings, and Renewables
behavior must remain unchanged by Airport work.

**Mock is not truth.** Live ops come from `GET /dashboard/airport` (U3.12 — ~16 seed assets ·
zones A–D). FE catalog `utl-airport` remains a neutralized scaffold fallback only — do **not**
treat zone-c-only mock theater as seed topology. Rules health ≠ ML risk; Power/Water→Airport
deps are illustrative POC only.

**Port** remains out of scope for the daily-city corridor (Phase A) — not part of this contract.

---

## 0. Platform ML ladder (by reference)

Airport **must** follow the platform ML ladder defined in
[`app/utilities/buildings/DOMAIN_CONTRACT.md`](../buildings/DOMAIN_CONTRACT.md) **§0**
(M0–M7 + selection rules). Do **not** rewrite that ladder here.

**M0 decisions** (U3.0 freeze · **re-affirmed U3.13.0** — do not reopen):

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) |
| Forecast target | `hvac_load_pct` on `terminal_hvac` (per-asset, Buildings/Road-like) |
| PdM scope | `fuel_farm` only — single shared corridor XGBoost (Gas-like) |
| Entity grain | **Asset** |
| OOS for ML | AQI as XGBoost label; `*_ok` / `pump_online` as forecast targets; ATC/radar/SCADA vendor tags; certified fuel RUL |
| Deps | ML does **not** replace `SUPPLIES` impact |
| Weather/env | **Must not** mutate Airport rule health (see §4) |

Full M1–M7 implementation is **U3.13.1–U3.13.6** — **closed** (U3.13.0 was path / readiness /
sequence freeze only; runtime + FE + closure landed in 13.1–13.6).

---

## 1. Domain scope

### In scope (initial POC)

| Asset type key | Role | GIS | Mock label (FE catalog) |
|---|---|---|---|
| `airfield_lighting` | Runway / airfield lighting | Point (lat/lon) | Runway / airfield lighting |
| `fuel_farm` | Fuel farm | Point (lat/lon) | Fuel farm |
| `terminal_hvac` | Terminal HVAC / terminal facility | Point (lat/lon) | Terminal HVAC |
| `apron_drainage` | Apron drainage | Point (lat/lon) | Apron drainage |

### Topology (seed intent for U3.2) — LOCKED

- **16 assets:** zones **A, B, C, D** × one of each type
  (`airfield_lighting`, `fuel_farm`, `terminal_hvac`, `apron_drainage`).
- Corridor demo intent: **2 normal + 2 abnormal** zones under simulator `mixed` mode (see §5).
- Live seed + FE (U3.12) use this topology; mock `utl-airport` (historically zone-c-only catalog) is
  **non-authoritative** — **this contract wins**.

### Deterministic ID pattern (intent only — do not invent live rows in U3.0)

| Type | Prefix | Examples (A / B / C / D) |
|---|---|---|
| `airfield_lighting` | `RWY-` | `RWY-A-01`, `RWY-B-01`, `RWY-C-01`, `RWY-D-01` |
| `fuel_farm` | `FUEL-` | `FUEL-A-01`, `FUEL-B-01`, `FUEL-C-01`, `FUEL-D-01` |
| `terminal_hvac` | `TRM-` | `TRM-A-01`, `TRM-B-01`, `TRM-C-01`, `TRM-D-01` |
| `apron_drainage` | `APR-` | `APR-A-01`, `APR-B-01`, `APR-C-01`, `APR-D-01` |

Follow peer seed catalog conventions when U3.2 seeds. IDs above are the frozen naming pattern only.

### Explicitly out of scope (U3)

- Real ATC, AODB, airline ops, slot management
- Certified airside lighting / fuel QA / ICAO standards enforcement
- Radar / vendor SCADA object IDs / proprietary plant protocols
- **Port** (already skipped for daily-city corridor — Phase A)
- Full flight-ops geometry, runway polygons, multi-apron CAD
- ML package / train APIs / FE Train panels until **U3.13.1+** (U3.13.0 = doc amendment only)
- RWY / APR forecast targets or per-farm PdM artifacts without a **later** contract amendment

---

## 2. Metric contract (ONLY these eight)

All `Telemetry.value` values are **float**. No string statuses. Discrete faults as float `0` / `1`.

> **POC ASSUMPTION — NOT AIRPORT-CERTIFIED / NOT AIRSIDE METERING STANDARD.**

| Key | Unit | Nature | Types |
|---|---|---|---|
| `power_draw_kw` | kW | Continuous | all four |
| `lighting_ok` | 0–1 | Discrete | `airfield_lighting` (`1.0` ok / `0.0` fault) |
| `fuel_level_pct` | % | Continuous | `fuel_farm` |
| `fuel_system_ok` | 0–1 | Discrete | `fuel_farm` (`1.0` ok / `0.0` fault) |
| `space_temp_c` | °C | Continuous | `terminal_hvac` |
| `hvac_load_pct` | % | Continuous | `terminal_hvac` |
| `drainage_level_pct` | % | Continuous | `apron_drainage` |
| `pump_online` | 0–1 | Discrete | `apron_drainage` (`1.0` online / `0.0` offline) |

### Per-type metric subsets (U3.1 `ASSET_TYPE_METRICS` intent)

| Asset type | Metrics |
|---|---|
| `airfield_lighting` | `power_draw_kw`, `lighting_ok` |
| `fuel_farm` | `power_draw_kw`, `fuel_level_pct`, `fuel_system_ok` |
| `terminal_hvac` | `power_draw_kw`, `space_temp_c`, `hvac_load_pct` |
| `apron_drainage` | `power_draw_kw`, `drainage_level_pct`, `pump_online` |

### Deferred / not suitable (do not add in U3)

ATC strip status strings, AODB flight keys, runway visual range (RVR) certified series, fuel batch QA
codes, airline gate assignment, slot IDs, radar tracks, string `lighting_status` / `pump_status`,
AQI as an Airport telemetry key, billing-grade energy.

---

## 3. Health model (rules-only live condition)

Reuse peer condition vocabulary:

`healthy` | `warning` | `high_risk` | `critical` | `unavailable`

| Rule (conceptual) | Condition |
|---|---|
| `lighting_ok` / `fuel_system_ok` / `pump_online` &lt; 0.5 | `unavailable` or `critical` (discrete fault dominates) |
| Sustained severe continuous stress vs nominal (fuel level collapse, HVAC overload, drainage flood) | `critical` |
| Elevated continuous stress vs nominal | `high_risk` |
| Mild sustained degradation | `warning` |
| Discrete ok + nominal continuous telemetry | `healthy` |

**Thresholds:** When implemented in `health.py`, label every numeric band:

> **POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD**

Calibrate bands to the Airport simulator baselines/clamps so all states are demonstrable
(same provenance pattern as Buildings / Renewables `health.py`).

**Hard lock:** Weather / environment APIs **must not** set condition directly.
Live condition is derived from **telemetry only** (rules). Weather may drive *simulator*
metric walks (§4) — that is not a health overwrite from the weather service.

`assessment_kind` remains `rule_based_condition_assessment` for live condition.

---

## 4. Weather / environment alignment (Airport-specific — CORE)

Airport ops are weather-sensitive (surface / drainage / airfield lighting stress). Alignment with
existing corridor weather/env stacks is **required honesty**, not a license to invent a parallel
stack.

### Existing corridor surfaces (unchanged ownership)

| Surface | Role | Must not |
|---|---|---|
| Open-Meteo weather (`/weather`, weather impact, weather alerts) | Corridor / zone-centroid context | Mutate Airport `asset.health` or rule condition |
| Open-Meteo air quality (`/environment`) | Evidence / impact context | Mutate Airport `asset.health` or rule condition |

### Allowed / required for this domain

1. **Seed metadata:** `weather_exposure` **high** on `airfield_lighting`, `apron_drainage`, and
   optionally `terminal_hvac` (planning metadata only — not a live health input).
2. **Simulator telemetry drivers (U3.3):** May modulate `drainage_level_pct`, `lighting_ok` stress
   proxies, and/or `power_draw_kw` / HVAC load using:
   - scenario intensity (NORMAL / DEGRADING / STRONG_DEGRADING), and/or
   - live Open-Meteo samples when available  
   Document as **POC ASSUMPTION**. If the weather provider is down → **scenario-only walks**
   (honest fallback — no fabricated “live weather” claim).
3. **OI (U3.5):** Extend weather/env recommendation copy for **airport ops risk** when structured
   impact allows `airport` among affected utilities, e.g.:
   - precip → apron / drainage & surface risk
   - wind / adverse weather codes → airfield ops / lighting stress narrative  
   **Do not** invent a parallel weather recommendation stack.
4. **Optional later slice:** Airport **rule** alerts when adverse weather signal + stressed
   telemetry in the same zone — still an explicit combined assessment path; **never** silent health
   overwrite from weather/env services.
5. **Weather alerts** stay `source=weather` / existing cross_utility fingerprint unless a dedicated
   airport-weather alert code is **explicitly** scoped in a later phase.

### Forbidden

- Weather or environment services writing Airport `asset.health` / condition / status.
- Using AQI (or weather alert severity alone) as an XGBoost **label** (§0 / §12).
- Claiming certified airside weather / RVR / ICAO ops products.

---

## 5. Simulator scenario modes (intent — U3.3)

| Mode | Behavior |
|---|---|
| `normal` | All zones healthy-range walks (optional Open-Meteo modulation when available) |
| `degrading` | Corridor-wide elevated stress |
| `mixed` | **LOCKED map:** A/B `NORMAL` · C `DEGRADING` · D `STRONG_DEGRADING` |

Mixed map mirrors Buildings / Gas / Road / Renewables corridor demo topology. Scenario names
**must not** become health labels or ML features.

---

## 6. Operational pipeline

```
Telemetry → Rule-based Health → Alerts → OI → Recommendations
```

- No auto-create work orders from alerts, OI, or ML (human-initiated only).
- Weather/env drafts may mention airport ops risk (§4) without replacing rule health.
- Model-backed PdM drafts (tier A) arrive only after U3.13 OI bridge — distinct rule codes from
  telemetry `airport_*` drafts.

---

## 7. Dependencies (intent only — **not** U3.0 / U3.1)

- Dependency type: **`SUPPLIES` only**.
- Airport is **dependent-only** — never a `SUPPLIES` source.
- **Illustrative POC narrative (LOCKED preference):**
  - **Power:** `FDR-A-01` → `TRM-A-01` (or `RWY-A-01`); `FDR-C-01` → `TRM-C-01`
  - **Water:** `PMP-A-01` or `TNK-A-01` → `TRM-A-01`; `PMP-C-01` or `TNK-C-01` → `TRM-C-01`
- Recommend **~4 edges** in U3.10 (zones **A + C** × Power + Water), Buildings/Renewables style.
- Exact edge IDs are frozen in the deps phase — not here.
- Airport **must not** become an unconstrained `SUPPLIES` mesh.
- Impact = potentially affected; does **not** mutate live health / telemetry.
- **ML does not invent new topology.**
- Label edges **illustrative / not verified facility topology**.

---

## 8. Frontend (U3.12 live · U3.13.5 ML panels done)

Route: `/airport` (**U3.12 done** — live command center; **U3.13.5** Train + MODEL vs RULE panels).

Live sections: status/KPIs, zones A–D, asset tables by type, telemetry freshness, health/condition,
open alerts, rule + model recommendations, Twin CTA, Operations/techs links, corridor context, GIS,
Mission Control merge via `LIVE_UTILITY_KINDS` including `airport`.

**U3.12 killed mock theater** for Airport (same honesty pattern as Renewables U2.12).
`utl-airport` remains a neutralized catalog scaffold fallback only — not ops truth.

**U3.13.5 done:** TRM Prophet HVAC forecast + shared FUEL XGBoost PdM panels on `/airport` + `/ai`;
explicit Train actions; Persistence/unavailable honesty; MODEL vs RULE badges;
GET never trains.

---

## 8b. Technicians / WOs (U3.7)

- Airport specialists: `TEC-APT-01` … `TEC-APT-04` with `utility_kinds: ["airport"]`
  (avoid ID collisions with Water `TEC-B-*`, Buildings `TEC-B-BLD-*`, Comm `TEC-C-COM-*`,
  Renewables `TEC-REN-*`).
- Optional seed WOs later (≈2) — open/unassigned.
- Human-initiated WOs only — **no auto-WO from alerts/OI/ML**.

---

## 9. Implementation principles

1. Reuse generic Asset / Sensor / Telemetry / Alert / WO / GIS point infrastructure.
2. Follow peer plugin package layout under `app/utilities/airport/`.
3. Airport-specific behavior stays in this domain package.
4. Do **not** change Water / Power / Gas / Communications / Road / Buildings / Renewables behavior.
5. Do not invent metrics outside §2.
6. Copy-**by-layer**, not blind clone (Buildings/Road for forecast grain; Gas for PdM/OI; Comm for
   rules discipline; Renewables for weather/env OI honesty).
7. Mock is not truth — **contract topology wins** (16 assets · A–D · not zone-c-only mock).
8. Preserve existing API and migration conventions.
9. Register plugin only when U3.1 implements it (`bootstrap_plugins` + `ENABLED_UTILITIES`).
10. ML (U3.13) follows Buildings §0 ladder + this contract’s M0 — does **not** replace rule health.
11. Realistic POC domain language throughout — no fake certified airside / ICAO claims.
12. Port stays out of product surfaces (Phase A) — do not reintroduce via Airport work.

---

## 10. Suggested U3 phase sequence

| Phase | Content | Status |
|---|---|---|
| **U3.0** | Architecture contract (frozen) — DOC ONLY | **done** |
| U3.1 | Plugin + metrics | **done** |
| U3.2 | Seed (16 assets · zones A–D · IDs §1) | **done** |
| U3.3 | Simulator (mixed map + optional Open-Meteo modulation) | **done** |
| U3.4 | Health (rules-only; POC bands) | **done** |
| U3.5 | Alerts + OI (incl. weather/env airport ops copy) | **done** |
| U3.6 | Dashboard + corridor | **done** |
| U3.7 | Technicians (`TEC-APT-*`) + optional WO seeds | **done** |
| U3.8 | GIS | **done** |
| U3.9 | Digital Twin parameters | **done** |
| U3.10 | Power+Water→Airport deps (~4 edges, A+C) | **done** |
| U3.11 | Resilience slice | **done** |
| U3.12 | FE live `/airport` + Mission Control + kill mock theater | **done** |
| **U3.13.0** | ML contract amendment (tier A freeze; §12 path/readiness/sequence locks) | **done** |
| **U3.13.1** | Dataset + readiness (`app/ml/airport/`) — Buildings/Road gate peers | **done** |
| **U3.13.2** | Prophet `hvac_load_pct` forecast + APIs (per `TRM-*`) — GET never trains; Persistence fallback | **done** |
| **U3.13.3** | XGBoost fuel-farm PdM + APIs — single shared artifact | **done** |
| **U3.13.4** | OI model-backed drafts (`airport_xgboost_maintenance_risk`) | **done** |
| **U3.13.5** | FE panels (`/airport`, `/ai`) — Train + MODEL vs RULE | **done** |
| **U3.13.6** | Tests + train-when-ready / ML closure | **done** |
| **U3.14** | Full Airport operational + ML corridor smoke | **done** |

---

## 11. Repository anchors (verified at U3.13.0 time)

| Item | Location / fact |
|---|---|
| `UtilityKind` airport | Enum / plugin live (U3.1+) |
| Plugin folder | `app/utilities/airport/` — **ops runtime live** (U3.1–U3.11) |
| Live FE kinds | `LIVE_UTILITY_KINDS` **includes `airport`** (corridor length **9** after Rail U4 close; U3.12 Airport live) |
| FE command center | `/airport` live — rule-only; wired to `GET /dashboard/airport` |
| Mock Airport honesty | `utl-airport` neutralized scaffold fallback only — not live KPIs; zone-c-only mock ≠ seed |
| Mock type labels | Runway / airfield lighting · Fuel farm · Terminal HVAC · Apron drainage |
| Seed topology | 16 assets · zones A–D · `RWY-*` / `FUEL-*` / `TRM-*` / `APR-*` (**live**) |
| Deps | Power FDR + Water PMP/TNK → TRM (A+C) — illustrative POC (**U3.10 done**) |
| Live non-Airport utilities | Water + Power + Gas + Communications + Road + Buildings + Renewables — **unchanged** by U3 |
| Weather / env | Existing Open-Meteo `/weather` + `/environment` — ownership unchanged; weather ≠ Airport health |
| ML package | `app/ml/airport/` — dataset + Prophet + shared fuel PdM + OI (**U3.13.1–13.4 done**) |
| Forecast artifact intent | Per-asset `prophet_airport_hvac_load_{asset_id}.pkl` (`TRM-*` only) |
| PdM artifact intent | Single shared `xgboost_airport_fuel_farm_pdm.pkl` |
| OI rule code | `airport_xgboost_maintenance_risk` (source=`maintenance`) — **U3.13.4 done** |
| FE ML panels | **U3.13.5 done** — `/airport` + `/ai` Train + MODEL vs RULE |
| ML closure | **U3.13.6 done** — `tests/test_airport_ml_closure_u136.py` (train-when-ready + GET-never-trains) |
| Corridor smoke | **U3.14 done** — `tests/test_airport_closure_smoke_u314.py` |
| Port | Out of scope — not reintroduced |

---

## 12. Airport ML locks — tier A (M0) · **U3.13.0 amendment**

**ML tier: A — terminal HVAC forecast + fuel-farm PdM**  
**U3.13.0 = path / readiness / sequence freeze only** — no `app/ml/airport/` train code, prediction
routers, `.pkl` artifacts, OI `airport_xgboost_*` drafts, or FE Train panels in this phase.

**Do not reopen tier A.** Do **not** add RWY / APR forecast targets or per-farm PdM `.pkl` files
without a later contract amendment.

| Item | Lock |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **do not reopen** |
| Forecast target | `hvac_load_pct` on `terminal_hvac` (`TRM-*`) — per-asset, **Buildings/Road-like** |
| Forecast model | Prophet per-asset; **GET never trains**; Persistence fallback when no artifact; unavailable → empty |
| Forecast APIs | `/predictions/airport/forecast/...` (status, readiness, train, get) |
| Forecast artifact | `prophet_airport_hvac_load_{asset_id}.pkl` |
| PdM scope | `fuel_farm` only (`FUEL-*`) |
| PdM features | `power_draw_kw`, `fuel_level_pct`, `fuel_system_ok` (+ optional context — **not** AQI as label) |
| PdM packaging | **One shared corridor artifact** (Gas/Buildings-like) — not per-farm files unless a later amendment |
| PdM APIs | `/predictions/airport/maintenance/...` (train, status, list/get) |
| PdM artifact | `xgboost_airport_fuel_farm_pdm.pkl` |
| PdM labels | POC operational-risk from fuel level / system-ok / power stress bands — **POC ASSUMPTION, not certified RUL** |
| OI code | `airport_xgboost_maintenance_risk` (distinct from telemetry `airport_*`) |
| Package | `app/ml/airport/` — **create in U3.13.1, not .0** |
| Explicit OOS for ML | AQI as XGBoost **label**; `lighting_ok` / `fuel_system_ok` / `pump_online` as **forecast** targets; ATC/radar/SCADA tags; certified fuel RUL / airside accuracy claims |
| Live condition | Still rules-only `health.py` — ML does **not** replace rule health; rules health ≠ ML risk |
| Weather | May inform forecast features / sim drivers; **must not** mutate rule health |
| Deps | Power/Water→Airport impact unchanged by ML; ML does **not** invent topology |
| WO | No auto-create from ML; **human-initiated only** |
| Twin | Still threshold what-if; ML panels are separate surfaces (**U3.13.5 done**) |

### Path freeze (implement U3.13.1+)

| Surface | Frozen path / name | Peer |
|---|---|---|
| Package | `app/ml/airport/` | Buildings / Renewables ML packages |
| Forecast APIs | `/predictions/airport/forecast/...` (status, readiness, train, get) | Buildings HVAC Prophet per `TRM-*` |
| PdM APIs | `/predictions/airport/maintenance/...` (train, status, list/get) | Gas / Buildings shared PdM packaging |
| Forecast artifacts | `prophet_airport_hvac_load_{asset_id}.pkl` (per terminal HVAC) | Buildings per-HVAC Prophet |
| PdM artifact | `xgboost_airport_fuel_farm_pdm.pkl` (single shared) | `xgboost_buildings_hvac_pdm.pkl` / renewables inverter |
| OI rule code | `airport_xgboost_maintenance_risk` | `buildings_xgboost_maintenance_risk` / renewables peer |

### Readiness / horizon peers (mirror in U3.13.1 constants)

Copy Buildings / Road / Renewables gate pattern — state these constants in
`app/ml/airport/constants.py` at **U3.13.1** (not this phase):

| Constant | Peer value (Buildings / Road / Renewables) |
|---|---|
| `MIN_SPAN_FOR_POC_READY` | `timedelta(hours=2)` |
| `MIN_RESAMPLED_POINTS_FOR_POC` | `10` |
| `PREFERRED_RESAMPLE_FREQ` | `"1min"` (fallback `"1s"`) |
| `DEFAULT_FORECAST_HORIZON` | `timedelta(hours=1)` |
| `DEFAULT_FORECAST_INTERVAL` | `"1min"` |
| `MIN_TRAINING_POINTS_PROPHET` | `10` (after readiness gate) |

POC ASSUMPTION — not an airside forecast-accuracy / fuel-RUL standard.

### Explicit sequence lock (U3.13.0–U3.13.6)

| Phase | Content | Code? | Status |
|---|---|---|---|
| **U3.13.0** | Path / readiness / sequence freeze | Doc | **done** |
| **U3.13.1** | Dataset + readiness constants/loader under `app/ml/airport/` | Yes | **done** |
| **U3.13.2** | Prophet HVAC `hvac_load_pct` forecast + APIs + Persistence fallback | Yes | **done** |
| **U3.13.3** | Shared XGBoost fuel-farm PdM + maintenance APIs | Yes | **done** |
| **U3.13.4** | OI `airport_xgboost_maintenance_risk` drafts | Yes | **done** |
| **U3.13.5** | FE Train + MODEL vs RULE on `/airport` + `/ai` | Yes | **done** |
| **U3.13.6** | Tests + train-when-ready / ML closure | Yes | **done** |

### Honesty

- Unavailable artifact → clear empty state (**not** fake curves).
- GET forecast / GET predict **never** train; Train is explicit POST only (from U3.13.2/13.3; FE from U3.13.5).
- Persistence fallback when no Prophet artifact (adopt in U3.13.2).
- Weather provider down → sim scenario-only; UI must not claim live weather modulation.
- Mission Control / dashboard Airport health remains **rule scores** — not ML risk; weather ≠ health.
- `/airport` + `/ai` ML panels live as of U3.13.5 (Train explicit; GET never trains; Persistence/unavailable honesty).

### M0 summary (Airport) — frozen at U3.13.0

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **do not reopen** |
| Forecast | `hvac_load_pct` on `terminal_hvac` (per-asset `TRM-*`) |
| PdM | `fuel_farm` only; one shared corridor artifact |
| Entity grain | **Asset** |
| OOS | AQI as label; `*_ok` / `pump_online` as forecast targets; ATC/SCADA; certified fuel RUL; RWY/APR forecast / per-farm PdM without amendment |
| Horizon / readiness | `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`; preferred `"1min"` / fallback `"1s"`; forecast `1h @ 1min`; `MIN_TRAINING_POINTS_PROPHET=10` |
| FE surfaces | `/airport` ops live (U3.12); ML panels **U3.13.5 done** |
| Deps | ML does not replace `SUPPLIES` impact; Airport dependent-only |
| Weather/env | Must not mutate Airport rule health |
| OI | **U3.13.4 done**; FE **U3.13.5 done**; closure **U3.13.6 done**; corridor smoke **U3.14 done** |

---

## Review summary (U3.13.0)

| Topic | Lock |
|---|---|
| Zones / assets | A–D × 4 types = **16** (`RWY` / `FUEL` / `TRM` / `APR`) — **live** |
| Metrics | 8 floats only; per-type subsets; discrete `*_ok` / `pump_online` as 0–1 |
| Health | Rules-only; discrete &lt; 0.5 dominates; weather/env never write condition |
| Weather | Real Open-Meteo context; sim modulation OK; OI copy extend; provider-down → scenario-only |
| Deps | `SUPPLIES` only; Power+Water → Airport (A+C · ~4 edges); dependent-only; illustrative — **U3.10 done** |
| FE | `/airport` + MC merge live (**U3.12 done**); mock theater non-authoritative; corridor `LIVE_UTILITY_KINDS` length **9** (Airport + Rail; Port out of scope) |
| ML | Tier **A** frozen; Prophet `hvac_load_pct` on TRM; shared XGBoost on FUEL; sequence 13.1–13.6; **no runtime in 13.0** |
| Techs / WOs | `TEC-APT-01…04`; human-initiated WOs only |
| OOS | ATC/AODB/airline ops; certified airside standards; Port; RWY/APR forecast / per-farm PdM without amendment |

---

*U3.14 — Airport corridor closure smoke (ops U3.1–12 + ML U3.13). Seed → mixed sim → dashboard/GIS/deps/resilience/twin/techs/WOs/OI + ML cold honesty. Airport U3 closed. Next work is outside this contract (Rail U4 / checkup / …).*
