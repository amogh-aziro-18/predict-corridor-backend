# U2 — Renewables Domain Contract (FROZEN)

**Status:** **U2 Renewables closed** (ops U2.1–12 + ML U2.13 live · **U2.14 smoke done**)  
**Scope:** POC only — not a certified plant metering / SCADA / market-operations OS  
**ML tier (M0):** **A — generation forecast + inverter PdM** (Prophet + XGBoost) — **U2.13.0–U2.13.6 done**

This document freezes Renewables domain locks. Water, Power, Gas, Communications, Road, and
Buildings behavior must remain unchanged by Renewables ML work.

**Mock is not truth.** FE catalog `utl-renewables` is a neutralized placeholder (zones A–D,
~12 assets, unavailable KPIs — U2.12). Live ops come from `GET /dashboard/renewables`
(~12 seed assets). Do not restore 59-asset / A+C theater KPIs as live truth.
Rules health ≠ ML risk; Power→INV deps are illustrative POC only.

---

## 0. Platform ML ladder (by reference)

Renewables **must** follow the platform ML ladder defined in
[`app/utilities/buildings/DOMAIN_CONTRACT.md`](../buildings/DOMAIN_CONTRACT.md) **§0**
(M0–M7 + selection rules). Do **not** rewrite that ladder here.

**U2.0 M0 decisions** (this contract):

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) |
| Forecast target | `active_power_kw` on `solar_array` and `wind_turbine` (per-asset, Road-like) |
| PdM scope | `inverter_station` only — single shared corridor XGBoost (Gas-like) |
| Entity grain | **Asset** |
| OOS for ML | AQI as XGBoost label; billing-grade energy; `inverter_online` as forecast target; SCADA vendor tags |
| Deps | ML does **not** replace `SUPPLIES` impact |
| Weather/env | **Must not** mutate Renewables rule health (see §4) |

Full M1–M7 implementation is **U2.13.1–U2.13.6** — **done (ML closed)**.

---

## 1. Domain scope

### In scope (initial POC)

| Asset type key | Role | GIS | Mock label (FE catalog) |
|---|---|---|---|
| `solar_array` | PV / solar array | Point (lat/lon) | Solar Array |
| `wind_turbine` | Wind turbine | Point (lat/lon) | Wind Turbine |
| `inverter_station` | Inverter / grid-following station | Point (lat/lon) | Inverter Station |

### Topology (seed intent for U2.2) — LOCKED

- **12 assets:** zones **A, B, C, D** × one of each type (`solar_array`, `wind_turbine`, `inverter_station`).
- Corridor demo intent: **2 normal + 2 abnormal** zones under simulator `mixed` mode (see §5).
- Live seed + FE (U2.12) use this topology; mock `utl-renewables` is a neutralized catalog placeholder only.

### Deterministic ID pattern (intent only — do not invent live rows in U2.0)

| Type | Prefix | Examples (A / B / C / D) |
|---|---|---|
| `solar_array` | `SOL-` | `SOL-A-01`, `SOL-B-01`, `SOL-C-01`, `SOL-D-01` |
| `wind_turbine` | `WT-` | `WT-A-01`, `WT-B-01`, `WT-C-01`, `WT-D-01` |
| `inverter_station` | `INV-` | `INV-A-01`, `INV-B-01`, `INV-C-01`, `INV-D-01` |

Follow peer seed catalog conventions when U2.2 seeds. IDs above are the frozen naming pattern only.

### Explicitly out of scope (U2)

- SCADA vendor tags / proprietary plant protocols
- Curtailment markets, ancillary-services bidding, PPA billing
- Battery SoC fleets / BESS optimization
- Satellite irradiance products (Open-Meteo is enough for POC)
- Full interconnection studies / verified grid topology
- SCADA / markets / BESS / satellite products (still OOS for U2; ML surface is tier A only — U2.13 closed)

---

## 2. Metric contract (ONLY these six)

All `Telemetry.value` values are **float**. No string statuses.

> **POC ASSUMPTION — NOT CERTIFIED PLANT METERING.**

| Key | Unit | Nature | Typical assets |
|---|---|---|---|
| `active_power_kw` | kW | Continuous | all three (generation / output) |
| `energy_today_kwh` | kWh | Continuous | `solar_array`, `wind_turbine` (daily counter proxy — sim may ramp; **not** billing-grade) |
| `solar_irradiance_wm2` | W/m² | Continuous | `solar_array` only |
| `wind_speed_ms` | m/s | Continuous | `wind_turbine` only |
| `inverter_efficiency_pct` | % | Continuous | `inverter_station` |
| `inverter_online` | 0–1 | Discrete | `inverter_station` (`1.0` online / `0.0` fault) |

### Per-type metric subsets (U2.1 `ASSET_TYPE_METRICS` intent)

| Asset type | Metrics |
|---|---|
| `solar_array` | `active_power_kw`, `energy_today_kwh`, `solar_irradiance_wm2` |
| `wind_turbine` | `active_power_kw`, `energy_today_kwh`, `wind_speed_ms` |
| `inverter_station` | `active_power_kw`, `inverter_efficiency_pct`, `inverter_online` |

### Deferred / not suitable (do not add in U2)

SCADA object IDs, string `inverter_status` / `turbine_status`, curtailment setpoints, market bid MW, battery SoC %, reactive power MVAR, PPA settlement series, satellite/NWP product IDs beyond Open-Meteo.

---

## 3. Health model (rules-only live condition)

Reuse peer condition vocabulary:

`healthy` | `warning` | `high_risk` | `critical` | `unavailable`

| Rule (conceptual) | Condition |
|---|---|
| `inverter_online` &lt; 0.5 | `unavailable` or `critical` (discrete fault dominates) |
| Sustained severe power shortfall vs nominal / efficiency collapse | `critical` |
| Elevated power or efficiency stress vs nominal | `high_risk` |
| Extreme resource metrics (irradiance / wind) with stressed output | `high_risk` or `warning` (POC bands) |
| Mild sustained degradation | `warning` |
| Online + nominal telemetry | `healthy` |

**Thresholds:** When implemented in `health.py`, label every numeric band:

> **POC ASSUMPTION — NOT ENGINEERING / GRID-CODE STANDARD**

Calibrate bands to the Renewables simulator baselines/clamps so all states are demonstrable
(same provenance pattern as Buildings / Gas `health.py`).

**Hard lock:** Weather / environment APIs **must not** set condition directly.
Live condition is derived from **telemetry only** (rules). Weather may drive *simulator*
metric walks (§4) — that is not a health overwrite from the weather service.

`assessment_kind` remains `rule_based_condition_assessment` for live condition.

---

## 4. Weather / environment alignment (Renewables-specific — CORE)

Renewables is weather-sensitive by domain. Alignment with existing corridor weather/env
stacks is **required honesty**, not a license to invent a parallel stack.

### Existing corridor surfaces (unchanged ownership)

| Surface | Role | Must not |
|---|---|---|
| Open-Meteo weather (`/weather`, weather impact, weather alerts) | Corridor / zone-centroid context | Mutate Renewables `asset.health` or rule condition |
| Open-Meteo air quality (`/environment`) | Evidence / impact context | Mutate Renewables `asset.health` or rule condition |

### Allowed / required for this domain

1. **Seed metadata:** `weather_exposure` **high** on `solar_array` and `wind_turbine` (planning metadata only — not a live health input).
2. **Simulator telemetry drivers (U2.3):** May modulate `solar_irradiance_wm2`, `wind_speed_ms`, and/or `active_power_kw` using:
   - scenario intensity (NORMAL / DEGRADING / STRONG_DEGRADING), and/or
   - live Open-Meteo samples when available  
   Document as **POC ASSUMPTION**. If the weather provider is down → **scenario-only walks** (honest fallback — no fabricated “live weather” claim).
3. **OI (U2.5):** Extend weather/env recommendation copy to call out **renewables generation risk** when wind / precip / temp / AQI signals fire and structured impact allows `renewables` among affected utilities. **Do not** invent a parallel weather recommendation stack.
4. **Optional later slice:** Renewables **rule** alerts when low generation + adverse weather signal in the same zone — still an explicit combined assessment path; **never** silent health overwrite from weather/env services.
5. **Weather alerts** stay `source=weather` / existing cross_utility fingerprint unless a dedicated renewables-weather alert code is **explicitly** scoped in a later phase.

### Forbidden

- Weather or environment services writing Renewables `asset.health` / condition / status.
- Using AQI (or weather alert severity alone) as an XGBoost **label** (§0 / §12).
- Claiming certified resource assessment or plant-grade irradiance products.

---

## 5. Simulator scenario modes (intent — U2.3)

| Mode | Behavior |
|---|---|
| `normal` | All zones healthy-range walks (optional Open-Meteo modulation when available) |
| `degrading` | Corridor-wide elevated stress |
| `mixed` | **LOCKED map:** A/B `NORMAL` · C `DEGRADING` · D `STRONG_DEGRADING` |

Mixed map mirrors Buildings / Gas / Road corridor demo topology. Scenario names **must not**
become health labels or ML features.

---

## 6. Operational pipeline

```
Telemetry → Rule-based Health → Alerts → OI → Recommendations
```

- No auto-create work orders from alerts, OI, or ML (human-initiated only).
- Weather/env drafts may mention renewables generation risk (§4) without replacing rule health.
- Model-backed PdM drafts (tier A) arrive only after U2.13 OI bridge — distinct rule codes from telemetry `renewables_*` drafts.

---

## 7. Dependencies (intent only — **not** U2.0 / U2.1)

- Dependency type: **`SUPPLIES` only**.
- **Illustrative POC narrative (LOCKED preference):**
  - **Primary:** Power feeder → inverter — e.g. `FDR-*-01` `SUPPLIES` `INV-*-01` (grid-following / station supply).
  - **Optional honesty path:** selected `INV-A-01` / `INV-C-01` → local Power feeder as illustrative generation contribution — if used, label **not verified interconnection**.
- Recommend **2 edges** in U2.10 (zones **A + C**), Buildings/Road style.
- Exact edge IDs are frozen in the deps phase — not here.
- Renewables **must not** become an unconstrained `SUPPLIES` mesh.
- Impact = potentially affected; does **not** mutate live health / telemetry.
- **ML does not invent new topology.**

---

## 8. Frontend (U2.12 live · U2.13.5 ML panels done)

Route: `/renewables` (U2.12 done · U2.13.5 ML panels live).

Live sections: status, zones, telemetry, health, alerts, rule recommendations, GIS, Digital Twin,
Operations, Mission Control + `LIVE_UTILITY_KINDS` + merge honesty.

**U2.13.5 FE (live):** forecast + PdM panels on `/renewables` + `/ai`;
GET never trains; MODEL vs RULE labels; Persistence/unavailable honesty.

---

## 8b. Technicians / WOs (U2.7)

- Renewables specialists: `TEC-REN-01` … `TEC-REN-04` with `utility_kinds: ["renewables"]`
  (avoid ID collisions with Water `TEC-B-*`, Buildings `TEC-B-BLD-*`, Comm `TEC-C-COM-*`).
- Optional seed WOs later (≈2) — open/unassigned.
- Human-initiated WOs only — **no auto-WO from alerts/OI/ML**.

---

## 9. Implementation principles

1. Reuse generic Asset / Sensor / Telemetry / Alert / WO / GIS point infrastructure.
2. Follow peer plugin package layout under `app/utilities/renewables/`.
3. Renewables-specific behavior stays in this domain package.
4. Do **not** change Water / Power / Gas / Communications / Road / Buildings behavior.
5. Do not invent metrics outside §2.
6. Copy-**by-layer**, not blind clone (Buildings/Road for forecast grain; Gas for PdM/OI; Comm for rules discipline).
7. Mock is not truth — **contract topology wins**.
8. Preserve existing API and migration conventions.
9. Register plugin only when U2.1 implements it (`bootstrap_plugins` + `ENABLED_UTILITIES`).
10. ML (U2.13) follows Buildings §0 ladder + this contract’s M0 — does **not** replace rule health.
11. Realistic POC domain language throughout — no fake certified metering claims.

---

## 10. Suggested U2 phase sequence

| Phase | Content |
|---|---|
| **U2.0** | Architecture contract (frozen) — **done** |
| U2.1 | Plugin + metrics — **done** |
| U2.2 | Seed (12 assets · zones A–D · IDs §1) — **done** |
| U2.3 | Simulator (mixed map + optional Open-Meteo modulation) — **done** |
| U2.4 | Health (rules-only; POC bands) — **done** |
| U2.5 | Alerts + OI — **done** |
| U2.6 | Dashboard + corridor — **done** |
| U2.7 | Technicians + optional WO seeds — **done** |
| U2.8 | GIS — **done** |
| U2.9 | Digital Twin parameters — **done** |
| U2.10 | Power→Renewables deps (DEP-POC-009/010, A+C) — **done** |
| U2.11 | Resilience slice — **done** |
| U2.12 | FE live `/renewables` + Mission Control + kill mock theater — **done** |
| **U2.13.0** | ML contract amendment (tier A freeze; §12 path/readiness locks) — **done** |
| **U2.13.1** | Dataset + readiness (`app/ml/renewables/`) — Buildings/Road gate: `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`; horizon stub `1h @ 1min` — **done** |
| **U2.13.2** | Prophet `active_power_kw` forecast + APIs (per `SOL-*` / `WT-*`) — GET never trains; Persistence fallback when no artifact — **done** |
| **U2.13.3** | XGBoost inverter PdM + APIs — single shared `xgboost_renewables_inverter_pdm.pkl` — **done** |
| **U2.13.4** | OI model-backed drafts (`renewables_xgboost_maintenance_risk`) — **done** |
| **U2.13.5** | FE panels (`/renewables`, `/ai`) — Train buttons + MODEL vs RULE — **done** |
| **U2.13.6** | Tests + train-when-ready / ML closure — **done** |
| **U2.14** | Full Renewables operational + ML corridor smoke — **done (this phase)** |
| *(next)* | Outside this contract: U3 catalog utility / Wave B / Reports — only if chosen |

---

## 11. Repository anchors (verified at U2.13.0 time)

| Item | Location / fact |
|---|---|
| `UtilityKind.RENEWABLES` | Live in enums / registry / corridor (U2.1+) |
| Plugin folder | `app/utilities/renewables/` — operational through U2.12 |
| Live FE kinds | `LIVE_UTILITY_KINDS` includes `renewables` (U2.12) |
| Mock Renewables honesty | `utl-renewables` neutralized placeholder (~12 assets, unavailable) — not live KPIs |
| Mock type labels | `Solar Array`, `Wind Turbine`, `Inverter Station` |
| Seed topology | 12 assets · zones A–D · `SOL-*` / `WT-*` / `INV-*` |
| Deps | `DEP-POC-009` / `DEP-POC-010` Power→INV (illustrative POC) |
| Live non-Renewables utilities | Water + Power + Gas + Communications + Road + Buildings — **unchanged** by U2.13 |
| Weather / env | Existing Open-Meteo `/weather` + `/environment` — ownership unchanged |
| ML package | `app/ml/renewables/` — dataset, Prophet, XGBoost PdM (U2.13.1–13.3) |
| Forecast artifacts | Per-asset `prophet_renewables_active_power_{asset_id}.pkl` (`SOL-*` / `WT-*`) |
| PdM artifact | Single shared `xgboost_renewables_inverter_pdm.pkl` |
| OI rule code | `renewables_xgboost_maintenance_risk` (source=`maintenance`) — **U2.13.4 done** |
| FE ML panels | `/renewables` + `/ai` — **U2.13.5 done** |

---

## 12. Renewables ML locks — tier A (U2.13 closed)

**ML tier: A — generation forecast + inverter PdM — LIVE (U2.13.0–U2.13.6)**

| Item | Lock |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **do not reopen** |
| Forecast target | `active_power_kw` on `solar_array` + `wind_turbine` (`SOL-*`, `WT-*`) — per-asset, **Road-like** |
| Forecast model | Prophet per-asset; **GET never trains**; Persistence / unavailable honesty |
| PdM scope | `inverter_station` only (`INV-*`) |
| PdM features | `active_power_kw`, `inverter_efficiency_pct` (+ optional resource/context metrics — **not** AQI as label) |
| PdM packaging | **One shared corridor artifact** (Gas-like) — not per-inverter files unless a later amendment |
| PdM labels | POC operational-risk from efficiency / online / power stress bands — **POC ASSUMPTION, not certified RUL** |
| Explicit OOS for ML | AQI as XGBoost **label**; billing-grade `energy_today_kwh`; `inverter_online` as **forecast** target; SCADA tags; curtailment markets |
| Live condition | Still rules-only `health.py` — ML does **not** replace rule health |
| Weather | May inform forecast features / sim drivers; **must not** mutate rule health |
| Deps | Power→Renewables impact unchanged by ML; ML does **not** invent topology |
| WO | No auto-create from ML; **human-initiated only** |
| Twin | Still threshold what-if; ML panels are separate surfaces (U2.13.5) |

### Path freeze (live)

| Surface | Frozen path / name | Peer |
|---|---|---|
| Package | `app/ml/renewables/` | Buildings `app/ml/buildings/` |
| Forecast APIs | `/predictions/renewables/forecast/...` (status, readiness, train, get) | Road-like per `SOL-*` / `WT-*` |
| PdM APIs | `/predictions/renewables/maintenance/...` (train, status, list/get) | Gas-like shared inverter model |
| Forecast artifacts | `prophet_renewables_active_power_{asset_id}.pkl` (per solar/wind asset) | Buildings per-HVAC Prophet dirs |
| PdM artifact | `xgboost_renewables_inverter_pdm.pkl` (single shared) | `xgboost_buildings_hvac_pdm.pkl` |
| OI rule code | `renewables_xgboost_maintenance_risk` | `buildings_xgboost_maintenance_risk` |

### Readiness / horizon peers (live in `app/ml/renewables/constants.py`)

Copy Buildings / Road gate pattern:

| Constant | Peer value (Buildings / Road) |
|---|---|
| `MIN_SPAN_FOR_POC_READY` | `timedelta(hours=2)` |
| `MIN_RESAMPLED_POINTS_FOR_POC` | `10` |
| `PREFERRED_RESAMPLE_FREQ` | `"1min"` (fallback `"1s"`) |
| `DEFAULT_FORECAST_HORIZON` | `timedelta(hours=1)` |
| `DEFAULT_FORECAST_INTERVAL` | `"1min"` |
| `MIN_TRAINING_POINTS_PROPHET` | `10` (after readiness gate) |

POC ASSUMPTION — not a plant metering / forecast-accuracy standard.

### U2.13.0–U2.13.6 checklist — **done**

| Phase | Content | Status |
|---|---|---|
| **U2.13.0** | Path / readiness / sequence freeze | **done** |
| **U2.13.1** | Dataset + readiness loader under `app/ml/renewables/` | **done** |
| **U2.13.2** | Prophet `active_power_kw` + forecast APIs; Persistence fallback | **done** |
| **U2.13.3** | XGBoost inverter PdM + maintenance APIs; shared `.pkl` | **done** |
| **U2.13.4** | OI model-backed `renewables_xgboost_*` drafts | **done** |
| **U2.13.5** | FE panels on `/renewables` + `/ai` (Train + MODEL vs RULE) | **done** |
| **U2.13.6** | Tests + train-when-ready / ML closure | **done** |

### Honesty

- Unavailable artifact → clear empty state (**not** fake curves).
- GET forecast / GET predict **never** train; Train is explicit POST only.
- Persistence fallback adopted (U2.13.2) — `fallback_used=true` when Prophet artifact missing.
- Weather provider down → sim scenario-only; UI must not claim live weather modulation.
- Mission Control / dashboard Renewables health remains **rule scores** — not ML risk.

### M0 summary (Renewables) — closed

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) |
| Forecast | `active_power_kw` on `solar_array` + `wind_turbine` (per-asset) |
| PdM | `inverter_station` only; one shared corridor artifact |
| Entity grain | **Asset** |
| OOS | AQI as label; billing `energy_today_kwh`; `inverter_online` as forecast target |
| Horizon / readiness | `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`; forecast `1h @ 1min` |
| FE surfaces | `/renewables` + `/ai` — **live (U2.13.5)** |
| Deps | ML does not replace `SUPPLIES` impact |
| Weather/env | Must not mutate Renewables rule health |
| Closure | **U2.13.6** ML + **U2.14** ops+ML corridor smoke — **U2 Renewables closed** |

---

*U2.14 — Renewables U2 closed (ops U2.1–12 + ML U2.13 live). Mock theater non-authoritative; rules health ≠ ML risk; Power→INV illustrative. Next work is outside this contract (U3 / Wave B / Reports — only if chosen).*
