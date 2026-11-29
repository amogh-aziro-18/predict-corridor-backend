# U4 — Rail Domain Contract (FROZEN)

**Status:** **Rail U4 closed** — ops **U4.1–U4.12** + ML **U4.13.0–U4.13.6** + corridor smoke **U4.14** done  
**Scope:** POC only — not a certified railway / CENELEC / EN 50126 / ETCS / CBTC / interlocking OS  
**ML tier (M0):** **A — traction load forecast + signalling PdM** (Prophet + XGBoost) — closed under U4.13.6 / U4.14  

This document freezes Rail domain locks. Ops through **U4.12** are live (`/rail` + ML panels
from U4.13.5; `LIVE_UTILITY_KINDS` length **9**). ML package, prediction routers, shared SIG
PdM, OI `rail_xgboost_maintenance_risk`, FE Train, and corridor smoke are **done**. Water, Power,
Gas, Communications, Road, Buildings, Renewables, and **closed Airport (U3)** behavior must remain
unchanged. **Do not reopen Airport or Port.**

**Mock is not truth.** FE catalog `utl-rail` is a neutralized scaffold fallback — **U4.12 killed
mock theater** for Rail ops; **this contract wins** (12 assets · zones A–D). Rules health ≠ ML
risk; Power→Rail deps are illustrative POC only.

**Port** remains out of scope for the daily-city corridor (Phase A) — not part of this contract.
**Airport U3** is closed — do not reopen Airport topology, metrics, or ML locks via Rail work.

---

## 0. Platform ML ladder (by reference)

Rail **must** follow the platform ML ladder defined in
[`app/utilities/buildings/DOMAIN_CONTRACT.md`](../buildings/DOMAIN_CONTRACT.md) **§0**
(M0–M7 + selection rules). Do **not** rewrite that ladder here.

**M0 decisions** (U4.0 freeze · **re-affirmed U4.13.0** — do not reopen):

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) |
| Forecast target | `traction_load_pct` on `traction_substation` (per-asset, Buildings/Airport-like) |
| PdM scope | `signalling_cabin` only — single shared corridor XGBoost (Gas/Airport fuel-farm-like) |
| Entity grain | **Asset** |
| OOS for ML | AQI as XGBoost label; `*_ok` / `substation_online` as **forecast** targets; ETCS/CBTC/interlocking vendor tags; certified RAMS / CENELEC RUL; SID forecast / per-cabin PdM / traction-only PdM without later amendment |
| Deps | ML does **not** replace `SUPPLIES` impact |
| Weather/env | **Must not** mutate Rail rule health (see §4) |

Full M1–M7 implementation is **U4.13.1–U4.13.6** — **not** U4.13.0 (this phase is path /
readiness / sequence re-affirm only — amend §12; do not create ML runtime).

---

## 1. Domain scope

### In scope (initial POC)

| Asset type key | Role | GIS | Mock label (FE catalog) |
|---|---|---|---|
| `signalling_cabin` | Signalling / interlocking cabin | Point (lat/lon) | Signalling Cabin |
| `traction_substation` | Traction power substation | Point (lat/lon) | Traction Substation |
| `freight_siding` | Freight siding / yard edge | Point (lat/lon) | Freight Siding |

### Topology (seed intent for U4.2) — LOCKED

- **12 assets:** zones **A, B, C, D** × one of each type
  (`signalling_cabin`, `traction_substation`, `freight_siding`).
- Corridor demo intent: **2 normal + 2 abnormal** zones under simulator `mixed` mode (see §5).
- Mock `utl-rail` (zone-b/d-only catalog) is **non-authoritative** — **this contract wins**.

### Deterministic ID pattern (intent only — do not invent live rows in U4.0)

| Type | Prefix | Examples (A / B / C / D) |
|---|---|---|
| `signalling_cabin` | `SIG-` | `SIG-A-01`, `SIG-B-01`, `SIG-C-01`, `SIG-D-01` |
| `traction_substation` | `TRAC-` | `TRAC-A-01`, `TRAC-B-01`, `TRAC-C-01`, `TRAC-D-01` |
| `freight_siding` | `SID-` | `SID-A-01`, `SID-B-01`, `SID-C-01`, `SID-D-01` |

Follow peer seed catalog conventions when U4.2 seeds. IDs above are the frozen naming pattern only.
Prefixes must not collide with Water / Power / Gas / Comm / Road / Buildings / Renewables / Airport.

### Explicitly out of scope (U4)

- Real interlocking logic, ETCS / CBTC, timetable / passenger CIS, train describer systems
- Certified RAMS / CENELEC / EN 50126 / EN 50128 / EN 50129 claims
- Vendor SCADA object IDs / proprietary traction-plant protocols
- **Port** (already skipped for daily-city corridor — Phase A)
- Full track geometry, kilometrage chains, multi-track CAD, passenger station CIS
- Changing **closed Airport (U3)** or Renewables / Buildings behavior
- ML package / train APIs / FE Train panels until **U4.13.1+** (U4.0 = doc freeze only; U4.13.0 = doc re-affirm)
- SID / freight forecast targets or per-cabin PdM `.pkl` files without a **later** contract amendment
- Traction-only PdM instead of signalling (tier A PdM is **SIG-*** — do not reopen without amendment)

---

## 2. Metric contract (ONLY these seven)

All `Telemetry.value` values are **float**. No string statuses. Discrete faults as float `0` / `1`.

> **POC ASSUMPTION — NOT RAILWAY-CERTIFIED / NOT CENELEC / EN 50126 METERING STANDARD.**

| Key | Unit | Nature | Types |
|---|---|---|---|
| `power_draw_kw` | kW | Continuous | all three |
| `signal_ok` | 0–1 | Discrete | `signalling_cabin` (`1.0` ok / `0.0` fault) |
| `interlocking_ok` | 0–1 | Discrete | `signalling_cabin` (`1.0` ok / `0.0` fault) |
| `traction_load_pct` | % | Continuous | `traction_substation` |
| `voltage_kv` | kV | Continuous | `traction_substation` |
| `substation_online` | 0–1 | Discrete | `traction_substation` (`1.0` online / `0.0` offline) |
| `siding_occupancy_pct` | % | Continuous | `freight_siding` |

### Explicit metric choices (U4.0)

| Choice | Decision | Rationale |
|---|---|---|
| `voltage_kv` | **Kept** | Useful continuous traction companion to `traction_load_pct` without exceeding ~8 keys |
| `throughput_cars_per_h` | **Omitted** | Fights POC honesty (timetable / yard CIS adjacent); do not add without amendment |

### Per-type metric subsets (U4.1 `ASSET_TYPE_METRICS` intent)

| Asset type | Metrics |
|---|---|
| `signalling_cabin` | `power_draw_kw`, `signal_ok`, `interlocking_ok` |
| `traction_substation` | `power_draw_kw`, `traction_load_pct`, `voltage_kv`, `substation_online` |
| `freight_siding` | `power_draw_kw`, `siding_occupancy_pct` |

### Deferred / not suitable (do not add in U4)

Timetable slot IDs, train consist strings, ETCS movement authorities, interlocking route strings,
passenger CIS board text, axle-counter certified series, string `signal_status` / `substation_status`,
AQI as a Rail telemetry key, billing-grade traction energy, `throughput_cars_per_h`.

---

## 3. Health model (rules-only live condition)

Reuse peer condition vocabulary:

`healthy` | `warning` | `high_risk` | `critical` | `unavailable`

| Rule (conceptual) | Condition |
|---|---|
| `signal_ok` / `interlocking_ok` / `substation_online` &lt; 0.5 | `unavailable` or `critical` (discrete fault dominates) |
| Sustained severe continuous stress vs nominal (traction overload, voltage collapse, siding occupancy flood) | `critical` |
| Elevated continuous stress vs nominal | `high_risk` |
| Mild sustained degradation | `warning` |
| Discrete ok + nominal continuous telemetry | `healthy` |

**Thresholds:** When implemented in `health.py`, label every numeric band:

> **POC ASSUMPTION — NOT RAILWAY / CENELEC / EN 50126 CERTIFIED**

Calibrate bands to the Rail simulator baselines/clamps so all states are demonstrable
(same provenance pattern as Airport / Buildings / Renewables `health.py`).

**Hard lock:** Weather / environment APIs **must not** set condition directly.
Live condition is derived from **telemetry only** (rules). Weather may drive *simulator*
metric walks (§4) — that is not a health overwrite from the weather service.

`assessment_kind` remains `rule_based_condition_assessment` for live condition.

---

## 4. Weather / environment alignment (Rail-specific — CORE)

Rail ops can be weather-sensitive (traction demand, outdoor signalling / siding stress). Alignment
with existing corridor weather/env stacks is **required honesty**, not a license to invent a
parallel stack.

### Existing corridor surfaces (unchanged ownership)

| Surface | Role | Must not |
|---|---|---|
| Open-Meteo weather (`/weather`, weather impact, weather alerts) | Corridor / zone-centroid context | Mutate Rail `asset.health` or rule condition |
| Open-Meteo air quality (`/environment`) | Evidence / impact context | Mutate Rail `asset.health` or rule condition |

### Allowed / required for this domain

1. **Seed metadata:** `weather_exposure` **high** on `freight_siding` and optionally
   `signalling_cabin` / outdoor-facing traction context (planning metadata only — not a live
   health input).
2. **Simulator telemetry drivers (U4.3):** May modulate `traction_load_pct`, `siding_occupancy_pct`,
   and/or discrete stress proxies using:
   - scenario intensity (NORMAL / DEGRADING / STRONG_DEGRADING), and/or
   - live Open-Meteo samples when available  
   Document as **POC ASSUMPTION**. If the weather provider is down → **scenario-only walks**
   (honest fallback — no fabricated “live weather” claim).
3. **OI (U4.5):** Extend weather/env recommendation copy for **rail ops risk** when structured
   impact allows `rail` among affected utilities, e.g.:
   - precip / freeze → outdoor signalling / siding occupancy narrative
   - heat → traction load stress narrative  
   **Do not** invent a parallel weather recommendation stack.
4. **Optional later slice:** Rail **rule** alerts when adverse weather signal + stressed
   telemetry in the same zone — still an explicit combined assessment path; **never** silent health
   overwrite from weather/env services.
5. **Weather alerts** stay `source=weather` / existing cross_utility fingerprint unless a dedicated
   rail-weather alert code is **explicitly** scoped in a later phase.

### Forbidden

- Weather or environment services writing Rail `asset.health` / condition / status.
- Using AQI (or weather alert severity alone) as an XGBoost **label** (§0 / §12).
- Claiming certified railway weather / RAMS / CENELEC ops products.

---

## 5. Simulator scenario modes (intent — U4.3)

| Mode | Behavior |
|---|---|
| `normal` | All zones healthy-range walks (optional Open-Meteo modulation when available) |
| `degrading` | Corridor-wide elevated stress |
| `mixed` | **LOCKED map:** A/B `NORMAL` · C `DEGRADING` · D `STRONG_DEGRADING` |

Mixed map mirrors Buildings / Gas / Road / Renewables / Airport corridor demo topology. Scenario
names **must not** become health labels or ML features.

---

## 6. Operational pipeline

```
Telemetry → Rule-based Health → Alerts → OI → Recommendations
```

- No auto-create work orders from alerts, OI, or ML (human-initiated only).
- Weather/env drafts may mention rail ops risk (§4) without replacing rule health.
- Model-backed PdM drafts (tier A) arrive only after U4.13 OI bridge — distinct rule codes from
  telemetry `rail_*` drafts.

---

## 7. Dependencies (intent only — **not** U4.0 / U4.1)

- Dependency type: **`SUPPLIES` only**.
- Rail is **dependent-only** — never a `SUPPLIES` source.
- **Illustrative POC narrative (LOCKED preference):**
  - **Power → Traction (primary):** `FDR-A-01` → `TRAC-A-01`; `FDR-C-01` → `TRAC-C-01`
  - **Power → Signalling (optional fill):** `FDR-A-01` → `SIG-A-01`; `FDR-C-01` → `SIG-C-01`
- Recommend **~2–4 edges** in U4.10 (zones **A + C**), Airport/Renewables style — **not** a dense mesh.
- Exact edge IDs are frozen in the deps phase — not here.
- Rail **must not** become an unconstrained `SUPPLIES` mesh.
- Impact = potentially affected; does **not** mutate live health / telemetry.
- **ML does not invent new topology.**
- Label edges **illustrative / not verified facility topology**.

---

## 8. Frontend (**U4.12 done** · ML panels **U4.13.5 done**)

Route: `/rail` — **live** command center (**U4.12 done**) with rule-based ops plus explicit-Train
ML panels (**U4.13.5 done**).

Live sections (peer Airport / Renewables ops): status/KPIs, zones A–D, asset tables by type,
telemetry freshness, health/condition, open alerts, rule recommendations, Twin CTA,
Operations/techs links, corridor context, GIS, Mission Control merge via `LIVE_UTILITY_KINDS`
**including `rail`** (corridor live kinds are **9** — done).

**U4.12 killed mock theater** for Rail (same honesty pattern as Airport U3.12 / Renewables U2.12).
`utl-rail` remains a neutralized catalog scaffold fallback only — not ops truth.

**U4.13.5 FE (done):** `RailTractionLoadForecastPanel` (TRAC-* select · readiness · chart ·
Persistence badge · per-asset **Train Prophet**) and `RailSignallingPredictiveMaintenancePanel`
(shared SIG artifact · corridor **Train signalling PdM** · ranked risks · `model_not_trained` empty,
no synthetic scores) on `/rail` + `/ai`. Hooks/API in `use-rail-live.ts` / `railApi.ts`; helpers +
`RAIL_ML_MODEL_DISCLAIMER` in `rail-intelligence.ts`. Recommendations labelled
`rail_xgboost_*` → **MODEL-BASED · XGBoost**, other `rail_*` → **RULE-BASED · condition**.
GET never trains (Train = explicit POST only); model ≠ live health; not certified RUL/RAMS/CENELEC;
Create WO stays human-initiated.

Rule health on `/rail` is unchanged by ML; Train buttons exist only on the ML panels (U4.13.5).

---

## 8b. Technicians / WOs (U4.7)

- Rail specialists: `TEC-RL-01` … `TEC-RL-04` with `utility_kinds: ["rail"]`
  (avoid ID collisions with Water `TEC-B-*`, Buildings `TEC-B-BLD-*`, Comm `TEC-C-COM-*`,
  Renewables `TEC-REN-*`, Airport `TEC-APT-*`).
- Optional seed WOs later (≈2) — open/unassigned.
- Human-initiated WOs only — **no auto-WO from alerts/OI/ML**.

---

## 9. Implementation principles

1. Reuse generic Asset / Sensor / Telemetry / Alert / WO / GIS point infrastructure.
2. Follow peer plugin package layout under `app/utilities/rail/`.
3. Rail-specific behavior stays in this domain package.
4. Do **not** change Water / Power / Gas / Communications / Road / Buildings / Renewables /
   **Airport** behavior.
5. Do not invent metrics outside §2.
6. Copy-**by-layer**, not blind clone (Airport/Renewables for ops ladder; Buildings/Road for
   forecast grain; Gas for PdM/OI; Comm for rules discipline).
7. Mock is not truth — **contract topology wins** (12 assets · A–D · not zone-b/d-only mock).
8. Preserve existing API and migration conventions.
9. Register plugin only when U4.1 implements it (`bootstrap_plugins` + `ENABLED_UTILITIES`).
10. ML (U4.13) follows Buildings §0 ladder + this contract’s M0 — does **not** replace rule health.
11. Realistic POC domain language throughout — no fake certified railway / CENELEC claims.
12. Port stays out of product surfaces (Phase A) — do not reintroduce via Rail work.

---

## 10. Suggested U4 phase sequence

| Phase | Content | Status |
|---|---|---|
| **U4.0** | Architecture contract (frozen) — DOC ONLY | **done** (this file) |
| **U4.1** | Plugin + metrics | **done** |
| **U4.2** | Seed (12 assets · zones A–D · IDs §1) | **done** |
| **U4.3** | Simulator (mixed map A/B normal · C/D degrading + optional Open-Meteo modulation) | **done** |
| **U4.4** | Health (rules-only; POC bands) | **done** |
| **U4.5** | Alerts + OI (incl. weather/env rail ops copy) | **done** |
| **U4.6** | Dashboard + corridor | **done** |
| **U4.7** | Technicians (`TEC-RL-*`) + optional WO seeds | **done** |
| **U4.8** | GIS | **done** |
| **U4.9** | Digital Twin parameters | **done** |
| **U4.10** | Power→Rail deps (~2–4 edges, A+C · FDR→TRAC / optional SIG) | **done** |
| **U4.11** | Resilience slice | **done** |
| **U4.12** | FE live `/rail` + Mission Control + kill mock theater (`LIVE_UTILITY_KINDS` += `rail`; length **9**) | **done** |
| **U4.13.0** | ML contract amendment (tier A re-affirm; §12 path/readiness/sequence locks) | **done** (this amendment) |
| **U4.13.1** | Dataset + readiness (`app/ml/rail/`) — Buildings/Airport gate peers | **done** |
| **U4.13.2** | Prophet `traction_load_pct` forecast + APIs (per `TRAC-*`) — GET never trains; Persistence fallback | **done** |
| **U4.13.3** | XGBoost signalling PdM + APIs — single shared artifact | **done** |
| **U4.13.4** | OI model-backed drafts (`rail_xgboost_maintenance_risk`) | **done** |
| **U4.13.5** | FE panels (`/rail`, `/ai`) — Train + MODEL vs RULE | **done** |
| **U4.13.6** | Tests + train-when-ready / ML closure | **done** |
| **U4.14** | Full Rail operational + ML corridor smoke → **close Rail** | **done** |

---

## 11. Repository anchors (verified at U4.13.0 time)

| Item | Location / fact |
|---|---|
| `UtilityKind` rail | Enum / types + plugin registered (**U4.1+**) |
| Plugin folder | `app/utilities/rail/` — **U4.1–U4.11 done** (plugin · seed · sim · health · alerts/OI · dashboard · techs · GIS · Twin · deps · resilience) |
| Live FE kinds | `LIVE_UTILITY_KINDS` **includes `rail`** — length **9** (**U4.12 done**; Airport closed) |
| FE command center | `/rail` **live** (**U4.12**) + ML Train / forecast / PdM panels (**U4.13.5 done**); Mission Control / portfolio / merge / nav wired |
| Mock Rail honesty | `utl-rail` neutralized scaffold / catalog fallback — zone-b/d-only mock ≠ seed |
| Mock type labels | Signalling Cabin · Traction Substation · Freight Siding |
| Seed topology | **U4.2 done** — 12 assets · zones A–D · `SIG-*` / `TRAC-*` / `SID-*` + 36 sensors |
| Deps | Power FDR → TRAC + SIG (A+C · DEP-POC-015…018); illustrative POC (**U4.10 done**) |
| Live non-Rail utilities | Water + Power + Gas + Communications + Road + Buildings + Renewables + Airport — **unchanged** by U4 (FE live kinds = 9 with Rail) |
| Weather / env | Existing Open-Meteo `/weather` + `/environment` — ownership unchanged; weather ≠ Rail health |
| ML package | `app/ml/rail/` — **U4.13.1–U4.13.6 done** (constants · loader · dataset/readiness · baselines · Prophet · SIG-* features/labeling/PdM dataset/XGBoost; `/predictions/rail/forecast/…` + `/predictions/rail/maintenance/…`; OI `rail_xgboost_maintenance_risk`; FE Train panels; closure suite `test_rail_ml_closure_u136.py`) |
| Forecast artifact intent | Per-asset `prophet_rail_traction_load_{asset_id}.pkl` (`TRAC-*` only) |
| PdM artifact intent | Single shared `xgboost_rail_signalling_pdm.pkl` |
| OI rule code | `rail_xgboost_maintenance_risk` (source=`maintenance`) — U4.13.4 |
| FE ML panels | **U4.13.5 done** — `/rail` + `/ai` (Train Prophet per TRAC · Train shared SIG PdM · MODEL vs RULE labels) |
| Port | Out of scope — not reintroduced |
| Airport peer | **U3 closed** — do not mutate Airport contract / runtime via Rail |

---

## 12. Rail ML locks — tier A (M0) · **U4.13.0 amendment**

**ML tier: A — traction load forecast + signalling PdM**  
**U4.13.0 = path / readiness / sequence freeze only** — no `app/ml/rail/` train code, prediction
routers, `.pkl` artifacts, OI `rail_xgboost_*` drafts, or FE Train panels in this phase.

**Do not reopen tier A.** Do **not** add SID / freight forecast targets, traction-only PdM instead of
signalling, or per-cabin PdM `.pkl` files without a later contract amendment.

| Item | Lock |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **do not reopen** |
| Forecast target | `traction_load_pct` on `traction_substation` (`TRAC-*`) — per-asset, **Buildings/Airport-like** |
| Forecast model | Prophet per-asset; **GET never trains**; Persistence fallback when no artifact; unavailable → empty |
| Forecast APIs | `/predictions/rail/forecast/...` (status, readiness, train, get) |
| Forecast artifact | `prophet_rail_traction_load_{asset_id}.pkl` |
| PdM scope | `signalling_cabin` only (`SIG-*`) |
| PdM features | `power_draw_kw`, `signal_ok`, `interlocking_ok` (+ optional context — **not** AQI as label) |
| PdM packaging | **One shared corridor artifact** (Gas/Buildings/Airport-like) — not per-cabin files unless a later amendment |
| PdM APIs | `/predictions/rail/maintenance/...` (train, status, list/get) |
| PdM artifact | `xgboost_rail_signalling_pdm.pkl` |
| PdM labels | POC operational-risk from discrete signal/interlocking / power stress bands — **POC ASSUMPTION, not certified RUL / RAMS** |
| OI code | `rail_xgboost_maintenance_risk` (distinct from telemetry `rail_*`) |
| Package | `app/ml/rail/` — **create in U4.13.1, not .0** (path freeze only in 13.0) |
| Explicit OOS for ML | AQI as XGBoost **label**; `signal_ok` / `interlocking_ok` / `substation_online` as **forecast** targets; ETCS/CBTC/SCADA tags; certified RAMS / CENELEC RUL; SID forecast / traction-only PdM / per-cabin PdM without amendment |
| Live condition | Still rules-only `health.py` — ML does **not** replace rule health; rules health ≠ ML risk |
| Weather | May inform forecast features / sim drivers; **must not** mutate rule health |
| Deps | Power→Rail impact unchanged by ML; ML does **not** invent topology |
| WO | No auto-create from ML; **human-initiated only** |
| Twin | Still threshold what-if; ML panels are separate surfaces (U4.13.5 done) |

### Path freeze (implement U4.13.1+)

| Surface | Frozen path / name | Peer |
|---|---|---|
| Package | `app/ml/rail/` | Airport / Buildings / Renewables ML packages |
| Forecast APIs | `/predictions/rail/forecast/...` (status, readiness, train, get) | Airport HVAC / Buildings Prophet per `TRAC-*` |
| PdM APIs | `/predictions/rail/maintenance/...` (train, status, list/get) | Airport fuel / Gas / Buildings shared PdM packaging |
| Forecast artifacts | `prophet_rail_traction_load_{asset_id}.pkl` (per traction substation) | `prophet_airport_hvac_load_{asset_id}.pkl` |
| PdM artifact | `xgboost_rail_signalling_pdm.pkl` (single shared) | `xgboost_airport_fuel_farm_pdm.pkl` |
| OI rule code | `rail_xgboost_maintenance_risk` | `airport_xgboost_maintenance_risk` / renewables peer |

### Readiness / horizon peers (mirror in U4.13.1 constants)

Copy Buildings / Road / Renewables / Airport gate pattern — state these constants in
`app/ml/rail/constants.py` at **U4.13.1** (not this phase):

| Constant | Peer value (Buildings / Road / Renewables / Airport) |
|---|---|
| `MIN_SPAN_FOR_POC_READY` | `timedelta(hours=2)` |
| `MIN_RESAMPLED_POINTS_FOR_POC` | `10` |
| `PREFERRED_RESAMPLE_FREQ` | `"1min"` (fallback `"1s"`) |
| `DEFAULT_FORECAST_HORIZON` | `timedelta(hours=1)` |
| `DEFAULT_FORECAST_INTERVAL` | `"1min"` |
| `MIN_TRAINING_POINTS_PROPHET` | `10` (after readiness gate) |

POC ASSUMPTION — not a railway forecast-accuracy / RAMS / CENELEC standard.

### Explicit sequence lock (U4.13.0–U4.13.6)

| Phase | Content | Code? | Status |
|---|---|---|---|
| **U4.13.0** | Path / readiness / sequence freeze (this amendment) | Doc | **done** |
| **U4.13.1** | Dataset + readiness constants/loader under `app/ml/rail/` | Yes | **done** |
| **U4.13.2** | Prophet traction `traction_load_pct` forecast + APIs + Persistence fallback | Yes | **done** |
| **U4.13.3** | Shared XGBoost signalling PdM + maintenance APIs | Yes | **done** |
| **U4.13.4** | OI `rail_xgboost_maintenance_risk` drafts | Yes | **done** |
| **U4.13.5** | FE Train + MODEL vs RULE on `/rail` + `/ai` | Yes | **done** |
| **U4.13.6** | Tests + train-when-ready / ML closure | Yes | **done** |

### Honesty

- Unavailable artifact → clear empty state (**not** fake curves).
- GET forecast / GET predict **never** train; Train is explicit POST only (from U4.13.2/13.3; FE Train buttons live since U4.13.5).
- Persistence fallback when no Prophet artifact (adopt in U4.13.2).
- Weather provider down → sim scenario-only; UI must not claim live weather modulation.
- Mission Control / dashboard Rail health remains **rule scores** — not ML risk; weather ≠ health.
- `/rail` rule health stays rules-only (U4.12); ML UI arrived in U4.13.5 as separate panels (none in 13.0–13.4); Persistence ≠ Prophet; model ≠ live health.

### M0 summary (Rail) — frozen at U4.13.0

| Field | Value |
|---|---|
| Tier | **A** (Prophet + XGBoost) — **do not reopen** |
| Forecast | `traction_load_pct` on `traction_substation` (per-asset `TRAC-*`) |
| PdM | `signalling_cabin` only; one shared corridor artifact |
| Entity grain | **Asset** |
| OOS | AQI as label; `*_ok` / `substation_online` as forecast targets; ETCS/CBTC/SCADA; certified RAMS/CENELEC; SID forecast / traction-only PdM / per-cabin PdM without amendment |
| Horizon / readiness | `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`; preferred `"1min"` / fallback `"1s"`; forecast `1h @ 1min`; `MIN_TRAINING_POINTS_PROPHET=10` |
| FE surfaces | `/rail` ops **live** (U4.12); ML panels **U4.13.5 done** (`/rail` + `/ai`) |
| Deps | ML does not replace `SUPPLIES` impact; Rail dependent-only |
| Weather/env | Must not mutate Rail rule health |
| OI | **U4.13.4–U4.14 done** — `rail_xgboost_maintenance_risk` (source=`maintenance`); FE Train + MODEL vs RULE; ML closure + corridor smoke — **Rail U4 closed** |

---

## Review summary (U4.13.0)

| Topic | Lock |
|---|---|
| Zones / assets | A–D × 3 types = **12** (`SIG` / `TRAC` / `SID`) — **live** |
| Metrics | **7** floats only; per-type subsets; discrete `*_ok` / `substation_online` as 0–1; **no** `throughput_cars_per_h` |
| Health | Rules-only; discrete &lt; 0.5 dominates; weather/env never write condition |
| Weather | Real Open-Meteo context; sim modulation OK; OI copy extend; provider-down → scenario-only |
| Deps | `SUPPLIES` only; Power → Rail (A+C · DEP-POC-015…018 FDR→TRAC+SIG); dependent-only; illustrative — **U4.10 done** |
| FE | `/rail` + MC merge live (**U4.12 done**); mock theater non-authoritative; `LIVE_UTILITY_KINDS` length **9** |
| ML | Tier **A** frozen; Prophet `traction_load_pct` on TRAC; shared XGBoost on SIG; sequence 13.1–13.6; **no runtime in 13.0** |
| Techs / WOs | `TEC-RL-01…04`; human-initiated WOs only |
| OOS | ETCS/CBTC/timetable/CIS; certified RAMS/CENELEC; Port; Airport reopen; SID forecast / traction-only PdM / per-cabin PdM without amendment |

### U4.13.0 checklist (acceptance)

- [x] Ops U4.1–U4.12 acknowledged done; FE live kinds = **9** including `rail`
- [x] §12 retitled **U4.13.0 amendment** — paths / readiness / sequence re-affirmed
- [x] Locked table unchanged: tier A · Prophet TRAC · shared SIG PdM · OI code · package path
- [x] Readiness peers: `MIN_SPAN_FOR_POC_READY=2h`, `MIN_RESAMPLED_POINTS_FOR_POC=10`, prefer `1min` / fallback `1s`, horizon `1h @ 1min`, `MIN_TRAINING_POINTS_PROPHET=10`
- [x] Explicit sequence lock: **13.0 Doc done** → 13.1 dataset → 13.2 Prophet → 13.3 XGBoost → 13.4 OI → 13.5 FE → 13.6 closure
- [x] Do not reopen tier A; no SID forecast / traction-only PdM / per-cabin artifacts without later amendment
- [x] Honesty: GET never trains; unavailable → empty; Persistence fallback; rules ≠ ML; weather ≠ health; no auto-WO; ML does not invent deps
- [x] **No** `app/ml/rail/` files, routers, FE Train UI, or `.pkl` writes in U4.13.0

---

*U4.14 — Rail corridor closed. `tests/test_rail_closure_smoke_u414.py` (peer Airport U3.14): after `seed_all()` — utilities=9 · `util-rail-01` · 12 assets · 36 sensors/tick · dashboard/GIS/techs · WO-SEED-012/013 open unassigned · DEP-POC-015…018 FDR→TRAC/SIG (SUPPLIES; impact does not mutate health) · resilience rail slice (avail+unavail=9) · Twin `signal_ok=0` / `substation_online=0` projected unavailable without live mutation · alert stress `signal_offline` without auto-WO · ML cold GET-never-trains (Prophet|Persistence; shared SIG PdM; non-TRAC/non-SIG rejected) · OI telemetry vs `rail_xgboost_maintenance_risk` gating · health.py AST no weather/env · optional Prophet train leg. **Rail U4 closed.** Do not reopen Airport or Port. Next (post-Rail roadmap): checkup → weather↔ops → GIS polish → Reports → Settings → Compliance → Chatbot.*

*U4.13.6 — Rail ML tier A closed. `tests/test_rail_ml_closure_u136.py` (peer Airport U3.13.6): synthetic readiness/frames (no wall-clock 2h waits); real Prophet train-when-ready → GET uses artifact without retrain; cold Persistence + `train_required`; TRAC-only forecast (SIG/SID rejected); shared SIG XGBoost train → available; non-SIG PdM rejected; GET predict never trains; OI `rail_xgboost_maintenance_risk` / source `maintenance` honesty; no auto-WO; rule-health invariant; frozen `prophet_rail_traction_load_{asset_id}.pkl` + `xgboost_rail_signalling_pdm.pkl`. Rules health unchanged. Closed under U4.14 corridor smoke.*

*U4.13.5 — FE Rail ML panels (Train + MODEL vs RULE). `RailTractionLoadForecastPanel` (TRAC-* only · Prophet or Persistence via `fallback_used` · per-asset Train Prophet · insufficient-history / not-trained → empty, no fake curves) and `RailSignallingPredictiveMaintenancePanel` (SIG-* · one shared artifact · corridor Train · `model_not_trained` → empty, no synthetic scores) mounted on `/rail` + `/ai`; `railApi.ts` + `use-rail-live.ts` ML fetchers/hooks (Train mutations invalidate queries; GET never trains); `rail-intelligence.ts` `isRailMlRecommendation` (`rail_xgboost_*` → MODEL-BASED · XGBoost; other `rail_*` → RULE-BASED · condition), chart/PdM helpers, `RAIL_ML_MODEL_DISCLAIMER`; honesty: POC, not certified RUL/RAMS/CENELEC, model ≠ live health, weather ≠ health, Create WO human-initiated. No backend equation changes. Closed under U4.13.6.*

*U4.13.4 — OI model-backed `rail_xgboost_maintenance_risk`. `OperationalIntelligenceService.rail_maintenance_prediction_rules` turns SIG-* XGBoost predictions into RecommendationDrafts (source=`maintenance` via `rail_xgboost_*`); risk gate `< 0.40` skipped; priority from `risk_level`; honesty: `assessment_kind`, `model_certainty` = distance from 0.5 (not accuracy), not certified RUL/RAMS/CENELEC, human-initiated WOs only, model ≠ live health; distinct from telemetry `rail_*`. `RecommendationService` wires `RailPredictiveMaintenanceService.predict_all` after Airport (ValidationAppError → []; never trains). Next: U4.13.5 FE Train + MODEL vs RULE panels.*

*U4.13.3 — Rail signalling XGBoost PdM + APIs. One shared corridor artifact `xgboost_rail_signalling_pdm.pkl` for `signalling_cabin` / `SIG-*` only (no per-cabin files; TRAC/SID rejected); raw `power_draw_kw` / `signal_ok` / `interlocking_ok` + engineered rolling/slope/power-deviation features (no zone/scenario/condition/health/AQI inputs); POC labels `rail_signalling_operational_risk_v1` from live `rail_health` bands (`DISCRETE_OFFLINE`, `POWER_REL_*`; score ≥ 5) — not certified RUL/RAMS/CENELEC; `/predictions/rail/maintenance/{train,status,,{asset_id}}`; GET never trains (missing artifact → clear "not trained"); no Rail health/alert mutation; no auto-WO. OI wired in U4.13.4; no FE.*

*U4.13.2 — Rail Prophet traction forecast + APIs. Per-`TRAC-*` Prophet (`prophet_rail_traction_load_{asset_id}.pkl`, seasonality off) with Persistence fallback; `/predictions/rail/forecast/{status,{id}/status,{id}/readiness,{id}/train,{id}`; GET never trains; no Rail health/alert mutation; POC — not CENELEC / railway forecast-accuracy.*
