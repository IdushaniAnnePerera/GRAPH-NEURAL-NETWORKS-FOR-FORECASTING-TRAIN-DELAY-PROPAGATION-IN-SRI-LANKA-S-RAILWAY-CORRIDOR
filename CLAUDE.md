# CLAUDE.md: SLR Delay Forecaster (GATv2–GRU), new build

## Goal
Build a **new, clean** web system in this repository for the research
*Graph Neural Networks for Forecasting Train Delay Propagation in Sri Lanka's Railway Corridor*
(GATv2–GRU model, Colombo Fort (S1) → Rambukkana (S38), up direction, 14:50–20:00). Forecasts are for railway staff.

- `bundle/`: the trained model bundle from Notebook 17 (**the only model source**).
- `reference/researchtest/`: an **older system** built for a different model (event-graph GAT that needed the first
  3 observed delays). **Read-only reference.** Reuse its ideas, layout, styling, frontend assets and well-tested parts
  (login/auth, timetable editing, map, insights, CSV/PDF reports, clock & demo mode), but do **not** copy its model
  code (`engine.py` rollout, `model_def.py`, `_frame`, `_edges`, `panel.parquet`, `edges.parquet`, `band.csv`,
  `measure_added_train.py`). Never modify files under `reference/`.

Target structure:
```
backend/   main.py (FastAPI), forecast.py (adapter around LivePredictor), ops.py (timetable + daily reports),
           auth.py, tests/
frontend/  index.html, login.html, app.js, report.js, data/line.json, img/, vendor/ (Leaflet, jsPDF)
bundle/    Notebook 17 files (unchanged)
state/     timetable.json, days/YYYY-MM-DD.json (git-ignored)
```

## What changes in the operating logic
| | Old system (reference) | New system |
|---|---|---|
| Operator input | first 3 observed delays per train | **S1 (Colombo Fort) departure delay**; optional **actual delay at a main station**: S9 Ragama, S15 Gampaha, S20 Veyangoda, S26 Mirigama, S34 Polgahawela |
| Model | GAT rollout over a day graph with headway edges | **S1-only GATv2–GRU** at departure; **live-update model** after a main-station report |
| When a train has a forecast | after 3 reports | as soon as its S1 delay is entered |
| Interaction between trains | whole day graph (all trains) | **causal**: a train's forecast uses only **earlier** trains of the day (their S1 delays and main-station reports) |
| Uncertainty band | `band.csv` (per rollout step) | `station_mae.csv`: `s1_test_mae` per station; after a report use `live_test_mae` |
| Delay range | 0–180, early = 0 | **−5 to 180** (small early departures are valid) |
| Unscheduled states | "Awaiting delays" | **"Awaiting departure"** (no S1 delay yet) |

## New bundle (`bundle/`): do not edit these files
| File | Purpose |
|---|---|
| `delay_predictor.py` | `DelayPredictor`, `DelayModel`: S1-only model, feature building, scaling |
| `live_predictor.py` | `LivePredictor(DelayPredictor)`: live-update model ("all trains"), S1 fallback |
| `model.pt`, `config.json` | S1-only weights (seed 0), config, scaler, hist fallback, median running times, holidays, test results |
| `live_model.pt`, `live_config.json` | live model weights/config, `main_stops` [9, 15, 20, 26, 34] |
| `timetable.csv` | recorded timetable: `train_no, stop_sequence, station, sched_departure_min, train_type, ...` (minutes) |
| `stations.csv` | 38 stations in order |
| `hist_station_hour.csv`, `hist_station.csv` | historical averages (node feature) |
| `station_mae.csv` | `stop_sequence, s1_test_mae, live_test_mae, s1_n, live_n` |
| `recorded_data.csv` | cleaned records: `journey, record_date, train_id, train_no, is_variant, train_type, stop_sequence, station, sched_departure_min, actual_departure_min, departure_delay, target_delay` (`target_delay` = NaN for hidden bad values) |
| `journeys.csv` | `journey, date, split` (train / val / test) |

### Predictor API (load once at startup, CPU)
```python
import sys; sys.path.insert(0, BUNDLE)
from live_predictor import LivePredictor
P = LivePredictor(BUNDLE)
trains = [   # ONE day, departure order at Colombo Fort, only trains with an S1 delay
  {'train_no': '1162', 's1_delay': 2.0, 's1_actual_min': 892, 'updates': {15: 7.0}},
  {'train_no': '1170', 's1_delay': 5.0, 's1_actual_min': 955},
]
P.predict_train_live(date, trains, i)   # latest main-station report of train i, else S1-only
P.predict_train(date, trains, i)        # S1-only (also used for the carry-forward comparison baseline)
```
Returns a DataFrame: `stop_sequence, station, sched_min, pred_delay, expected_min, source`
(`source` ∈ reported | live model | S1 model | passed). `s1_actual_min` = scheduled S1 departure + S1 delay.

**Timetable edits / added trains:** the predictor reads stops from `P.timetable[train_no]`
(DataFrame with `stop_sequence, station, sched_departure_min, train_type`, sorted). For each planning call,
build these from the day's (possibly edited) stops in `ops.py` and set them on the predictor under a
`threading.Lock`, so edited and new trains are forecast with their real stops. The model uses train **type**,
not number, so new trains work if they are UP services on the 38 stations, depart 14:50–20:05, and have ≥ 4 stops
(keep the existing validation).

## Build plan (new files; use reference/ only for ideas and reusable UI/auth code)
- `backend/forecast.py`: adapter around `LivePredictor` with methods: `dates, services, forecast, replay, day, route, history, info, plan,
  base_timetable, running_ratio`. Data for recorded days comes from `recorded_data.csv`.
  - `plan(date, trains, reports)`: trains in departure order, reports = `{tid: {'s1': v, 'updates': {stop: v}}}`;
    returns per stop `(forecast, band, source)`; stop 1 and reported stops show the reported value.
  - `replay(train_id, date)`: real S1 delays of that day's trains (and optionally the real delay at one chosen
    main station) → forecast vs `target_delay`; MAE, carry-forward MAE (S1 delay at every stop) and skill.
  - `history()`: per-run outcomes, delay hotspots and error band (like the reference), computed from `recorded_data.csv`; band from `station_mae.csv`.
  - `info()`: GATv2 + GRU, 2 GATv2 layers, 2 heads, hidden 64, seed, val MAE 4.652, test MAE 6.61
    (from `config.json`), live model (seed 4, val MAE 3.233, test MAE 4.66 after an update) from `live_config.json`; parameter counts.
  - Startup check: refuse to start if bundle files are missing and say which (as before).
- `backend/auth.py`: same behaviour as the reference (PBKDF2-SHA256 users.json, HMAC HttpOnly cookie 8 h / 30 days,
  5-attempt lockout, request access, admin approval, operator/admin roles, 403 for `/api/admin/`). It can be copied
  from the reference and cleaned up.
- `backend/ops.py`: timetable (seeded from `bundle/timetable.csv` + run days from `recorded_data.csv`), day JSON
  `reports: {tid: {"s1": v, "updates": {"15": v}}}`; `set_s1(tid, date, value)` and `set_update(tid, date, stop, value)` (main stations
  only, after S1 exists, stop must be in the train's stops); `live()` returns `has_forecast` when S1 exists,
  `reported`, `last_reported(_at)`, per-stop `reported/forecast/band/source`; keep caching by a hash of inputs.
- `backend/main.py`: auth + admin routes; `GET /api/info`, `/api/dates`, `/api/services`, `/api/route`, `/api/history`;
  `POST /api/forecast` (Manual) `{train_id, date, s1_delay, update?}`; `POST /api/replay`; `GET /api/live`;
  `POST /api/live/s1` `{date, train_id, s1_delay}`; `POST /api/live/update` `{date, train_id, stop, delay}`;
  `POST /api/live/run`, `/api/live/clear`; timetable routes (list, draft, add, edit day/permanent, reset, reset-all, delete).
- `frontend/`: same pages and look as the reference (Summary, Trains, Map, Insights, Settings, login, request access),
  with an **S1 delay** field and a **main-station report** (select station + delay); show source per stop; chart = forecast + band +
  carry-forward line + reported points; "Awaiting departure"; update Manual/Replay pages and Settings → Model.
- `README.md`: setup, first admin, bundle files, how forecasts and live updates work, API table, running.
- `requirements.txt`: torch, torch_geometric, numpy, pandas, fastapi, uvicorn, pydantic (pyarrow only if still needed).

## Rules
- Do not edit files in `bundle/`. Wrap the predictor; never re-implement features or scaling.
- Write clean, simple code; reuse the reference's UI components, styles and assets where they fit.
- Keep secrets out of git (`.secret`, `users.json`, `state/`, `.env`); `reference/` is git-ignored.
- Run the app and tests after each step.
- **Acceptance test:** replaying the 15 test days (17–31 July 2026, `journeys.csv` split = test) with real S1
  delays must give S1-only MAE ≈ 6.61 min over valid stops (`target_delay` not NaN, stop > 1).
