# SLR Delay Forecaster (GATv2–GRU)

Web system for the research *Graph Neural Networks for Forecasting Train Delay Propagation in Sri Lanka's
Railway Corridor*: Colombo Fort (S1) → Rambukkana (S38), up direction, evening services 14:50–20:00.
Railway staff enter each train's departure delay at Colombo Fort and get a forecast for every later stop;
a reported delay at a main station updates the rest of the journey.

The model is the Notebook 17 bundle in `bundle/` (the only model source; the app wraps it and never
re-implements its features or scaling). The design, auth, timetable editing, map and reports come from the
earlier system [researchtest](https://github.com/IdushaniAnnePerera/researchtest).

## Setup

Python 3.11, CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env ; then edit it
cd backend
python -m uvicorn main:app --port 8000
```

Open http://127.0.0.1:8000 and sign in.

### First administrator

On first start, if `state/users.json` does not exist, one administrator is created from
`SLRDF_ADMIN_EMAIL` / `SLRDF_ADMIN_PASSWORD` (default `admin@slr.lk` / `railway123`; set your own in `.env`
or change it in Settings). Other people use **Request access** on the sign-in page; an administrator approves
them in **Settings → Accounts** as operator or administrator. Command line (from `backend/`):
`python auth.py add <email> [admin]`, `passwd <email>`, `remove <email>`, `list`.

### `.env`

| Variable | Meaning |
|---|---|
| `SLRDF_ADMIN_EMAIL`, `SLRDF_ADMIN_PASSWORD` | first administrator (only when no accounts exist) |
| `SLRDF_SECRET` | cookie signing key; generated into `state/.secret` when empty |
| `SLRDF_BUNDLE`, `SLRDF_STATE` | other locations for `bundle/` and `state/` |

Everything the app writes lives in `state/` (git-ignored): `users.json`, `requests.json`, `revoked.json`,
`.secret`, `timetable.json`, `days/YYYY-MM-DD.json`. Delete `state/` to start fresh.

## Bundle files (`bundle/`, do not edit)

| File | Purpose |
|---|---|
| `delay_predictor.py` | `DelayPredictor`: S1-only GATv2–GRU, feature building, scaling |
| `live_predictor.py` | `LivePredictor`: live-update model after a main-station report, S1 fallback |
| `model.pt`, `config.json` | S1-only weights (seed 0), scaler, holidays, median running times, test results |
| `live_model.pt`, `live_config.json` | live-update weights (seed 4), main stations 9, 15, 20, 26, 34 |
| `timetable.csv`, `stations.csv` | recorded timetable (minutes) and the 38 stations |
| `hist_station_hour.csv`, `hist_station.csv` | historical average delays (node feature) |
| `station_mae.csv` | measured test error per station: `s1_test_mae`, `live_test_mae` |
| `recorded_data.csv`, `journeys.csv` | recorded journeys 1 May–31 Jul 2026 and their train/val/test split |

The server refuses to start if any of these is missing and names the missing files.

## How forecasts work

* **Awaiting departure**: a train without a Colombo Fort delay has no forecast.
* **S1-only model**: as soon as the departure delay at Colombo Fort is entered (−5 to 180 min; small early
  departures are valid), the GATv2–GRU forecasts the departure delay at every later stop.
* **Live update**: when the train's actual delay is reported at a main station (S9 Ragama, S15 Gampaha,
  S20 Veyangoda, S26 Mirigama, S34 Polgahawela), the live-update model re-forecasts the stops after it. The
  latest report is used; stops already passed keep the S1 forecast (source `passed`).
* **Causal**: a train's forecast uses only trains that left Colombo Fort **before** it (their S1 delays, and
  their main-station reports made before that time). Entering a later train never changes an earlier one.
* **Band**: ± the measured test MAE at that station (`station_mae.csv`), `live_test_mae` after a report.
* **Source per stop** (shown in plain words): *Reported*, *From Colombo Fort* (S1-only model), *Updated at station*
  (live-update model) or *Already passed*.
* **Expected arrival** = scheduled arrival + predicted departure delay; expected departure likewise.
* **Timetable edits and added trains** are forecast with their real stops: for each planning call the day's
  stops are given to the predictor (under a lock). The model uses the train type, not the number, so a new
  train works if it is an up service starting at Colombo Fort between 14:50 and 20:05 with at least 4 stops.
* Forecasts are cached by a hash of the day's timetable and reports.

### Accuracy (checked by the tests)

Replaying the 15 test days (17–31 July 2026) with every train's real Colombo Fort delay gives an S1-only
MAE of **6.61 min** over 1,940 valid stops (carry-forward 8.66), the thesis figure. The live-update model's
test MAE after a report is 4.66 min (`live_config.json`).

## Pages

* **Summary**: status counts, predicted delay at each train's final stop with its band.
* **Login**: a different train photo (with its credit) on each visit.
* **Trains**: search, train cards (photos shuffled on every load), Colombo Fort delay entry, then
  *+ Add delay at another main station* for a main-station report, forecast chart (forecast,
  band, carry-forward line, reported points), stop table with source, timetable and run days, stop editor
  (today only or permanent), add a train.
* **Map**: trains on the real track (OpenStreetMap) by timetable plus forecast delay.
* **Insights**: everything is for the viewing day: punctuality, final-stop delay train by train, delay hotspots,
  delay by service type, average delay along the line and service reliability. The CSV and PDF reports cover the
  viewing day only (summary, trains, and in the CSV every stop's forecast, delay by type and today's hotspots).
* **Settings**: clock and demo mode (every new sign-in starts a fresh demo at its start time and clears that day's
  reports), thresholds, password, accounts (administrators), prediction history,
  model card, photo credits.
* **Prediction history** (from Settings): **Replay** a recorded day with real delays, optionally with every
  train's real delay at one main station, scored against the recorded delay (MAE, carry-forward MAE, skill);
  **Manual**: enter a Colombo Fort delay and an optional main-station report for a recorded train.

## API

All `/api` routes except sign-in and access requests need a session cookie; `/api/admin/` needs an
administrator (403 otherwise).

| Method | Path | Body / query | Returns |
|---|---|---|---|
| POST | `/api/auth/login` | `{email, password, remember}` | sets the HttpOnly cookie (8 h, or 30 days) |
| POST | `/api/auth/request` | `{name, email, password}` | queues an access request |
| POST | `/api/auth/logout` | | revokes the session |
| GET | `/api/auth/me` | | `{user, name, role}` |
| POST | `/api/auth/password` | `{current, new}` | |
| GET | `/api/admin/accounts` | | users and pending requests |
| POST | `/api/admin/requests/{email}` | `{approve, role}` | |
| POST | `/api/admin/users/{email}/password` | `{new}` | |
| DELETE | `/api/admin/users/{email}` | | |
| GET | `/api/info` | | model card |
| GET | `/api/dates` | | recorded dates |
| GET | `/api/history/days` | | recorded dates with train count and split |
| GET | `/api/services` | `?date=` | recorded journeys that day |
| GET | `/api/route` | | 38 stations with typical minutes from Colombo Fort |
| GET | `/api/history` | | recorded outcomes, hotspots, error per station |
| GET | `/api/history/operated` | `?until=` | forecasts of days run on the dashboard |
| POST | `/api/forecast` | `{train_id, date, s1_delay, update?: {stop, delay}}` | Manual forecast on a recorded day |
| POST | `/api/replay` | `{train_id, date, stop?}` | forecast vs. recorded, MAE, carry-forward MAE, skill |
| GET | `/api/live` | `?date=` | the day's trains, reports and forecasts |
| POST | `/api/live/s1` | `{date, train_id, s1_delay}` (`null` clears) | live day |
| POST | `/api/live/update` | `{date, train_id, stop, delay}` (`null` removes) | live day |
| POST | `/api/live/run` | `{date, train_id, run}` | live day |
| POST | `/api/live/clear` | `{date}` | live day |
| GET | `/api/timetable` | | all services |
| POST | `/api/timetable/draft` | `{type, dep, seqs}` | suggested times |
| POST | `/api/timetable` | `{date, train_no, type, days, today_only, stops}` | adds a train |
| PUT | `/api/timetable/{id}` | `{date, scope: day\|permanent, stops?, days?, type?}` | |
| POST | `/api/timetable/{id}/reset` | `{date}` | back to the recorded timetable |
| POST | `/api/timetable/reset-all` | `{date}` | |
| DELETE | `/api/timetable/{id}` | `?date=` | removes an added train |

## Tests

```bash
cd backend
python -m pytest -q tests
```

`test_forecast.py` (adapter = bundle, 6.61 acceptance replay, live model after a report, causality),
`test_ops.py` (reports, validation, edits, added trains), `test_api.py` (auth, lockout, access requests,
admin-only routes, every endpoint). Tests use a temporary state folder.

## Layout

```
backend/   main.py (FastAPI), forecast.py (adapter around LivePredictor), ops.py (timetable + daily reports),
           auth.py, tests/
frontend/  index.html, login.html, app.js, report.js, data/line.json, img/, vendor/ (Leaflet, jsPDF)
bundle/    Notebook 17 files (unchanged)
state/     created at run time (git-ignored)
```

Photos: Wikimedia Commons, credited in Settings (login photo: Hafiz Issadeen, CC BY 2.0).
Map tiles and line geometry: © OpenStreetMap contributors.
