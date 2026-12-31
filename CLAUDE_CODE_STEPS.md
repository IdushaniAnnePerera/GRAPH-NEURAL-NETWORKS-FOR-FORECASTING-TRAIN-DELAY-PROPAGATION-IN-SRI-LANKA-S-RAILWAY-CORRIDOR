# Building the New System with Claude Code (new repo + old repo as reference)

## Part A: Set up the new repo (your PC)
1. Create an empty repo on GitHub, e.g. **`slr-delay-forecaster`**, and clone it:
   ```bash
   git clone https://github.com/IdushaniAnnePerera/slr-delay-forecaster.git
   cd slr-delay-forecaster
   ```
2. Make the bundle folder and unzip **17_system_bundle.zip** into it (delete the `__pycache__` folder if present):
   ```
   slr-delay-forecaster/bundle/   (config.json, model.pt, live_model.pt, live_predictor.py, ...)
   ```
3. Put the old system inside as a reference (read-only, not committed):
   ```bash
   git clone https://github.com/IdushaniAnnePerera/researchtest.git reference/researchtest
   echo "reference/" >> .gitignore
   ```
4. Copy **CLAUDE.md** into the repo root.
5. First commit:
   ```bash
   git add -A && git commit -m "bundle + CLAUDE.md"
   ```
6. Start Claude Code in this folder: `claude`

Folder layout before you start:
```
slr-delay-forecaster/
├── CLAUDE.md
├── bundle/                    ← Notebook 17 model bundle
└── reference/researchtest/    ← old system (ideas only, git-ignored)
```

## Part B: Prompts (one at a time; test and commit after each)

**Step 1: Understand and plan (no code yet)**
```
Read CLAUDE.md, bundle/delay_predictor.py, bundle/live_predictor.py and the whole reference system in
reference/researchtest (backend and frontend). Explain which reference parts you will reuse (auth, UI,
timetable editing, map, insights, reports) and which you will not (old model code). Then give a
step-by-step build plan for the target structure in CLAUDE.md. Don't write code yet.
```

**Step 2: Backend core**
```
Create backend/forecast.py (adapter around LivePredictor as in CLAUDE.md) and backend/ops.py
(timetable seeded from bundle/timetable.csv with run days from recorded_data.csv; daily S1 and
main-station reports in state/). Write backend/tests/: (1) no main-station report = predict_train,
(2) replaying all test days gives S1-only MAE close to 6.61, (3) a main-station report uses the live
model for later stops. Run the tests.
```

**Step 3: API and authentication**
```
Create backend/main.py with all endpoints in CLAUDE.md, and backend/auth.py with the same behaviour
as the reference (you may copy and clean up reference/researchtest/backend/auth.py). Serve the
frontend from FastAPI. Add endpoint tests and run them.
```

**Step 4: Frontend**
```
Build frontend/ with the same pages and look as the reference (login, request access, Summary,
Trains, Map, Insights, Settings). Reuse its CSS, images, line.json and vendor files (Leaflet, jsPDF).
Use the new API: S1 delay entry, main-station report entry, "Awaiting departure", forecast chart with
uncertainty band, carry-forward line and reported points, stop table with source column, Manual and
Replay pages. Start the server and check every page; fix console errors.
```

**Step 5: Full check**
```
Run all tests. Start the app and walk through: login, enter S1 delays for three trains today, add a
Gampaha report for one, edit a train's stops for today, add a new train, map, insights, CSV and PDF
download, replay a test day, admin approving an access request. Fix anything that fails.
```

**Step 6: README and finish**
```
Write README.md (setup, first admin, .env, bundle files, how forecasts and live updates work, API
table, how to run) and requirements.txt. Make sure reference/ and secrets are not committed.
Summarise what was built.
```

## Tips
- Commit after each working step: `git add -A && git commit -m "step N"`. If something breaks: `git reset --hard`.
- If you get an error, paste it into Claude Code and say "fix this".
- Don't let it edit `bundle/` or `reference/`.
- Take dashboard screenshots for Chapter 5 when you're done.
