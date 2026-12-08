# Smart water leak detection

Minimal Python ML pipeline, self-contained Google Colab notebook, and React dashboard served by FastAPI. All research results use synthetic pipeline telemetry. No utility connection, authentication system, paid service or database is needed.

## Start locally

Requires Python 3.12 and Node.js 20+ with npm. Commands run from this folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts/download_data.py
.\.venv\Scripts\python -m water.pipeline
cd dashboard
npm ci
npm run build
cd ..
.\.venv\Scripts\python -m uvicorn water.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API documentation: http://127.0.0.1:8000/docs. Stop with Ctrl+C. In macOS/Linux replace `.venv\Scripts\python` with `.venv/bin/python`. No retraining or build is needed when running the complete transfer package with matching dependencies: its trained model and React build are included.

For dashboard development, run `npm run dev` in `dashboard` while Python runs on port 8000. Vite proxies `/api` requests to Python.

## Google Colab

Upload `notebooks/Smart_Water_Leak_Detection.ipynb` at https://colab.research.google.com and choose Runtime > Run all. Use the default CPU runtime. The notebook contains the full Python pipeline and public dataset download. No repository URL is needed. Inspect the visible results, then download `water_results.zip`. If Kaggle blocks Colab download, upload the supplied original CSVs to `water_project/data/raw/` in the Colab Files pane and rerun. Local notebook execution was checked separately; see `docs/TEST_RESULTS.md` for exactly what ran.

## What the dataset supports

- Publisher: Talha97s, Kaggle Smart Water Leak Detection Dataset. Source: https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset
- Publisher metadata identifies synthetic sensor values and rule-generated labels. Kaggle lists MIT; original dataset files are supplied unchanged. `data/SOURCE.md` records provenance and licence caveats.
- 5,000 rows, 13 columns, 323 leak labels and 4,677 non-leak labels. No timestamps: seven months cannot be verified. `Operational_Hours_h` is equipment age, not a timestamp.
- The two source CSVs contain the same records with different column headings. Use only the one with units.
- Six inputs: pressure, flow, temperature, vibration, RPM and operating hours. The remaining six predictor columns are identifiers/coordinates, excluded from prediction. `Leakage_Flag` is the target.
- No missing cells or exact duplicates in the downloaded CSV. Cleaning consists of validation and documented decisions, not invented modifications. Unusual readings are retained unless shown to be invalid.
- Complete `Location_Code` groups are separated across approximate 60/20/20 splits. No invented temporal features, seasonality or consumption totals.
- Test results reflect synthetic labels. No real DEWA performance, future lead time, actual litres saved or measured ROI is claimed.

## Project files

`water/pipeline.py`: validation, grouped splitting, baseline/tree/XGBoost, validation threshold selection, test metrics, development-only CV, figures and saved outputs.

`water/api.py`: summary, filtered records, CSV export and single-reading inference. Serves the built dashboard from the same origin.

`dashboard/`: small React/Vite/Recharts interface. Explorer filters are separate from frozen test metrics. Defaults to test data. The slider changes the explorer only; the inference form uses the trained threshold.

`outputs/`: audit, cleaning log, metrics, zone results, prediction CSV, figures and saved model. The model remains fitted on training data to keep reported holdout results reproducible.

`docs/`: report, presentation, data framework, handover, test evidence and client messages.

## Test and regenerate

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python scripts/make_notebook.py
cd dashboard
npm test
npm run build
```

`requirements-lock.txt` records the actual local environment. It contains platform-specific notebook packages; prefer `requirements.txt` for portable installs and the Colab setup cell for Colab.

Regenerate the report with `python scripts/build_report.py` after installing `requirements-dev.txt`. Edit `docs/report_source.md` first. The presentation source in `scripts/slidebuild/build.mjs` uses the Codex bundled Artifact Tool, not a pip package; the editable PPTX and viewing PDF are supplied so a client does not need that authoring runtime.

## Optional server deployment

Build the React app, train the model and run `uvicorn water.api:app --host 0.0.0.0 --port 8000` in a Python host. The included `Dockerfile` passed a local Linux build and HTTP smoke test. To run it: `docker build -t smart-water-project:local .` followed by `docker run --rm -p 127.0.0.1:8000:8000 smart-water-project:local`. No public deployment has been made. This prototype uses public synthetic data and has no authentication or live sensor ingestion. Add access control, HTTPS, request limits, telemetry validation and operational review before connecting actual infrastructure. Do not load untrusted joblib files.
