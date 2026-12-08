# Smart water leak detection

An AIM 8920 research prototype using Python, XGBoost, an explanatory Colab notebook and two interactive dashboards: Streamlit for simple demonstration and React/FastAPI as a supplementary interface.

[Repository](https://github.com/MohammedSalemAlnaqbi/smart-water-leak-detection) · [Code walkthrough](HOW_IT_WORKS.md) · [Verification](docs/TEST_RESULTS.md)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MohammedSalemAlnaqbi/smart-water-leak-detection/blob/main/colab/Smart_Water_Leak_Detection.ipynb)

This repository is private. If Colab cannot open the GitHub link with your account, download the notebook and upload it at https://colab.research.google.com. It contains the full pipeline and needs no GitHub token.

## Quick start

Requires Python 3.12. Run from the project root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

On macOS/Linux use `.venv/bin/python`. Open http://localhost:8501. All three saved models, results and original data are bundled, so opening the app needs no training or external data request. Restart Streamlit after retraining to clear its caches.

## Structure

```text
app.py                    Streamlit dashboard
src/
  config.py               Feature definitions and paths
  fetch_data.py           Public source download
  preprocess.py           Validation, cleaning log and grouped split
  train.py                Model fitting, evaluation and figures
  predict.py              Shared inference and CLI
colab/                    Clean and executed notebooks
data/raw/                 Original source CSVs
data/processed/           Prepared modelling table
models/                   Majority, decision-tree and XGBoost pipelines
results/                  Metrics, predictions, charts, audit and cleaning log
report/                   Editable report, PDF, slides and authored source
docs/                     Handover, tests, model card and client message
references/               Original supplied requirements and proposal
tests/                    ML, API and Streamlit checks
dashboard/                Supplementary React app
water/                    React API and compatibility entry point
HOW_IT_WORKS.md           Explanation of each stage
requirements.txt          Pinned application dependencies
```

## Reproduce the analysis

With the environment activated:

```bash
python src/fetch_data.py
python src/preprocess.py
python src/train.py
python src/predict.py --model xgboost --values 40 115 100 3 2000 3000
```

Training runs explicitly on CPU. Opening either dashboard only loads saved models. Source checksum, feature order, split membership, seed and model versions are documented. The two source CSVs are versions of the same observations; use the unit-labelled file only.

## Streamlit dashboard

`streamlit run app.py` provides four tabs:

- **Leak detection:** selected-model test metrics and a six-sensor prediction form.
- **Model comparison:** majority/tree/XGBoost metrics, confusion matrix and XGBoost validation feature importance.
- **Data explorer:** zone, split and prediction filters, threshold exploration, pressure/flow plot and CSV download.
- **Methodology & documents:** data profile, cleaning log, research limits, report and notebook downloads.

The explorer threshold never rewrites fixed test metrics. The app neither retrains nor fetches a live sensor feed. Scores require human interpretation.

## Google Colab

Upload `colab/Smart_Water_Leak_Detection.ipynb` and choose Runtime > Run all. CPU is sufficient. It downloads the public source if absent. If Kaggle blocks access, upload the supplied original CSVs to `water_project/data/raw/` in Colab's Files pane. The executed notebook provides the locally verified output. Hosted Colab execution still needs a check in the client's account.

## Dataset and results

Source: [Talha97s, Kaggle Smart Water Leak Detection Dataset](https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset). The publisher states synthetic generation and rule-based labels; API metadata lists MIT. See [provenance](data/SOURCE.md).

5,000 rows / 13 source columns / 6 model inputs. There are 323 leak labels and 4,677 normal labels, zero missing cells and zero exact duplicates. Validation was performed; no fill/drop was necessary. No timestamps are supplied, so seven months of consumption history cannot be verified. Equipment hours are not dates. Instantaneous L/min readings cannot establish a total volume without sampling intervals.

Inputs are pressure, flow, temperature, vibration, RPM and operating hours. Location identifiers/coordinates and the target are excluded. Complete simulated location codes stay separate across 3,011 training, 1,000 validation and 989 test records.

| Model | Precision | Recall | F1 | False alerts | Missed leak labels |
|---|---:|---:|---:|---:|---:|
| Majority | 0% | 0% | 0 | 0 | 68 |
| Decision tree | 98.55% | 100% | 0.9927 | 1 | 0 |
| XGBoost | 98.53% | 98.53% | 0.9853 | 1 | 1 |

The tree wins validation and performs slightly better on test. These results measure synthetic-label agreement, not field accuracy, future lead time, DEWA performance or measured ROI.

## Supplementary React dashboard

Requires Node.js 20+:

```bash
cd dashboard
npm ci
npm run build
cd ..
python -m uvicorn water.api:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000; API documentation is at `/docs`. For frontend development run `npm run dev` in `dashboard`; Vite proxies `/api` to port 8000. The API uses the same saved XGBoost model and shared inference function as Streamlit.

## Tests and documents

```bash
pip install -r requirements-dev.txt
python -m pytest -q
cd dashboard
npm test
npm run build
```

See the [test record](docs/TEST_RESULTS.md) and [handover](docs/HANDOVER.md). Generate the notebook with `python scripts/make_notebook.py`. `scripts/test_notebook.py` is a local helper requiring the `water-project` Jupyter kernel. Generate the report with `python scripts/build_report.py` after editing `report/report_source.md`. Slide authoring uses Codex's bundled Artifact Tool; the editable PPTX is supplied. `python -m water.pipeline` remains a compatibility training command.

## Deployment

For Streamlit Community Cloud, connect an authorized GitHub account, select this repository, branch `main`, entry point `app.py` and Python 3.12. Dependencies, original data, saved models and results are included. No application API keys are required. Keep GitHub publishing credentials out of source, URLs, notebook cells and Streamlit secrets.

The Dockerfile supplies the optional React/API deployment. Run `docker build -t smart-water-project:local .` then `docker run --rm -p 127.0.0.1:8000:8000 smart-water-project:local`. No public hosting is claimed until deployment is verified. Actual infrastructure integration needs appropriate access control, HTTPS, input monitoring and operational review. Only load trusted model files.
