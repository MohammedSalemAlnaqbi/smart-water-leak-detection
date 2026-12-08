# Client handover

Start with `README.md`. The transfer archive includes source, original and prepared data, trained model, prediction exports, built React assets, report, presentation and notebooks. It excludes local dependency folders and temporary previews.

## Deliverables

1. Python implementation: `src/`; API and compatibility entry point: `water/`; Streamlit dashboard: `app.py`.
2. Interactive React dashboard: `dashboard/`, including the production `dist` folder in the handover archive.
3. Self-contained Colab notebook: `colab/Smart_Water_Leak_Detection.ipynb`.
4. Executed notebook with outputs: `colab/Smart_Water_Leak_Detection.executed.ipynb`.
5. Original data, prepared data, source provenance and feature dictionary: `data/`, `docs/DATA_AND_CLEANING.md`.
6. Cleaning log, actual test metrics, feature importance, prediction CSVs, figures and figures: `results/`; all three trained models: `models/`.
7. Editable approximately 6,000-word report and inspected PDF: `report/Final_Project_Report.docx`, `report/Final_Project_Report.pdf`.
8. Presentation and speaker notes: `report/Presentation.pptx`; portable viewing copy: `report/Presentation.pdf`.
9. Demonstration instructions, model card, test record and client messages: `docs/`.
10. Server deployment configuration: `Dockerfile`, with a successful local Linux image build and container HTTP test. Private repository: https://github.com/MohammedSalemAlnaqbi/smart-water-leak-detection. Public dashboard hosting is not deployed.

## Before academic submission

Check the student name and ID against the client, reconcile the pipeline-sensor scope with the approved building-meter proposal, incorporate faculty feedback, review the report's interpretations and complete any required cover/declaration/AI disclosure. The supplied final-report brief restricts AI to research and validation; the student should handle submission in accordance with that requirement. The supplied PDFs conflict between 19 and 20 December for the report deadline; confirm in the LMS. Lecture slides identify 17 December for the presentation.

The report's approximately 6,000-word main prose excludes the executive summary, references, appendices and tables. The software-generated figures and source citations support review; the files are not evidence of a completed field pilot. The Word copy's pagination needs checking in native Word because the local renderer was unavailable. The provided PDF is the visually checked reference.

## Demonstration sequence

Run `python -m streamlit run app.py` and open http://localhost:8501 after following the README. Select XGBoost in the sidebar. The optional React dashboard uses http://127.0.0.1:8000. Explain synthetic provenance first. Show the fixed test scores and why the majority accuracy is misleading. Select Zone_1 to show 226 test records, then Possible leak to show 14. Return to all zones. Export the filtered CSV. Enter pressure 40 PSI, flow 115 L/min, temperature 100 C, vibration 3 mm/s, RPM 2,000 and operating hours 3,000 to demonstrate a possible-leak score. Return pressure 60 and flow 80 for a normal example. Explain that these are demonstrations, not actual incidents. Compare the simple tree to XGBoost.

Open the executed notebook to explain the actual pipeline. In Colab, upload the clean notebook and choose Run all. Kaggle must be reachable or the original CSVs must be uploaded to the documented raw-data folder. No GPU or GitHub account is required.

## Instructor questions

Why no seven-month plot? The selected CSV has no timestamp. Equipment hours do not establish chronology.

Was the file cleaned? It was audited and validated; zero missing cells and exact duplicates meant no fill/drop was required. The log records this honestly.

How many features? Thirteen raw columns, one target, twelve remaining columns, six selected sensor features. Six geographic/identifier fields are excluded from prediction.

Why this split? Complete simulated locations are held out to reduce location reuse. A time split requires actual time records.

Why XGBoost? It was the selected tabular candidate and fits nonlinear sensor relationships. The shallow tree performed slightly better and should remain in pilot evaluation.

Is 98.53% real operational accuracy? No. That is precision/recall/F1 agreement with the synthetic test labels. Field effectiveness remains unknown.

What is the next improvement? Obtain real chronological sensor and maintenance data, compare existing rules and both models, measure event detection and cost before claiming savings.

## Deployment

Keep the local single-server setup for presentation. If deployment is later requested, build and validate the Docker image on the target host, run a smoke test, and review access control before introducing any real sensor or customer data. React and FastAPI use one origin. This avoids a separate public frontend/API configuration.

The image was successfully built and tested locally. To reproduce: `docker build -t smart-water-project:local .`, then `docker run --rm -p 127.0.0.1:8000:8000 smart-water-project:local`. Open http://127.0.0.1:8000. The temporary verification container has already been stopped. To recover the supplied Git history, run `git clone repository.bundle smart-water-repo` beside the extracted bundle. The full handover folder separately includes the trained model and production frontend, which are also reproducible from the pipeline. Trained models are tracked in Git; built React assets are included in the transfer archive.

## Streamlit Cloud

Connect the private repository using your GitHub account, select branch `main`, entry point `app.py` and Python 3.12. Dependencies are in `requirements.txt`. Training is offline: the app loads saved models. The private Colab link may require GitHub authorization; downloading and uploading the notebook to Colab works without a token. Never paste a GitHub credential into the notebook.
