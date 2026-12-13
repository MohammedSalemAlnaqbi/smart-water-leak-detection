# Verification record

Python dependencies are recorded in `requirements-lock.txt`; core model versions are also in `results/metrics.json`. Frontend dependencies are locked in `dashboard/package-lock.json`.

| Check | Result |
|---|---|
| Python suite | 12 tests cover preparation, grouped splits, saved models, API requests and the Streamlit interface |
| Streamlit | Model switching, filters, normal and possible-leak predictions, and training-range warnings tested; opening the app must not train models |
| React | Unit test and production build verified |
| Notebook | Executes data preparation, training, evaluation, charts and results export |
| Reproducibility | Confusion matrices, row counts and thresholds checked exactly; floating-point metrics compared within 1e-12 |
| Hosted Colab | All nine code cells executed successfully in a CPU runtime |
| Linux container | Dashboard, API, CSV export and inference passed HTTP smoke checks; see `DOCKER_SMOKE.json` |
| Streamlit hosting | https://smart-water-leak-detection-uae.streamlit.app/ |

The methodology tab provides the data profile, cleaning log and notebook download. Test metrics use 989 held-out records and remain fixed when explorer filters change.

Run `python -m pytest -q` and `python scripts/test_notebook.py` for Python verification. Run `npm test` and `npm run build` in `dashboard/` for the optional React interface. GitHub Actions runs these checks on pushes and pull requests.

Model results measure agreement with synthetic labels. They do not establish field accuracy, prediction lead time, actual water savings or return on investment. A field pilot is required for operational claims.

MAE verification checks hard-label errors rather than probability differences, validates all three models against confusion-matrix error counts, checks the API export and confirms the displayed MAE changes with the selected dashboard model.

The dashboard reads current evidence files on reruns, so a hot deployment cannot retain a stale metric dictionary missing newly added fields. A regression test changes the loaded metric between reruns and checks that the displayed value updates.
