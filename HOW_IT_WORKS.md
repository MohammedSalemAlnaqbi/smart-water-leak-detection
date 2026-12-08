# How the water project works

The organization follows the supplied AQI reference project. The water analysis uses synthetic pipeline classification, so it has no live forecast or invented time history.

1. `src/fetch_data.py` downloads the original public Kaggle archive only when it is absent. The two CSV versions are the same observations, so the model uses one unit-labelled file.
2. `src/preprocess.py` validates the data, records cleaning decisions and saves a location-separated train/validation/test table. All 5,000 valid observations remain. The six model inputs are declared once in `src/config.py`.
3. `src/train.py` fits a majority baseline, a shallow decision tree and XGBoost. It selects the XGBoost threshold using validation F1, evaluates on the held-out test set, and saves all three models in `models/` and evidence in `results/`.
4. `src/predict.py` validates one six-feature reading and applies a saved model. Its output includes a score, possible-leak flag, threshold and training-range warnings. A score is not a calibrated probability of a real leak.
5. `app.py` is the Streamlit UI. It loads model files with `st.cache_resource`, and caches data/prediction tables. Opening the dashboard never calls training. The model selector changes both displayed test results and demo inference. The explorer threshold changes its own table, not the saved test metrics.
6. `water/api.py` supports the additional React interface in `dashboard/`. It uses the same saved XGBoost model and shared single-reading inference function.
7. `colab/Smart_Water_Leak_Detection.ipynb` contains the Python workflow with explanatory headings. It is self-contained: upload and run it in Colab without cloning a private repository or entering a GitHub token. The source generator assembles the same maintained modules into notebook cells.
8. `report/` contains the editable report, viewing PDF, presentation, speaker notes and report source. `docs/` contains the handover, provenance interpretation, tests and client message. `references/` preserves the original client-supplied assessment documents.

## Run the stages

```bash
python src/fetch_data.py
python src/preprocess.py
python src/train.py
python src/predict.py --model xgboost --values 40 115 100 3 2000 3000
streamlit run app.py
```

The same stages support module execution (`python -m src.train`). `python -m water.pipeline` remains a compatibility command. Training takes place explicitly; the app uses saved models. Restart the app after regenerating models to clear cached resources.

## What the evidence means

XGBoost detects 67 of 68 synthetic test leak labels with one false alert. The shallow tree detects all 68 with one false alert. The tree wins validation, so the project does not claim XGBoost is the best model. No field performance, future lead time, total consumption or water savings is measured. The source contains no timestamps and cannot verify seven months of observations.
