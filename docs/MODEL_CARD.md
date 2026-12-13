# Model card

Purpose: educational demonstration of binary classification of synthetic pipeline telemetry. Intended user: analyst or maintenance supervisor reviewing possible leaks. The original proposal's household-consumption and future early-warning claims are not established by this dataset.

Source: public Kaggle dataset by Talha97s, synthetic inputs with rule-generated labels. Six sensors feed the model; no geographic or identifier feature is used. All 5,000 valid observations retained. Refer to `DATA_AND_CLEANING.md` and `data/SOURCE.md` for provenance and split details.

Model: XGBoost, 150 estimators, depth 3, learning rate 0.08, subsample 0.9, seed 42, histogram trees, two CPU threads. Median imputation belongs to the training pipeline. Threshold 0.5 selected from nine candidate thresholds using validation F1, with recall and closeness to 0.5 as tie-breakers. Exact fitted object: `models/xgboost.joblib`.

| Test metric | XGBoost | Depth-three tree |
|---|---:|---:|
| Precision | 98.5294% | 98.5507% |
| Recall | 98.5294% | 100.0000% |
| F1 | 0.985294 | 0.992701 |
| False-positive rate | 0.1086% | 0.1086% |
| True positives | 67 | 68 |
| False negatives | 1 | 0 |
| False positives | 1 | 1 |
| True negatives | 920 | 920 |

The simple tree wins validation and also performs slightly better on this test. XGBoost remains the requested main demonstration and is not described as universally superior. With only 68 positives, one error changes recall by 1.47 percentage points. There is no external real-data benchmark or statistical superiority claim.

The majority baseline has 93.12% accuracy and zero recall. Flow and pressure dominate the fitted model's validation permutation importance. This is association within the synthetic generator, not evidence of physical causation. A score is not a calibrated real-world leak probability.

Limitations: no timestamp, duration, confirmed event, repair, real DEWA data, building type or actual financial outcome. Location groups are simulated. No stress-test of sensor drift or real unseen leak mechanisms. No actual water volume saved can be calculated from un-timed L/min readings.

Operational use requires authorized representative data, engineering verification of sensors and units, future-period evaluation, event-level ground truth, calibration if probabilities are needed and a staffed investigation process. No automatic valves, customer notifications, live feeds or work orders are implemented.

MAE is evaluated on thresholded 0/1 predictions using the same held-out test records for all models. It equals (false alerts + missed leak labels) / number of records. Lower is better. Test MAE: majority 68/989 = 0.06876; decision tree 1/989 = 0.00101; XGBoost 2/989 = 0.00202. MAE is an evaluation metric; XGBoost still trains with log loss and selects its alert threshold using validation F1.
