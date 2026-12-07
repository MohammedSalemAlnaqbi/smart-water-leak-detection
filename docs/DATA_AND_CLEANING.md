# Verified data and cleaning update

Source: Talha97s, Smart Water Leak Detection Dataset, Kaggle. Original file: `location_aware_gis_leakage_dataset_with_units.csv`. Downloaded for this project on 8 December 2026. Exact checksum and per-column audit: `outputs/audit.json`.

| Question | Verified answer |
|---|---|
| Rows | 5,000 |
| Raw columns | 13 |
| Raw potential predictors before exclusion | 12 |
| Actual model features | 6 sensor inputs |
| Target | Leakage_Flag, 0 or 1 |
| Leak labels | 323 (6.46%) |
| Normal labels | 4,677 (93.54%) |
| Missing cells | 0 |
| Exact duplicate rows | 0 |
| Rows after preparation | 5,000 |
| Unique location codes | 125 simulated combinations |
| Timestamp / date range | Absent; seven months cannot be verified |
| Origin | Synthetic values; publisher states labels were generated using rules |

## Preparation performed

Validated schema, numeric types, finite values, nonnegative sensors, coordinate bounds and target values. Checked missing values and exact duplicates. Kept unusual but valid sensor values because they may represent leak signals. Recorded IQR counts and decisions in `outputs/cleaning_log.csv`. No filling or removal was needed for the original input. A training-only median imputer is present in the pipeline for reproducibility with future missing readings.

The two CSV files in the source archive are the same observations under different headings. They were not appended or treated as 10,000 independent readings. Coordinates and location identifiers are used for grouping and filtering, not as predictive inputs. No timestamps, consumption history or calendar features were invented.

## Feature dictionary

| Input | Meaning | Unit |
|---|---|---|
| Pressure_PSI | Simulated hydraulic pressure | PSI |
| Flow_Rate_Lmin | Simulated flow rate | litres/minute |
| Temperature_C | Simulated sensor temperature | Celsius |
| Vibration_mms | Simulated vibration velocity | mm/second |
| RPM | Simulated pump speed | revolutions/minute |
| Operational_Hours_h | Simulated accumulated operation | hours |

Excluded from model input: Zone, Block, Pipe, Location_Code, Latitude and Longitude. The target is also excluded. No engineered features were necessary for this deliberately small classifier. This dataset supports pipeline classification; a real historical building-meter study remains a follow-up.

## Evaluation partitions

| Split | Rows | Leak labels | Location codes |
|---|---:|---:|---:|
| Training | 3,011 | 185 | 75 |
| Validation | 1,000 | 70 | 25 |
| Test | 989 | 68 | 25 |

No location code or row index appears in more than one partition. The main model is fixed before test evaluation; threshold selection uses validation F1. Three-fold grouped cross-validation uses development data only.
