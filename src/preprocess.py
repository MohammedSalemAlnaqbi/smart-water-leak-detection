"""Validate raw telemetry and prepare reproducible location-separated partitions."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src.config import ROOT, FEATURES, TARGET, CSV, SEED

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def prepare(raw):
    """Validate source schema; drop exact duplicates only; retain plausible rare signals."""
    missing = set(FEATURES + [TARGET, 'Location_Code', 'Zone', 'Latitude', 'Longitude']) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    df = raw.copy()
    issues = []
    for col in FEATURES + ['Latitude', 'Longitude', TARGET]:
        parsed = pd.to_numeric(df[col], errors='coerce')
        invalid = int((df[col].notna() & parsed.isna()).sum())
        if invalid:
            raise ValueError(f'{col}: {invalid} invalid numeric values; review source')
        df[col] = parsed
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError('Leakage_Flag must contain non-missing 0/1 labels')
    if df['Location_Code'].isna().any() or df['Zone'].isna().any():
        raise ValueError('Location fields cannot be missing for grouped evaluation')
    numeric = df[FEATURES + ['Latitude', 'Longitude']]
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError('Infinite numeric readings require source review')
    for col in FEATURES:
        if (df[col].dropna() < 0).any():
            raise ValueError(f'Negative {col} needs source review')
    if not df.Latitude.between(-90, 90).all() or not df.Longitude.between(-180, 180).all():
        raise ValueError('Invalid coordinates')
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    issues.append({'check': 'Exact duplicate rows', 'affected': duplicates, 'decision': 'Remove exact duplicate rows only' if duplicates else 'No removal required'})
    for col in FEATURES:
        n = int(df[col].isna().sum())
        issues.append({'check': f'Missing {col}', 'affected': n, 'decision': 'Median imputation fitted on training data only' if n else 'No imputation needed in source'})
    for col in FEATURES:
        q1, q3 = df[col].quantile([.25, .75]); iqr = q3-q1
        n = int(((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum())
        issues.append({'check': f'IQR outliers {col}', 'affected': n, 'decision': 'Retain: extremes may represent leak signals; not established errors'})
    issues.append({'check': 'Timestamps and chronology', 'affected': None, 'decision': 'No date column supplied; no seven-month claim or temporal features'})
    return df, issues

def split_groups(df):
    """Hold out complete simulated location codes, because rows have no time order."""
    first = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    development, test = next(first.split(df, groups=df.Location_Code))
    second = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED+1)
    train_local, valid_local = next(second.split(df.iloc[development], groups=df.iloc[development].Location_Code))
    splits = {'train': development[train_local], 'validation': development[valid_local], 'test': test}
    for name, ids in splits.items():
        if df.iloc[ids][TARGET].nunique() != 2:
            raise ValueError(f'{name} split lacks both classes')
    return splits

def prepare_dataset(root=ROOT):
    root=Path(root)
    out=root/'results'
    (out/'figures').mkdir(parents=True,exist_ok=True)
    (root/'data/processed').mkdir(parents=True,exist_ok=True)
    source = root/'data/raw'/CSV.name
    raw = pd.read_csv(source)
    df, log = prepare(raw)
    splits = split_groups(df)
    df['split'] = ''
    for name, ids in splits.items(): df.loc[ids, 'split'] = name
    df.to_csv(root/'data/processed/prepared.csv', index=False)
    pd.DataFrame(log).to_csv(out/'cleaning_log.csv', index=False)
    profile = []
    for col in raw.columns:
        s = raw[col]
        profile.append({'column': col, 'type': str(s.dtype), 'missing': int(s.isna().sum()), 'unique': int(s.nunique()),
                        'min': float(s.min()) if pd.api.types.is_numeric_dtype(s) else None,
                        'max': float(s.max()) if pd.api.types.is_numeric_dtype(s) else None})
    audit = {'source': 'https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset',
             'licence': 'MIT (Kaggle metadata)', 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
             'raw_rows': len(raw), 'raw_columns': len(raw.columns), 'prepared_rows': len(df),
             'raw_predictor_columns': len(raw.columns)-1, 'model_feature_count': len(FEATURES), 'features': FEATURES,
             'target': TARGET, 'positive_labels': int(df[TARGET].sum()), 'negative_labels': int((df[TARGET]==0).sum()),
             'missing_cells': int(raw.isna().sum().sum()), 'exact_duplicates': int(raw.duplicated().sum()),
             'time_coverage': 'Not available: no timestamp column', 'synthetic': True,
             'label_provenance': 'Publisher states rule-based threshold labels; generator and exact rules not supplied',
             'scope': 'Synthetic pipeline sensor classification; not observed DEWA building consumption or future leak forecasting',
             'profile': profile, 'cleaning_log': log,
             'split': {name: {'rows': len(ids), 'positive': int(df.loc[ids,TARGET].sum()), 'locations': int(df.loc[ids,'Location_Code'].nunique())} for name,ids in splits.items()}}
    write_json(out/'audit.json', audit)
    return audit, df, splits

if __name__ == '__main__':
    audit, _, _ = prepare_dataset()
    print(json.dumps({k:audit[k] for k in ['raw_rows','raw_columns','missing_cells','exact_duplicates','model_feature_count']},indent=2))
