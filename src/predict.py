"""Shared inference for Streamlit, the React API and the CLI."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import joblib
import pandas as pd
from src.config import ROOT, FEATURES

MODEL_LABELS = {'XGBoost':'xgboost', 'Decision tree':'decision_tree', 'Majority baseline':'majority'}
FEATURE_LIMITS = dict(zip(FEATURES,[10000,100000,1000,1000,1000000,10000000]))

def load_model(name='xgboost'):
    if name not in MODEL_LABELS.values():
        raise ValueError('Unknown model')
    path=ROOT/'models'/f'{name}.joblib'
    if not path.exists():
        raise FileNotFoundError('Run python -m src.train to generate saved models')
    return joblib.load(path)

def predict_reading(values, name='xgboost', bundle=None):
    if set(values)!=set(FEATURES):
        raise ValueError('Provide exactly the six named sensor features')
    readings={f:float(values[f]) for f in FEATURES}
    if any(not math.isfinite(v) or not 0<=v<=FEATURE_LIMITS[f] for f,v in readings.items()):
        raise ValueError('Sensor values must be finite, nonnegative and within the input limits')
    saved=bundle if bundle is not None else load_model(name)
    score=float(saved['model'].predict_proba(pd.DataFrame([readings],columns=FEATURES))[0,1])
    warnings=[f'{f} is outside the training range {lo:.2f} to {hi:.2f}' for f,(lo,hi) in saved['ranges'].items() if not lo<=readings[f]<=hi]
    return {'leak_probability':score,'predicted_leak':int(score>=saved['threshold']),
            'threshold':saved['threshold'],'warnings':warnings,
            'interpretation':'Synthetic-data model score, not a calibrated real-world leak probability. Investigate before action.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=list(MODEL_LABELS.values()),default='xgboost')
    parser.add_argument('--values',type=float,nargs=6,default=[60,80,100,3,2000,3000],metavar='SENSOR')
    args=parser.parse_args()
    print(json.dumps(predict_reading(dict(zip(FEATURES,args.values)),args.model),indent=2))
