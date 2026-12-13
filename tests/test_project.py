import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from water.pipeline import ROOT, CSV, FEATURES, TARGET, prepare, split_groups, evaluate
from water.api import app

@pytest.fixture
def raw(): return pd.read_csv(CSV)

def test_source_and_feature_contract(raw):
    assert raw.shape==(5000,13)
    assert TARGET not in FEATURES
    assert len(FEATURES)==6
    assert not any('Location' in f or f in ['Latitude','Longitude'] for f in FEATURES)

def test_cleaning_is_idempotent_and_duplicate_safe(raw):
    dirty=pd.concat([raw,raw.iloc[:1]],ignore_index=True)
    clean,log=prepare(dirty)
    assert len(clean)==5000
    assert log[0]['affected']==1
    again,_=prepare(clean)
    pd.testing.assert_frame_equal(clean,again)

def test_invalid_target_and_infinity_fail(raw):
    raw.loc[0,TARGET]=2
    with pytest.raises(ValueError): prepare(raw)
    raw.loc[0,TARGET]=0; raw.loc[0,FEATURES[0]]=np.inf
    with pytest.raises(ValueError): prepare(raw)

def test_split_no_group_or_row_overlap(raw):
    clean,_=prepare(raw); splits=split_groups(clean)
    assert sum(map(len,splits.values()))==len(clean)
    names=list(splits)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            assert not set(splits[a])&set(splits[b])
            assert not set(clean.iloc[splits[a]].Location_Code)&set(clean.iloc[splits[b]].Location_Code)

def test_metric_meanings():
    result=evaluate([0,0,1,1],[.1,.9,.2,.8])
    assert result['confusion_matrix']==[[1,1],[1,1]]
    assert result['precision']==result['recall']==result['false_positive_rate']==.5
    assert result['mae']==.5

def test_mae_uses_thresholded_labels():
    y=[0,1,0,1]
    probabilities=[.1,.9,.2,.8]
    assert evaluate(y,probabilities)['mae']==0
    assert evaluate(y,probabilities,threshold=.95)['mae']==.5

def test_exported_mae_matches_error_counts():
    metrics=json.loads((ROOT/'results/metrics.json').read_text())
    for split in ['validation','test']:
        for result in metrics[split].values():
            cm=result['confusion_matrix']
            assert result['mae']==pytest.approx((cm[0][1]+cm[1][0])/result['rows'])
            assert result['mae']==pytest.approx(1-result['accuracy'])

def test_saved_predictions_reproduce_model(raw):
    import joblib
    bundle=joblib.load(ROOT/'models/xgboost.joblib')
    saved=pd.read_csv(ROOT/'results/predictions.csv')
    np.testing.assert_allclose(bundle['model'].predict_proba(saved[FEATURES])[:,1],saved.leak_probability,rtol=1e-6)

def test_api_predict_filter_export_and_validation(raw):
    c=TestClient(app)
    assert c.get('/api/health').json()['model_ready']
    assert c.get('/api/summary').json()['audit']['raw_rows']==5000
    assert c.get('/api/summary').json()['metrics']['test']['xgboost']['mae']==pytest.approx(2/989)
    r=c.get('/api/records',params={'zone':'Zone_1','split':'test','status':'alert','threshold':.5}).json()
    assert all(x['Zone']=='Zone_1' and x['split']=='test' and x['predicted_leak']==1 for x in r['records'])
    assert c.get('/api/records?threshold=2').status_code==422
    assert c.get('/api/records?page=0').status_code==422
    assert c.get('/api/records?zone=absent').json()['total']==0
    assert 'Leakage_Flag' in c.get('/api/export?zone=Zone_1').text
    reading=raw.iloc[0][FEATURES].to_dict()
    response=c.post('/api/predict',json=reading)
    assert response.status_code==200
    assert 0<=response.json()['leak_probability']<=1
    reading['Pressure_PSI']=-1
    assert c.post('/api/predict',json=reading).status_code==422
    reading['Pressure_PSI']=9999
    assert c.post('/api/predict',json=reading).json()['warnings']
    reading['unexpected']=1
    assert c.post('/api/predict',json=reading).status_code==422
