"""Exercise the app with Streamlit's official test harness."""
from pathlib import Path
import json
import pytest
from streamlit.testing.v1 import AppTest
from src.config import ROOT, FEATURES
from src.predict import predict_reading, load_model

def test_shared_prediction_contract():
    values=dict(zip(FEATURES,[40,115,100,3,2000,3000]))
    assert predict_reading(values)['predicted_leak']==1
    assert predict_reading(values,'decision_tree')['predicted_leak']==1
    assert predict_reading(values,'majority')['predicted_leak']==0
    with pytest.raises(ValueError):predict_reading({**values,'Pressure_PSI':float('inf')})
    with pytest.raises(ValueError):predict_reading({**values,'extra':1})
    with pytest.raises(ValueError):load_model('invalid')

def test_app_reads_updated_metrics(monkeypatch):
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
    assert at.metric[4].value=='0.00202'
    read_text=Path.read_text
    def updated_metrics(path,*args,**kwargs):
        text=read_text(path,*args,**kwargs)
        if path==ROOT/'results/metrics.json':
            metrics=json.loads(text)
            metrics['test']['xgboost']['mae']=.12345
            return json.dumps(metrics)
        return text
    monkeypatch.setattr(Path,'read_text',updated_metrics)
    at.run()
    assert not at.exception
    assert at.metric[4].value=='0.12345'

def test_app_models_filters_and_form(monkeypatch):
    from sklearn.pipeline import Pipeline
    def no_training(*args,**kwargs):raise AssertionError('Dashboard must not train models')
    monkeypatch.setattr(Pipeline,'fit',no_training)
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs)==4
    assert at.tabs[3].label=='Methodology & notebook'
    assert at.metric[0].value=='98.53%'
    assert at.metric[4].label=='MAE (0/1)'
    assert at.metric[4].value=='0.00202'
    assert 'mae' in at.dataframe[0].value.columns
    at.selectbox(key='model').select('Decision tree').run()
    assert not at.exception
    assert at.metric[1].value=='100.00%'
    assert at.metric[4].value=='0.00101'
    at.selectbox(key='model').select('Majority baseline').run()
    assert at.metric[1].value=='0.00%'
    assert at.metric[4].value=='0.06876'
    at.selectbox(key='model').select('XGBoost').run()
    at.selectbox(key='zone').select('Zone_1').run()
    at.selectbox(key='status').select('Possible leak').run()
    assert any('Matching records: 14 | Possible leaks: 14' in x.value for x in at.markdown)
    assert at.metric[1].value=='98.53%'
    at.number_input(key='Pressure_PSI').set_value(40.)
    at.number_input(key='Flow_Rate_Lmin').set_value(115.)
    at.button[0].click().run()
    assert any('Possible leak' in x.value for x in at.warning)
    at.number_input(key='Pressure_PSI').set_value(60.)
    at.number_input(key='Flow_Rate_Lmin').set_value(80.)
    at.button[0].click().run()
    assert any(x.value=='No leak flagged' for x in at.success)
    at.number_input(key='Pressure_PSI').set_value(9999.)
    at.button[0].click().run()
    assert any('outside the training range' in x.value for x in at.warning)
    assert not at.exception
