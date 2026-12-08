"""Start a temporary local container, exercise HTTP endpoints, then stop it."""
import json,re,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
IMAGE='smart-water-project:streamlit'
cid=None
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:8001'+path,timeout=5) as r:return r.read()
try:
    cid=subprocess.check_output(['docker','run','--rm','-d','--name','smart-water-check-streamlit','-p','127.0.0.1:8001:8000',IMAGE],text=True).strip()
    assert re.fullmatch(r'[a-f0-9]{64}',cid),'Unexpected container ID'
    for attempt in range(30):
        try:
            health=json.loads(get('/api/health'))
            if health['model_ready']:break
        except (OSError,ValueError):time.sleep(1)
    else:raise RuntimeError('Container did not become ready')
    html=get('/').decode();assert 'Waterline' in html
    assets=re.findall(r'(?:src|href)="(/assets/[^\"]+)"',html)
    assert len(assets)>=2
    for asset in assets:assert len(get(asset))>100
    summary=json.loads(get('/api/summary'));assert summary['audit']['raw_rows']==5000
    expected=json.loads((ROOT/'results/metrics.json').read_text())['test']['xgboost']
    actual=summary['metrics']['test']['xgboost']
    assert expected['confusion_matrix']==actual['confusion_matrix']
    assert abs(expected['f1']-actual['f1'])<1e-10
    rows=json.loads(get('/api/records?zone=Zone_1&split=test&status=alert'))
    assert rows['total']==14
    assert 'Leakage_Flag' in get('/api/export?zone=Zone_1').decode()
    reading={'Pressure_PSI':40,'Flow_Rate_Lmin':115,'Temperature_C':100,'Vibration_mms':3,'RPM':2000,'Operational_Hours_h':3000}
    req=urllib.request.Request('http://127.0.0.1:8001/api/predict',data=json.dumps(reading).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as r:pred=json.load(r)
    assert pred['predicted_leak']==1
    record={'image':IMAGE,'result':'passed','checks':['container readiness','built React HTML and assets','summary API','cross-platform test confusion matrix and F1','zone filtering','CSV export','live inference'],'test_rows':actual['rows'],'test_f1':actual['f1'],'public_deployment':False}
    (ROOT/'docs/DOCKER_SMOKE.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))
finally:
    if cid and re.fullmatch(r'[a-f0-9]{64}',cid):subprocess.run(['docker','stop',cid],check=True)
