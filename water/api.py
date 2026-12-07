"""One local server: REST API plus built React dashboard."""
from functools import lru_cache
import io
import json
import math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from water.pipeline import ROOT, FEATURES

app = FastAPI(title='Water Leak Research Prototype', version='1.0.0')

@lru_cache
def bundle():
    path=ROOT/'outputs/models/xgboost.joblib'
    if not path.exists(): raise HTTPException(503,'Run python -m water.pipeline before starting the server')
    return joblib.load(path)

@lru_cache
def records():
    path=ROOT/'outputs/predictions.csv'
    if not path.exists(): raise HTTPException(503,'Prediction data unavailable; run pipeline')
    return pd.read_csv(path)

class SensorReading(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    Pressure_PSI: float = Field(ge=0, le=10000)
    Flow_Rate_Lmin: float = Field(ge=0, le=100000)
    Temperature_C: float = Field(ge=0, le=1000)
    Vibration_mms: float = Field(ge=0, le=1000)
    RPM: float = Field(ge=0, le=1000000)
    Operational_Hours_h: float = Field(ge=0, le=10000000)

@app.get('/api/health')
def health(): return {'status':'ok','model_ready':(ROOT/'outputs/models/xgboost.joblib').exists()}

@app.get('/api/summary')
def summary():
    try:
        return {'audit':json.loads((ROOT/'outputs/audit.json').read_text()),'metrics':json.loads((ROOT/'outputs/metrics.json').read_text()),'zones':sorted(records().Zone.unique()),'zone_results':json.loads((ROOT/'outputs/zone_results.json').read_text())}
    except FileNotFoundError: raise HTTPException(503,'Run pipeline first')

def filtered(zone, split, status, threshold):
    df=records().copy()
    df['predicted_leak']=(df.leak_probability>=threshold).astype(int)
    if zone!='all': df=df[df.Zone==zone]
    if split!='all': df=df[df.split==split]
    if status=='alert': df=df[df.predicted_leak==1]
    elif status=='normal': df=df[df.predicted_leak==0]
    return df

@app.get('/api/records')
def get_records(zone:str='all',split:str=Query('test',pattern='^(all|train|validation|test)$'),status:str=Query('all',pattern='^(all|alert|normal)$'),threshold:float=Query(.5,ge=0,le=1),page:int=Query(1,ge=1),page_size:int=Query(50,ge=1,le=500)):
    df=filtered(zone,split,status,threshold)
    start=(page-1)*page_size
    return {'total':len(df),'alerts':int(df.predicted_leak.sum()),'mean_flow':float(df.Flow_Rate_Lmin.mean()) if len(df) else None,
            'records':df.iloc[start:start+page_size].to_dict(orient='records'),
            'scatter':df[['row_id','Pressure_PSI','Flow_Rate_Lmin','leak_probability','predicted_leak','Latitude','Longitude']].to_dict(orient='records')}

@app.get('/api/export')
def export(zone:str='all',split:str=Query('test',pattern='^(all|train|validation|test)$'),status:str=Query('all',pattern='^(all|alert|normal)$'),threshold:float=Query(.5,ge=0,le=1)):
    return Response(filtered(zone,split,status,threshold).to_csv(index=False),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=water_predictions.csv'})

@app.post('/api/predict')
def predict(reading:SensorReading):
    b=bundle(); values=reading.model_dump(); frame=pd.DataFrame([values],columns=FEATURES)
    probability=float(b['model'].predict_proba(frame)[0,1])
    warnings=[f'{f} is outside the training range {lo:.2f} to {hi:.2f}' for f,(lo,hi) in b['ranges'].items() if not lo<=values[f]<=hi]
    return {'leak_probability':probability,'predicted_leak':int(probability>=b['threshold']),'threshold':b['threshold'],
            'warnings':warnings,'interpretation':'Synthetic-data model score, not a calibrated real-world leak probability. Investigate before action.'}

dist=ROOT/'dashboard/dist'
if dist.exists(): app.mount('/',StaticFiles(directory=dist,html=True),name='dashboard')
