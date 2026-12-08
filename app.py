"""Run: streamlit run app.py. Opening the app only loads saved models."""
import json
import altair as alt
import pandas as pd
import streamlit as st
from src.config import ROOT, FEATURES
from src.predict import MODEL_LABELS, FEATURE_LIMITS, load_model, predict_reading

st.set_page_config(page_title='Waterline | Smart water leak detection',layout='wide')

@st.cache_data
def load_evidence():
    return (json.loads((ROOT/'results/audit.json').read_text()),
            json.loads((ROOT/'results/metrics.json').read_text()),
            pd.read_csv(ROOT/'results/predictions.csv'))

@st.cache_resource
def saved_model(name):
    return load_model(name)

@st.cache_data
def score_records(name):
    _,_,records=load_evidence()
    records['leak_probability']=saved_model(name)['model'].predict_proba(records[FEATURES])[:,1]
    return records

st.title('Waterline — Smart water leak detection')
st.caption('AIM 8920 Applied Project · Synthetic-data research prototype')
try:
    audit,metrics,source=load_evidence()
except FileNotFoundError:
    st.error('Results are missing. Run python -m src.train before starting the dashboard.')
    st.stop()
model_label=st.sidebar.selectbox('Model',list(MODEL_LABELS),key='model')
model_name=MODEL_LABELS[model_label]
try:
    saved=saved_model(model_name)
    data=score_records(model_name)
except (FileNotFoundError,ValueError) as error:
    st.error(str(error));st.stop()
st.sidebar.markdown('**Data:** 5,000 rows / 13 source columns / 6 model inputs')
st.sidebar.caption('Synthetic pipeline sensors. No timestamps, live feed or seven-month history.')
st.sidebar.markdown('[Dataset source](https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset)')
detection,comparison,explorer,method=st.tabs(['Leak detection','Model comparison','Data explorer','Methodology & documents'])
with detection:
    st.subheader(f'{model_label}: held-out test performance')
    score=metrics['test'][model_name]
    for column,(label,value) in zip(st.columns(4),[
        ('Precision',f"{score['precision']:.2%}"),('Recall',f"{score['recall']:.2%}"),
        ('F1',f"{score['f1']:.4f}"),('False-positive rate',f"{score['false_positive_rate']:.3%}")]):
        column.metric(label,value)
    st.caption('989 held-out records. Test metrics remain fixed when explorer filters change.')
    st.info('A model alert suggests investigation. Synthetic-label agreement does not prove a physical leak or real DEWA performance.')
    st.subheader('Try one sensor reading')
    labels=['Pressure (PSI)','Flow rate (L/min)','Temperature (C)','Vibration (mm/s)','Pump speed (RPM)','Operating hours']
    with st.form('reading'):
        readings={}
        columns=st.columns(3)
        for i,(feature,label,default) in enumerate(zip(FEATURES,labels,[60.,80.,100.,3.,2000.,3000.])):
            readings[feature]=columns[i%3].number_input(label,min_value=0.,max_value=float(FEATURE_LIMITS[feature]),value=default,key=feature)
        submitted=st.form_submit_button('Check reading')
    if submitted:
        result=predict_reading(readings,model_name,saved)
        if result['predicted_leak']:st.warning('Possible leak — investigate')
        else:st.success('No leak flagged')
        st.write(f"Model score: {result['leak_probability']:.2%}. Trained threshold: {result['threshold']:.2f}.")
        for warning in result['warnings']:st.warning(warning)
        st.caption(result['interpretation'])

with comparison:
    st.subheader('Models evaluated on the same held-out records')
    table=pd.DataFrame(metrics['test']).T[['precision','recall','f1','false_positive_rate','accuracy','rows']]
    st.dataframe(table.round(4),width='stretch')
    st.caption('Precision, recall, false-positive rate and accuracy are fractions in this table.')
    chart=table.reset_index(names='Model').melt(id_vars='Model',value_vars=['precision','recall','f1'],var_name='Metric',value_name='Score')
    st.altair_chart(alt.Chart(chart).mark_bar().encode(x=alt.X('Model:N',axis=alt.Axis(labelAngle=0)),y=alt.Y('Score:Q',scale=alt.Scale(domain=[0,1])),color='Metric:N',xOffset='Metric:N',tooltip=['Model','Metric','Score']).properties(height=300),width='stretch')
    st.write('Validation winner: **decision tree**. The simpler tree also performs slightly better on this test set; XGBoost remains the requested main candidate.')
    st.subheader(f'{model_label} confusion matrix')
    st.dataframe(pd.DataFrame(score['confusion_matrix'],index=['Actual normal','Actual leak'],columns=['Predicted normal','Predicted leak']),width='stretch')
    st.subheader('XGBoost feature importance')
    importance=pd.DataFrame(metrics['feature_importance'])
    st.altair_chart(alt.Chart(importance).mark_bar(color='#147b80').encode(x=alt.X('importance:Q',title='Validation F1 decrease when shuffled'),y=alt.Y('feature:N',sort='-x'),tooltip=['feature','importance','std']).properties(height=260),width='stretch')
    st.caption('Permutation importance uses XGBoost validation data regardless of the selected model. It does not establish causation.')

with explorer:
    st.subheader('Explore the sensor records')
    cols=st.columns(4)
    zone=cols[0].selectbox('Zone',['All',*sorted(source.Zone.unique())],key='zone')
    split=cols[1].selectbox('Dataset split',['test','validation','train','all'],key='split')
    status=cols[2].selectbox('Prediction',['All','Possible leak','No leak flagged'],key='status')
    threshold=cols[3].slider('Explorer threshold',.05,.95,float(saved['threshold']),.05,key='threshold')
    records=data.copy()
    records['predicted_leak']=(records.leak_probability>=threshold).astype(int)
    if zone!='All':records=records[records.Zone==zone]
    if split!='all':records=records[records.split==split]
    if status!='All':records=records[records.predicted_leak==int(status=='Possible leak')]
    st.write(f'Matching records: {len(records):,} | Possible leaks: {int(records.predicted_leak.sum()):,}')
    if split!='test':st.caption('This view includes development data. Use the test partition for held-out evaluation.')
    plot=records.assign(Prediction=records.predicted_leak.map({0:'No leak flagged',1:'Possible leak'}))
    st.altair_chart(alt.Chart(plot).mark_circle(size=35,opacity=.65).encode(x=alt.X('Pressure_PSI:Q',title='Pressure (PSI)'),y=alt.Y('Flow_Rate_Lmin:Q',title='Flow rate (L/min)'),color=alt.Color('Prediction:N',scale=alt.Scale(domain=['No leak flagged','Possible leak'],range=['#147b80','#bc5b36'])),tooltip=['row_id','Location_Code','Pressure_PSI','Flow_Rate_Lmin','leak_probability','Leakage_Flag']).properties(height=360),width='stretch')
    st.dataframe(records,width='stretch',hide_index=True)
    st.download_button('Download filtered CSV',records.to_csv(index=False).encode('utf8'),'water_predictions.csv','text/csv')
    st.caption('Flow rate is instantaneous L/min. Without sampling intervals, these readings cannot establish a total water volume.')

with method:
    st.subheader('How the project works')
    st.markdown('''1. **Source:** public synthetic pipeline sensor dataset, 5,000 observations and 13 columns.
2. **Preparation:** validate fields, units, numeric ranges, missingness and duplicates. No missing cells or exact duplicates were found; retain plausible extreme readings.
3. **Inputs:** six sensor features. Exclude location fields and the target from prediction.
4. **Evaluation:** separate location codes across training (3,011 rows), validation (1,000) and test (989). Select the XGBoost threshold using validation F1.
5. **Models:** majority baseline, depth-three decision tree and XGBoost. Train explicitly in Python or Colab. Opening the app only loads saved models.
6. **Limits:** no real DEWA records, timestamp, future lead time, repair evidence or measured ROI. A real-data pilot is required.''')
    st.dataframe(pd.DataFrame(audit['profile']),width='stretch',hide_index=True)
    st.subheader('Cleaning log')
    st.dataframe(pd.DataFrame(audit['cleaning_log']),width='stretch',hide_index=True)
    st.subheader('Project documents')
    for filename,label in [('Final_Project_Report.pdf','Download report PDF'),('Final_Project_Report.docx','Download editable report'),('Presentation.pptx','Download presentation')]:
        path=ROOT/'report'/filename
        if path.exists():st.download_button(label,path.read_bytes(),file_name=filename)
    notebook=ROOT/'colab/Smart_Water_Leak_Detection.ipynb'
    if notebook.exists():st.download_button('Download Colab notebook',notebook.read_bytes(),file_name=notebook.name)
    st.caption('Run the self-contained notebook in Google Colab with a CPU runtime. Review document interpretation and Word pagination before submission.')
