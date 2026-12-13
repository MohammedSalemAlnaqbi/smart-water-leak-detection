"""Train majority, shallow-tree and XGBoost models, then export evaluation evidence."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, confusion_matrix,
                            roc_auc_score, average_precision_score, accuracy_score, mean_absolute_error)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from src.config import ROOT, FEATURES, TARGET, CSV, SEED
from src.preprocess import prepare, split_groups, write_json, prepare_dataset

def evaluate(y, probabilities, threshold=.5):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'false_positive_rate': float(fp/(fp+tn)) if fp+tn else 0.,
            'accuracy': float(accuracy_score(y, pred)),
            'mae': float(mean_absolute_error(y, pred)),
            'roc_auc': float(roc_auc_score(y, probabilities)),
            'average_precision': float(average_precision_score(y, probabilities)),
            'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'threshold': float(threshold), 'rows': len(y)}

def run(root=ROOT):
    root=Path(root)
    out=root/'results'
    (root/'models').mkdir(parents=True,exist_ok=True)
    audit, df, splits=prepare_dataset(root)
    train, valid, test = [df.iloc[splits[k]] for k in ['train','validation','test']]
    X, y = train[FEATURES], train[TARGET]
    models = {'majority': make_pipeline(SimpleImputer(strategy='median'), DummyClassifier(strategy='most_frequent')),
              'decision_tree': make_pipeline(SimpleImputer(strategy='median'), DecisionTreeClassifier(max_depth=3, random_state=SEED)),
              'xgboost': make_pipeline(SimpleImputer(strategy='median'), XGBClassifier(n_estimators=150, max_depth=3, learning_rate=.08, subsample=.9, colsample_bytree=1., eval_metric='logloss', random_state=SEED, n_jobs=2, tree_method='hist'))}
    validation = {}; thresholds = {}; threshold_search = []
    for name, model in models.items():
        model.fit(X,y)
        prob = model.predict_proba(valid[FEATURES])[:,1]
        choices = [.5] if name != 'xgboost' else [.1,.2,.3,.4,.5,.6,.7,.8,.9]
        scored = [(t,evaluate(valid[TARGET],prob,t)) for t in choices]
        # Optimise validation F1; recall resolves ties, then closeness to 0.5.
        best_t,best = max(scored,key=lambda item:(item[1]['f1'],item[1]['recall'],-abs(item[0]-.5)))
        validation[name] = best; thresholds[name] = best_t
        threshold_search.extend([{'model':name,**metrics} for _,metrics in scored])
    results = {name:evaluate(test[TARGET],model.predict_proba(test[FEATURES])[:,1],thresholds[name]) for name,model in models.items()}
    # Select with validation only. Retain requested XGBoost even if the simple model wins.
    selected = max(validation,key=lambda name:(validation[name]['f1'],validation[name]['recall'], name=='decision_tree'))
    test_prob = models['xgboost'].predict_proba(test[FEATURES])[:,1]
    importance = permutation_importance(models['xgboost'],valid[FEATURES],valid[TARGET],scoring='f1',n_repeats=8,random_state=SEED,n_jobs=1)
    feature_importance = sorted([{'feature':f,'importance':float(v),'std':float(s)} for f,v,s in zip(FEATURES,importance.importances_mean,importance.importances_std)],key=lambda x:x['importance'],reverse=True)
    # Group-level validation stability uses development data only, with the fixed algorithm.
    from sklearn.model_selection import GroupKFold
    development = df[df.split!='test']
    cv = cross_val_score(models['xgboost'], development[FEATURES], development[TARGET], groups=development.Location_Code, cv=GroupKFold(n_splits=3),scoring='f1',n_jobs=1)
    metrics = {'primary_model':'xgboost', 'validation_winner':selected, 'selection':'Algorithm fixed; threshold chosen by validation F1. Test used only for final evaluation.',
               'split_method':'60/20/20 approximate, held out by Location_Code; no chronology available',
               'validation':validation,'test':results,'threshold_search':threshold_search,'feature_importance':feature_importance,
               'development_group_cv_f1':[float(x) for x in cv], 'seed':SEED,
               'versions':{p:importlib.metadata.version(p) for p in ['pandas','numpy','scikit-learn','xgboost']}}
    write_json(out/'metrics.json',metrics)
    for name, model in models.items():
        joblib.dump({'model':model,'threshold':thresholds[name],'features':FEATURES,'ranges':{f:[float(train[f].min()),float(train[f].max())] for f in FEATURES}},root/'models'/f'{name}.joblib')
    records = df.copy()
    records['row_id'] = np.arange(len(df))
    records['leak_probability'] = models['xgboost'].predict_proba(df[FEATURES])[:,1]
    records['predicted_leak'] = (records.leak_probability>=thresholds['xgboost']).astype(int)
    records.to_csv(out/'predictions.csv',index=False)
    # Charts: distributions and relationships, never a fabricated time axis.
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,f in zip(axes.flat,FEATURES):
        for label,color in [(0,'#167b80'),(1,'#c55d36')]: ax.hist(df.loc[df[TARGET]==label,f],bins=28,alpha=.65,color=color,label=['No leak','Leak'][label])
        ax.set_title(f.replace('_',' ')); ax.set_ylabel('Records')
    axes[0,0].legend(); fig.tight_layout(); fig.savefig(out/'figures/distributions.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6)); corr=df[FEATURES+[TARGET]].corr(); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); ax.set_xticks(range(len(corr)),corr.columns,rotation=75,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/'figures/correlation.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); cm=np.array(results['xgboost']['confusion_matrix']); ax.imshow(cm,cmap='Blues');
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center',fontsize=20,color='white' if v>cm.max()/2 else 'black')
    ax.set_xticks([0,1],['No leak','Leak']);ax.set_yticks([0,1],['No leak','Leak']);ax.set_xlabel('Predicted');ax.set_ylabel('Synthetic label');fig.tight_layout();fig.savefig(out/'figures/confusion_matrix.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh([x['feature'] for x in feature_importance][::-1],[x['importance'] for x in feature_importance][::-1],color='#167b80');ax.set_xlabel('Validation F1 decrease when shuffled');fig.tight_layout();fig.savefig(out/'figures/importance.png',dpi=160);plt.close(fig)
    zone_errors=[]
    for zone,part in records[records.split=='test'].groupby('Zone'):
        zone_errors.append({'zone':zone,**evaluate(part[TARGET],part.leak_probability,thresholds['xgboost'])})
    write_json(out/'zone_results.json',zone_errors)
    print(json.dumps({'audit':{k:audit[k] for k in ['raw_rows','raw_columns','model_feature_count','positive_labels','missing_cells','exact_duplicates']},'test':results,'validation_winner':selected},indent=2))
    return audit,metrics

if __name__=='__main__': run()
