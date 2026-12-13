"""Generate a self-contained notebook. The notebook needs no GitHub repository."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
nb=nbf.v4.new_notebook()
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
import re
parts=[]
for source in ['config.py','preprocess.py','train.py']:
    part=(ROOT/'src'/source).read_text(encoding='utf-8')
    part=re.sub(r"^if __name__\s*==.*",'',part,flags=re.M).split('    audit, _, _ = prepare_dataset()')[0] if source=='preprocess.py' else part
    part=re.sub(r"\nif __name__\s*==[^\n]*\n?(?:    [^\n]*\n?)*$",'\n',part)
    part=re.sub(r"import sys\nfrom pathlib import Path\nif __package__ in \(None, ''\):\n    sys.path.insert\(0, str\(Path\(__file__\).resolve\(\).parents\[1\]\)\)\n",'',part)
    part=re.sub(r'^from src\.[^\n]*\n','',part,flags=re.M)
    parts.append(part)
pipeline='\n'.join(parts)
# The same code is visible in the notebook, so local and notebook paths cannot drift.
pipeline=pipeline.replace('ROOT = Path(__file__).resolve().parents[1]', 'ROOT = PROJECT')
pipeline=pipeline.replace("if __name__=='__main__': run()",'')
imports,rest=pipeline.split('def write_json',1)
helpers,runbody=('def write_json'+rest).split('def run(root=ROOT):',1)
nb.cells=[md('''# Smart water leak detection with XGBoost
AIM 8920 research prototype. Run cells from top to bottom in Google Colab (CPU is sufficient).

[Project repository](https://github.com/MohammedSalemAlnaqbi/smart-water-leak-detection). This notebook remains self-contained and requires no GitHub token.

The source has **5,000 synthetic pipeline sensor records, 13 columns and no timestamps**. It does not establish seven months of consumption history or real DEWA performance. Six sensor features predict a rule-generated leakage label. We compare a majority baseline, a shallow tree and XGBoost.

This notebook is self-contained: no GitHub account or uploaded project code is needed. It downloads the public dataset if the selected file is absent. If Kaggle blocks download, manually download the two CSVs and upload them into `water_project/data/raw/` in Colab's Files pane.'''),
md('## 1. Install the small Python environment\nSkip installation if the required libraries are already installed locally.'),
code('''import importlib.util, subprocess, sys
packages = {'pandas':'pandas', 'numpy':'numpy', 'sklearn':'scikit-learn', 'xgboost':'xgboost', 'matplotlib':'matplotlib', 'joblib':'joblib'}
missing = [package for module,package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
print('Python environment ready')'''),
md('## 2. Obtain the dataset\nKeep the original file unchanged. Select the CSV with units in its headings. The two CSVs are versions of the same observations, so do not append them.'),
code('''from pathlib import Path
import os, urllib.request, zipfile
PROJECT = Path(os.environ.get('WATER_NOTEBOOK_ROOT', 'water_project')).resolve()
raw_dir = PROJECT / 'data/raw'
raw_dir.mkdir(parents=True, exist_ok=True)
csv_path = raw_dir / 'location_aware_gis_leakage_dataset_with_units.csv'
if not csv_path.exists():
    archive = raw_dir / 'kaggle.zip'
    urllib.request.urlretrieve('https://www.kaggle.com/api/v1/datasets/download/talha97s/smart-water-leak-detection-dataset', archive)
    with zipfile.ZipFile(archive) as z:
        for name in ['location_aware_gis_leakage_dataset.csv','location_aware_gis_leakage_dataset_with_units.csv']:
            (raw_dir/name).write_bytes(z.read(name))
print(csv_path)'''),
md('## 3. Import tools and define the six input features\nLocation fields support grouping and display. The target and location fields are excluded from model input.'),code(imports),
md('## 4. Reusable checks and evaluation functions\nThese helpers validate readings, record cleaning decisions, split by location and calculate metrics. A location cannot appear in more than one split.'),code(helpers),
md('## 5. Inspect and clean the data\nCheck missing values and exact duplicates first. The supplied version needs no missing-value filling or duplicate removal. Retain unusual but valid sensor readings because they may contain leak signals.'),
code('''raw = pd.read_csv(csv_path)
clean, cleaning_log = prepare(raw)
print('Rows:', len(raw), 'Columns:', len(raw.columns), 'Model inputs:', len(FEATURES))
print('Missing cells:', raw.isna().sum().sum(), 'Exact duplicates:', raw.duplicated().sum())
display(raw.head())
display(pd.DataFrame(cleaning_log))
display(raw[TARGET].value_counts().rename(index={0:'No leak',1:'Leak'}))'''),
md('## 6. Prepare, train and test the models\nUse approximately 60% training, 20% validation and 20% test, separated by complete location code. Fit imputation only on training data. Compare a majority baseline, a depth-three decision tree and XGBoost. Choose the XGBoost threshold using validation F1, then evaluate once on the test set. No time split is possible because the source has no dates.'),
code('def run(root=ROOT):'+runbody+'\naudit, metrics = run(PROJECT)'),
md('## 7. Read the results\nMAE compares predicted 0/1 labels against known labels. It equals the fraction of incorrect predictions; lower is better. It is calculated on final labels, not probability scores. Precision measures how many alerts match leak labels. Recall measures how many leak labels are detected. Report the simple model even when it beats XGBoost. High scores on rule-generated labels do not prove field accuracy.'),
code('''display(pd.DataFrame(metrics['test']).T[['mae','precision','recall','f1','false_positive_rate','accuracy','rows']])
display(pd.DataFrame(metrics['feature_importance']))
print('Validation winner:', metrics['validation_winner'])
from IPython.display import Image, display
for name in ['distributions','correlation','confusion_matrix','importance']:
    display(Image(filename=str(PROJECT/'results/figures'/f'{name}.png')))'''),
md('## 8. Try a reading\nA model score is not a calibrated probability of an actual pipeline leak. The trained threshold gives a research classification.'),
code('''saved = joblib.load(PROJECT/'models/xgboost.joblib')
reading = pd.DataFrame([[60,80,100,3,2000,3000]], columns=FEATURES)
score = float(saved['model'].predict_proba(reading)[0,1])
print({'model_score':score, 'possible_leak':score >= saved['threshold'], 'threshold':saved['threshold']})'''),
md('## 9. Download the results\nDownload the archive using the Colab link. It contains prepared data, model, predictions, figures and the cleaning log. The optional React dashboard is in the `dashboard/` directory.'),
code('''import shutil
archive = shutil.make_archive(str(PROJECT.parent/'water_results'), 'zip', PROJECT)
try:
    from google.colab import files
except ImportError:
    print('Results archive:', archive)
else:
    files.download(archive)'''),
md('## Limitations and next step\nThis demonstrates classification of synthetic telemetry, not future leak prediction or measured water savings. Actual building-meter history, verified leak events and maintenance outcomes are needed to validate the original DEWA application. The location split tests generalisation between simulated location codes only. A field pilot should compare the shallow tree and XGBoost, measure false alerts per inspection workload and validate whether earlier repairs save water.')]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'},'colab':{'name':'Smart_Water_Leak_Detection.ipynb'}}
(ROOT/'colab').mkdir(exist_ok=True)
nbf.write(nb,ROOT/'colab/Smart_Water_Leak_Detection.ipynb')
print('Notebook generated')
