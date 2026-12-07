"""Execute every notebook cell locally using the project's Python kernel."""
from pathlib import Path
import os
import shutil
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
scratch=ROOT/'tmp/notebook-run'
scratch.mkdir(parents=True,exist_ok=True)
raw=scratch/'data/raw';raw.mkdir(parents=True,exist_ok=True)
for f in (ROOT/'data/raw').glob('*.csv'): shutil.copy2(f,raw/f.name)
os.environ['WATER_NOTEBOOK_ROOT']=str(scratch)
os.environ['IPYTHONDIR']=str(ROOT/'tmp/ipython')
os.environ['JUPYTER_PATH']=str(ROOT/'.venv/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'tmp/jupyter-runtime')
Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(exist_ok=True)
nb=nbformat.read(ROOT/'notebooks/Smart_Water_Leak_Detection.ipynb',as_version=4)
client=NotebookClient(nb,timeout=300,kernel_name='water-project',resources={'metadata':{'path':str(scratch)}})
client.execute()
nbformat.write(nb,ROOT/'notebooks/Smart_Water_Leak_Detection.executed.ipynb')
import json
local=json.loads((ROOT/'outputs/metrics.json').read_text())
executed=json.loads((scratch/'outputs/metrics.json').read_text())
assert local['test']==executed['test'], 'Notebook and local test metrics differ'
print('All notebook cells executed without errors. Notebook and local metrics match exactly.')
