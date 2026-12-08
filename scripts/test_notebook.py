"""Execute the notebook with the current Python, without installing a user kernel."""
from pathlib import Path
import json
import math
import os
import shutil
import sys
import nbformat
from nbclient import NotebookClient
ROOT = Path(__file__).resolve().parents[1]

def main():
    scratch = ROOT / 'tmp/notebook-run'
    raw = scratch / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / 'data/raw').glob('*.csv'):
        shutil.copy2(source, raw / source.name)
    jupyter_data = ROOT / 'tmp/jupyter-data'
    kernel = jupyter_data / 'kernels/water-project'
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Water project validation', 'language': 'python'
    }), encoding='utf8')
    os.environ['WATER_NOTEBOOK_ROOT'] = str(scratch)
    os.environ['IPYTHONDIR'] = str(ROOT / 'tmp/ipython')
    os.environ['JUPYTER_PATH'] = str(jupyter_data)
    os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / 'tmp/jupyter-runtime')
    Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(exist_ok=True)
    notebook = nbformat.read(ROOT / 'colab/Smart_Water_Leak_Detection.ipynb', as_version=4)
    NotebookClient(notebook, timeout=300, kernel_name='water-project',
                   resources={'metadata': {'path': str(scratch)}}).execute()
    nbformat.write(notebook, ROOT / 'colab/Smart_Water_Leak_Detection.executed.ipynb')
    local = json.loads((ROOT / 'results/metrics.json').read_text())
    executed = json.loads((scratch / 'results/metrics.json').read_text())
    def compare(expected, actual, label='test'):
        if isinstance(expected, dict):
            assert expected.keys() == actual.keys(), label
            for key in expected:
                compare(expected[key], actual[key], label + '.' + key)
        elif isinstance(expected, list):
            assert expected == actual, f'{label}: {expected} != {actual}'
        elif isinstance(expected, float) and not label.endswith('.threshold'):
            assert math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), f'{label}: {expected} != {actual}'
        else:
            assert expected == actual, f'{label}: {expected} != {actual}'
    compare(local['test'], executed['test'])
    print('All notebook cells executed without errors. Notebook metrics match the saved results (floating-point tolerance 1e-12; counts exact).')

if __name__ == '__main__':
    main()
