"""Download the public archive. Existing raw data are never silently replaced."""
from pathlib import Path
import urllib.request
import zipfile
import json
import hashlib

ROOT=Path(__file__).resolve().parents[1]
URL='https://www.kaggle.com/api/v1/datasets/download/talha97s/smart-water-leak-detection-dataset'

def download():
    target=ROOT/'data/raw';target.mkdir(parents=True,exist_ok=True)
    archive=target/'kaggle.zip'
    if not archive.exists(): urllib.request.urlretrieve(URL,archive)
    with zipfile.ZipFile(archive) as z:
        for name in ['location_aware_gis_leakage_dataset.csv','location_aware_gis_leakage_dataset_with_units.csv']:
            dest=target/name
            if not dest.exists(): dest.write_bytes(z.read(name))
    print('Data ready. Check outputs/audit.json after training for the exact input checksum.')

if __name__=='__main__': download()
