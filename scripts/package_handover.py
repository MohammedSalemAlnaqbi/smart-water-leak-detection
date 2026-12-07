"""Create a portable archive without environments, caches, Git internals or scratch files."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'Smart_Water_Project_Handover.zip'
SKIP={'.git','.venv','node_modules','__pycache__','.pytest_cache','.ipynb_checkpoints','tmp'}
included=[]
for f in ROOT.rglob('*'):
    if not f.is_file(): continue
    rel=f.relative_to(ROOT)
    if any(part in SKIP for part in rel.parts):continue
    if f.suffix in {'.pyc','.zip'}:continue
    if f.name.startswith('.Presentation.'):continue
    included.append((f,rel))
manifest={str(rel).replace('\\','/'):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f,rel in included}
required=['README.md','data/raw/location_aware_gis_leakage_dataset_with_units.csv','outputs/models/xgboost.joblib','dashboard/dist/index.html','docs/Final_Project_Report.docx','docs/Final_Project_Report.pdf','docs/Presentation.pptx','docs/Presentation.pdf','notebooks/Smart_Water_Leak_Detection.ipynb','notebooks/Smart_Water_Leak_Detection.executed.ipynb','docs/CLIENT_MESSAGE.txt']
assert all(x in manifest for x in required),'Missing a required deliverable'
with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f,rel in included:z.write(f,'smart-water-project/'+rel.as_posix())
    z.writestr('smart-water-project/TRANSFER_MANIFEST.json',json.dumps(manifest,indent=2))
    bundle=ROOT.parent/'Smart_Water_Project.git.bundle'
    if bundle.exists():z.write(bundle,'repository.bundle')
with zipfile.ZipFile(DEST) as z:
    assert z.testzip() is None
    for rel,info in manifest.items():assert hashlib.sha256(z.read('smart-water-project/'+rel)).hexdigest()==info['sha256']
print(json.dumps({'archive':str(DEST),'bytes':DEST.stat().st_size,'project_files':len(included),'crc_and_sha256':'passed'},indent=2))
