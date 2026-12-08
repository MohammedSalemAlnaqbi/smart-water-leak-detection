from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Pressure_PSI', 'Flow_Rate_Lmin', 'Temperature_C', 'Vibration_mms', 'RPM', 'Operational_Hours_h']
TARGET = 'Leakage_Flag'
CSV = ROOT / 'data/raw/location_aware_gis_leakage_dataset_with_units.csv'
SEED = 42

