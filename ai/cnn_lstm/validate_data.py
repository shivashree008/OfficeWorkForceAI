
import os
import glob
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

files = glob.glob(os.path.join(DATA_DIR, "*.csv"))

if not files:
    print("No CSV files found!")
    raise SystemExit

total_frames = 0

print("\n========== DATASET VALIDATION ==========\n")

for file in files:
    df = pd.read_csv(file)

    label = os.path.basename(file)
    frame_count = len(df)
    column_count = len(df.columns)

    features = df.iloc[:, 1:].to_numpy(dtype=float)

    missing = int(df.isnull().sum().sum())
    invalid = int((~np.isfinite(features)).sum())
    wrong_columns = column_count != 133

    print("File:", label)
    print("Frames:", frame_count)
    print("Columns:", column_count)
    print("Missing values:", missing)
    print("Invalid numeric values:", invalid)
    print("Correct columns:", not wrong_columns)
    print("--------------------------------------")

    total_frames += frame_count

print("\nTotal frames:", total_frames)
print("Files checked:", len(files))
print("\nValidation completed!")
