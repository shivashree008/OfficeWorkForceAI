
import os
import glob
import numpy as np
import pandas as pd

from .config import (
    SEQUENCE_LENGTH,
    INPUT_SIZE,
    ACTIVITY_CLASSES
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "prepared")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def prepare_data():

    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found!")

    all_sequences = []
    all_labels = []

    print("\n========== DATA PREPARATION ==========\n")

    for file in files:

        filename = os.path.basename(file)

        label = filename.split("_")[0].upper()

        if label not in ACTIVITY_CLASSES:
            print("Skipping unknown file:", filename)
            continue

        df = pd.read_csv(file)

        if len(df.columns) != INPUT_SIZE + 1:
            print("Skipping incorrect file:", filename)
            continue

        if df.empty:
            print("Skipping empty file:", filename)
            continue

        # Read pose features
        features = df.iloc[:, 1:].to_numpy(dtype=np.float32)

        if not np.isfinite(features).all():
            print("Skipping invalid file:", filename)
            continue

        # Create sequences within this recording only
        sequences = []
        labels = []

        class_index = ACTIVITY_CLASSES.index(label)

        for i in range(len(features) - SEQUENCE_LENGTH + 1):

            sequence = features[
                i:i + SEQUENCE_LENGTH
            ]

            sequences.append(sequence)
            labels.append(class_index)

        if not sequences:
            print("Not enough frames:", filename)
            continue

        all_sequences.extend(sequences)
        all_labels.extend(labels)

        print("File:", filename)
        print("Activity:", label)
        print("Frames:", len(features))
        print("Sequences:", len(sequences))
        print("-----------------------------------")

    if not all_sequences:
        raise ValueError("No valid sequences created!")

    X = np.asarray(all_sequences, dtype=np.float32)
    y = np.asarray(all_labels, dtype=np.int64)

    np.save(
        os.path.join(OUTPUT_DIR, "X.npy"),
        X
    )

    np.save(
        os.path.join(OUTPUT_DIR, "y.npy"),
        y
    )

    print("\n========== PREPARATION COMPLETE ==========")

    print("Total sequences:", len(X))
    print("Input shape:", X.shape)
    print("Label shape:", y.shape)

    for index, activity in enumerate(ACTIVITY_CLASSES):
        count = int(np.sum(y == index))
        print(activity, ":", count, "sequences")

    print("\nSaved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_data()
