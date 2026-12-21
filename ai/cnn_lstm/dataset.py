
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import (
    SEQUENCE_LENGTH,
    INPUT_SIZE,
    NUM_LANDMARKS,
    LANDMARK_FEATURES,
    ACTIVITY_CLASSES
)


class PoseSequenceDataset(Dataset):

    def __init__(self, sequences, labels):

        sequences = np.asarray(
            sequences,
            dtype=np.float32
        )

        labels = np.asarray(
            labels,
            dtype=np.int64
        )

        if sequences.ndim != 3:
            raise ValueError(
                "Sequences must have shape (samples, frames, features)"
            )

        if sequences.shape[1] != SEQUENCE_LENGTH:
            raise ValueError("Incorrect sequence length")

        if sequences.shape[2] != INPUT_SIZE:
            raise ValueError("Incorrect number of pose features")

        if len(sequences) != len(labels):
            raise ValueError("Sequences and labels count mismatch")

        if not np.isfinite(sequences).all():
            raise ValueError("Dataset contains invalid numeric values")

        if len(labels) > 0:
            if labels.min() < 0 or labels.max() >= len(ACTIVITY_CLASSES):
                raise ValueError("Invalid activity label")

        self.sequences = torch.tensor(
            sequences,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):

        return (
            self.sequences[index],
            self.labels[index]
        )


def extract_pose_features(landmarks):

    if len(landmarks) != NUM_LANDMARKS:
        raise ValueError("Expected 33 pose landmarks")

    features = []

    for landmark in landmarks:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z,
            landmark.visibility
        ])

    return np.array(
        features,
        dtype=np.float32
    )


def create_sequences(pose_frames, label):

    if label not in ACTIVITY_CLASSES:
        raise ValueError(f"Unknown activity label: {label}")

    pose_frames = np.asarray(
        pose_frames,
        dtype=np.float32
    )

    if pose_frames.ndim != 2 or pose_frames.shape[1] != INPUT_SIZE:
        raise ValueError("Pose frames must have shape (frames, 132)")

    sequences = []
    labels = []

    class_index = ACTIVITY_CLASSES.index(label)

    for i in range(
        len(pose_frames) - SEQUENCE_LENGTH + 1
    ):

        sequence = pose_frames[
            i:i + SEQUENCE_LENGTH
        ]

        sequences.append(sequence)
        labels.append(class_index)

    return sequences, labels
