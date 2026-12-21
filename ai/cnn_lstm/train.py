
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import CNNLSTM
from .dataset import PoseSequenceDataset
from .config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES,
    ACTIVITY_CLASSES
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "prepared")
MODEL_PATH = os.path.join(BASE_DIR, "cnn_lstm_model.pth")


def train_model(sequences, labels):

    if len(sequences) == 0:
        raise ValueError("No training sequences found!")

    dataset = PoseSequenceDataset(sequences, labels)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nTraining device:", device)
    print("Total training sequences:", len(dataset))

    # Calculate class weights to handle imbalanced data
    label_tensor = torch.as_tensor(labels, dtype=torch.long)

    class_counts = torch.bincount(
        label_tensor,
        minlength=NUM_CLASSES
    )

    class_weights = (
        len(labels) /
        (NUM_CLASSES * class_counts.clamp_min(1).float())
    )

    class_weights = class_weights.to(device)

    print("\nClass distribution:")

    for i, activity in enumerate(ACTIVITY_CLASSES):
        print(
            f"{activity}: {class_counts[i].item()} "
            f"sequences | Weight: {class_weights[i].item():.3f}"
        )

    model = CNNLSTM().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n========== CNN-LSTM TRAINING ==========\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for inputs, targets in loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {avg_loss:.4f}"
        )

    # Save trained model
    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    print("\n========== TRAINING COMPLETE ==========")
    print("Model saved at:", MODEL_PATH)
    print("Note: No validation accuracy calculated yet.")

    return model


if __name__ == "__main__":

    x_path = os.path.join(DATA_DIR, "X.npy")
    y_path = os.path.join(DATA_DIR, "y.npy")

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(
            "Prepared dataset not found. Run prepare_data.py first."
        )

    X = np.load(x_path)
    y = np.load(y_path)

    print("Loaded dataset:", X.shape)
    print("Loaded labels:", y.shape)

    train_model(X, y)
