
import torch
import torch.nn as nn

from .config import (
    NUM_LANDMARKS,
    LANDMARK_FEATURES,
    NUM_CLASSES,
    CNN_CHANNELS,
    LSTM_HIDDEN_SIZE
)


class CNNLSTM(nn.Module):

    def __init__(self):
        super(CNNLSTM, self).__init__()

        # CNN processes 33 landmarks with 4 features each
        self.cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=LANDMARK_FEATURES,
                out_channels=CNN_CHANNELS,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=CNN_CHANNELS,
                out_channels=CNN_CHANNELS,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),

            nn.Flatten()
        )

        # LSTM learns movement across consecutive frames
        self.lstm = nn.LSTM(
            input_size=CNN_CHANNELS,
            hidden_size=LSTM_HIDDEN_SIZE,
            batch_first=True
        )

        # Final activity classification
        self.fc = nn.Linear(
            LSTM_HIDDEN_SIZE,
            NUM_CLASSES
        )

    def forward(self, x):

        # Input: (batch, frames, 132 features)

        batch_size, seq_length, features = x.shape

        expected_features = NUM_LANDMARKS * LANDMARK_FEATURES

        if features != expected_features:
            raise ValueError(
                f"Expected {expected_features} features, got {features}"
            )

        # Separate landmarks and their 4 features
        x = x.reshape(
            batch_size * seq_length,
            NUM_LANDMARKS,
            LANDMARK_FEATURES
        )

        # CNN expects (batch, channels, landmarks)
        x = x.permute(0, 2, 1)

        # Extract pose features
        x = self.cnn(x)

        # Restore temporal sequence
        x = x.reshape(
            batch_size,
            seq_length,
            CNN_CHANNELS
        )

        # Learn movement patterns
        x, _ = self.lstm(x)

        # Final time-step output
        x = x[:, -1, :]

        # Activity prediction
        output = self.fc(x)

        return output
