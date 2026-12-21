
import os
import torch
import numpy as np

from .model import CNNLSTM
from .config import (
    ACTIVITY_CLASSES,
    SEQUENCE_LENGTH,
    INPUT_SIZE
)


class ActivityPredictor:

    def __init__(self, model_path=None, confidence_threshold=0.60):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(
                base_dir,
                "cnn_lstm_model.pth"
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        self.confidence_threshold = confidence_threshold

        self.model = CNNLSTM().to(self.device)

        state_dict = torch.load(
            model_path,
            map_location=self.device
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        print("CNN-LSTM model loaded successfully!")
        print("Device:", self.device)

    def predict(self, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        if sequence.shape != (SEQUENCE_LENGTH, INPUT_SIZE):
            raise ValueError(
                f"Expected shape ({SEQUENCE_LENGTH}, {INPUT_SIZE}), "
                f"received {sequence.shape}"
            )

        if not np.isfinite(sequence).all():
            raise ValueError("Sequence contains invalid numeric values")

        inputs = torch.from_numpy(
            sequence
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():

            outputs = self.model(inputs)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            predicted_index = torch.argmax(
                probabilities
            ).item()

            confidence = probabilities[predicted_index].item()

        if confidence < self.confidence_threshold:
            activity = "UNCERTAIN"
        else:
            activity = ACTIVITY_CLASSES[predicted_index]

        return {
            "activity": activity,
            "confidence": round(confidence, 4),
            "probabilities": {
                name: round(probabilities[i].item(), 4)
                for i, name in enumerate(ACTIVITY_CLASSES)
            }
        }


if __name__ == "__main__":

    predictor = ActivityPredictor()

    # Temporary test using random input.
    # This checks whether prediction runs, not whether
    # the activity classification is accurate.

    dummy_sequence = np.random.rand(
        SEQUENCE_LENGTH,
        INPUT_SIZE
    ).astype(np.float32)

    result = predictor.predict(dummy_sequence)

    print("\nPrediction test:")
    print(result)
