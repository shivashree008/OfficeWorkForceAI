# Activity classes
ACTIVITY_CLASSES = [
    "SITTING",
    "STANDING",
    "WALKING"
]

NUM_CLASSES = len(ACTIVITY_CLASSES)

# MediaPipe pose configuration
NUM_LANDMARKS = 33
LANDMARK_FEATURES = 4  # x, y, z, visibility

INPUT_SIZE = NUM_LANDMARKS * LANDMARK_FEATURES

# Temporal sequence configuration
SEQUENCE_LENGTH = 10

# Training configuration
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

# Model configuration
CNN_CHANNELS = 64
LSTM_HIDDEN_SIZE = 128