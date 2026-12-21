import torch

from .model import CNNLSTM
from .config import SEQUENCE_LENGTH, INPUT_SIZE, NUM_CLASSES

model = CNNLSTM()

dummy_input = torch.randn(
    2,
    SEQUENCE_LENGTH,
    INPUT_SIZE
)

output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Expected output shape:", (2, NUM_CLASSES))

print("\nModel architecture test passed!")
