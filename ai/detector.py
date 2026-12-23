
import os
from ultralytics import YOLO

# --------------------------------
# FILE PATHS
# --------------------------------

AI_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(AI_DIR, "yolo11n.pt")

TRACKER_PATH = os.path.join(
    AI_DIR,
    "custom_bytetrack.yaml"
)

# --------------------------------
# LOAD YOLO MODEL
# --------------------------------

print("Loading YOLO11 model...")

model = YOLO(MODEL_PATH)

print("YOLO11 loaded successfully!")


# --------------------------------
# PERSON DETECTION + TRACKING
# --------------------------------

def detect_people(frame):

    results = model.track(
        source=frame,

        persist=True,

        classes=[0],

        conf=0.4,

        tracker=TRACKER_PATH,

        verbose=False
    )

    return results[0]
