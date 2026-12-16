
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")


def detect_people(frame):

    results = model.track(
        source=frame,

        # Continue tracking between frames
        persist=True,

        # Detect only people
        classes=[0],

        # Detection confidence threshold
        conf=0.4,

        # Tracking configuration
        tracker="custom_bytetrack.yaml",

        # Avoid unnecessary terminal output
        verbose=False
    )

    return results[0]
