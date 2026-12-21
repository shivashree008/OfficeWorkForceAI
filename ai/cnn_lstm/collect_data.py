
import cv2
import csv
import time
import os
import mediapipe as mp

from datetime import datetime

from .dataset import extract_pose_features
from .config import ACTIVITY_CLASSES


# ---------------------------------
# PATH CONFIGURATION
# ---------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "pose_landmarker_lite.task"
    )
)

OUTPUT_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------
# MEDIAPIPE CONFIGURATION
# ---------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


# ---------------------------------
# DATA COLLECTION
# ---------------------------------

def collect_data():

    if not os.path.exists(MODEL_PATH):
        print("Pose model not found!")
        print("Expected:", MODEL_PATH)
        return

    label = input(
        "Enter activity (SITTING/STANDING/WALKING): "
    ).strip().upper()

    if label not in ACTIVITY_CLASSES:
        print("Invalid activity label!")
        return

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    landmarker = PoseLandmarker.create_from_options(options)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cannot open webcam!")
        landmarker.close()
        return

    filename = os.path.join(
        OUTPUT_DIR,
        f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    frame_count = 0
    start_time = time.monotonic()

    print("\nData collection started!")
    print("Activity:", label)
    print("Click the webcam window and press Q or ESC to stop.")

    try:

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow(
                ["label"] + [
                    f"feature_{i}" for i in range(132)
                ]
            )

            while True:

                success, frame = camera.read()

                if not success:
                    print("Failed to read webcam frame.")
                    break

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp
                )

                if result.pose_landmarks:

                    landmarks = result.pose_landmarks[0]

                    features = extract_pose_features(
                        landmarks
                    )

                    writer.writerow(
                        [label] + features.tolist()
                    )

                    frame_count += 1

                cv2.putText(
                    frame,
                    f"Activity: {label}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Frames: {frame_count}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.imshow(
                    "CNN-LSTM Data Collection",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    print("Stopping data collection...")
                    break

    except KeyboardInterrupt:
        print("\nCollection interrupted safely.")

    except Exception as error:
        print("Collection error:", error)

    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

    print("\nData collection completed!")
    print("Activity:", label)
    print("Frames collected:", frame_count)
    print("Saved file:", filename)


if __name__ == "__main__":
    collect_data()
