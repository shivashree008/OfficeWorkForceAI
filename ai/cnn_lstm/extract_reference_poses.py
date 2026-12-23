
import os
import csv
import cv2
import mediapipe as mp

from .dataset import extract_pose_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(BASE_DIR, "reference_images")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "pose_landmarker_lite.task"
)

OUTPUT_PATH = os.path.join(
    IMAGE_DIR,
    "standing_reference_features.csv"
)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

def extract_references():

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=RunningMode.IMAGE,
        num_poses=1
    )

    landmarker = PoseLandmarker.create_from_options(options)

    image_extensions = (".jpg", ".jpeg", ".png", ".webp")

    try:
        with open(OUTPUT_PATH, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow(
                ["image_name"] +
                [f"feature_{i}" for i in range(132)]
            )

            for filename in os.listdir(IMAGE_DIR):

                if not filename.lower().endswith(image_extensions):
                    continue

                image_path = os.path.join(IMAGE_DIR, filename)

                frame = cv2.imread(image_path)

                if frame is None:
                    print("Cannot read:", filename)
                    continue

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect(mp_image)

                if not result.pose_landmarks:
                    print("Pose not detected:", filename)
                    continue

                landmarks = result.pose_landmarks[0]

                features = extract_pose_features(landmarks)

                writer.writerow(
                    [filename] + features.tolist()
                )

                print("Extracted:", filename)

    finally:
        landmarker.close()

    print("\nReference extraction completed!")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    extract_references()
