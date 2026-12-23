
import cv2
import mediapipe as mp
import math
import os

# --------------------------------
# MODEL PATH
# --------------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "pose_landmarker_lite.task"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Pose model not found: {MODEL_PATH}"
    )


# --------------------------------
# MEDIAPIPE INITIALIZATION
# --------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


# --------------------------------
# POSE ACTIVITY CLASS
# --------------------------------

class PoseActivity:

    def __init__(self):

        print("Initializing MediaPipe Pose...")

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=MODEL_PATH
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=10,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = PoseLandmarker.create_from_options(
            options
        )

        print("MediaPipe Pose loaded successfully!")


    def detect(self, frame, timestamp):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        return result.pose_landmarks


    def close(self):

        if self.landmarker:
            self.landmarker.close()


# --------------------------------
# ANGLE CALCULATION
# --------------------------------

def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


# --------------------------------
# SITTING / STANDING CLASSIFICATION
# --------------------------------

def classify_pose(landmarks):

    # Full-body check using knee angle

    left_ids = [23, 25, 27]
    right_ids = [24, 26, 28]

    angles = []

    for ids in [left_ids, right_ids]:

        points = [landmarks[i] for i in ids]

        visibility = [
            p.visibility for p in points
        ]

        if all(v > 0.5 for v in visibility):

            a = (points[0].x, points[0].y)
            b = (points[1].x, points[1].y)
            c = (points[2].x, points[2].y)

            angle = calculate_angle(a, b, c)

            angles.append(angle)

    if angles:

        avg = sum(angles) / len(angles)

        if avg < 130:
            return "SITTING"

        elif avg > 150:
            return "STANDING"

        return "UNCERTAIN"


    # Webcam fallback using upper-body landmarks

    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    if (
        left_shoulder.visibility > 0.5
        and right_shoulder.visibility > 0.5
    ):

        shoulder_y = (
            left_shoulder.y + right_shoulder.y
        ) / 2

        shoulder_width = abs(
            left_shoulder.x - right_shoulder.x
        )

        if shoulder_y < 0.32 and shoulder_width < 0.35:
            return "STANDING"

        elif shoulder_y >= 0.32:
            return "SITTING"

    return "UNCERTAIN"
