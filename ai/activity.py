
import cv2
import mediapipe as mp
import math

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


class PoseActivity:

    def __init__(self):

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="pose_landmarker_lite.task"
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=10,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = PoseLandmarker.create_from_options(
            options
        )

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
        self.landmarker.close()


def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


def classify_pose(landmarks):

    left_ids = [23, 25, 27]
    right_ids = [24, 26, 28]

    angles = []

    for ids in [left_ids, right_ids]:

        points = [landmarks[i] for i in ids]

        if all(p.visibility > 0.5 for p in points):

            a = (points[0].x, points[0].y)
            b = (points[1].x, points[1].y)
            c = (points[2].x, points[2].y)

            angles.append(
                calculate_angle(a, b, c)
            )

    if not angles:
        return "Theriyala"

    average_angle = sum(angles) / len(angles)

    if average_angle < 130:
        return "SITTING"

    elif average_angle > 150:
        return "STANDING"

    return "Theriyala"
