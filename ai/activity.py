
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

    # --------------------------------
    # 1. FULL-BODY CHECK (KNEE ANGLE)
    # --------------------------------
    left_ids = [23, 25, 27]   # Hip, Knee, Ankle
    right_ids = [24, 26, 28]

    angles = []

    for side, ids in [("LEFT", left_ids), ("RIGHT", right_ids)]:
        points = [landmarks[i] for i in ids]
        visibility = [p.visibility for p in points]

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

    # --------------------------------
    # 2. WEBCAM FALLBACK (UPPER BODY ONLY)
    # --------------------------------
    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    if left_shoulder.visibility > 0.5 and right_shoulder.visibility > 0.5:
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2  # 0.0 = top, 1.0 = bottom
        shoulder_width = abs(left_shoulder.x - right_shoulder.x)

        # Tune these thresholds for your webcam height if needed:
        # When standing back from a laptop webcam, shoulders are typically higher (y < 0.35)
        # or further away (smaller shoulder_width).
        if shoulder_y < 0.32 and shoulder_width < 0.35:
            return "STANDING"
        elif shoulder_y >= 0.32:
            return "SITTING"

    return "UNCERTAIN"