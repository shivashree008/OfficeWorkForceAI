
import os
import cv2
import csv
import time
import numpy as np

from datetime import datetime
from collections import defaultdict, deque

from ai.detector import detect_people
from ai.activity import PoseActivity
from ai.cnn_lstm.predict import ActivityPredictor
from ai.cnn_lstm.dataset import extract_pose_features

from ai.session_manager import SessionManager
session_manager = SessionManager(timeout=60)


# --------------------------------
# 1. CONFIGURATION
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "activity_duration.csv"
)

SEQUENCE_LENGTH = 10
SMOOTHING_WINDOW = 9
MIN_STABLE_PREDICTIONS = 6

# --------------------------------
# 2. CAMERA INITIALIZATION
# --------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    raise SystemExit

pose_model = None
activity_predictor = None

# Each temporary tracking ID gets its own pose sequence
pose_sequences = defaultdict(
    lambda: deque(maxlen=SEQUENCE_LENGTH)
)

# Activity smoothing
activity_history = defaultdict(
    lambda: deque(maxlen=SMOOTHING_WINDOW)
)

stable_activity = {}

# Activity timers
activity_timers = {}
activity_records = []

print("Initializing MediaPipe Pose...")

# --------------------------------
# 3. ACTIVITY TIMER FUNCTIONS
# --------------------------------

def close_activity(person_id):

    if person_id not in activity_timers:
        return

    data = activity_timers.pop(person_id)

    end_time = time.time()

    duration = end_time - data["start"]
    duration_min = duration / 60

    end_text = datetime.fromtimestamp(
        end_time
    ).strftime("%Y-%m-%d %H:%M:%S")

    activity_records.append({
        "Tracking_ID": person_id,
        "Activity": data["activity"],
        "Start_Time": data["start_text"],
        "End_Time": end_text,
        "Duration_Seconds": round(duration, 2),
        "Duration_Minutes": round(duration_min, 2)
    })

    print(
        f"{person_id} | {data['activity']} | "
        f"{round(duration, 2)} seconds"
    )


def update_activity_timer(person_id, activity):

    now = time.time()

    current = activity_timers.get(person_id)

    if activity == "UNCERTAIN":

        close_activity(person_id)
        return

    if current is None:

        activity_timers[person_id] = {
            "activity": activity,
            "start": now,
            "start_text": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

    elif current["activity"] != activity:

        close_activity(person_id)

        activity_timers[person_id] = {
            "activity": activity,
            "start": now,
            "start_text": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }


# --------------------------------
# 4. MATCH POSE WITH PERSON BOX
# --------------------------------

def find_best_pose(poses, box, frame_width, frame_height):

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    best_pose = None
    best_distance = float("inf")

    for landmarks in poses:

        if len(landmarks) < 29:
            continue

        left_hip = landmarks[23]
        right_hip = landmarks[24]

        pose_x = (
            (left_hip.x + right_hip.x) / 2
        ) * frame_width

        pose_y = (
            (left_hip.y + right_hip.y) / 2
        ) * frame_height

        if x1 <= pose_x <= x2 and y1 <= pose_y <= y2:

            distance = (
                (pose_x - center_x) ** 2 +
                (pose_y - center_y) ** 2
            ) ** 0.5

            if distance < best_distance:

                best_distance = distance
                best_pose = landmarks

    return best_pose


# --------------------------------
# 5. TEMPORAL SMOOTHING
# --------------------------------

def smooth_activity(person_id, raw_activity):

    predictions = activity_history[person_id]

    if raw_activity != "UNCERTAIN":

        predictions.append(raw_activity)

    if predictions:

        counts = {
            activity: predictions.count(activity)
            for activity in set(predictions)
        }

        best_activity = max(
            counts,
            key=counts.get
        )

        if counts[best_activity] >= MIN_STABLE_PREDICTIONS:

            stable_activity[person_id] = best_activity

    return stable_activity.get(
        person_id,
        "UNCERTAIN"
    )


# --------------------------------
# 6. MAIN CAMERA LOOP
# --------------------------------

try:

    pose_model = PoseActivity()

    activity_predictor = ActivityPredictor(
        confidence_threshold=0.60
    )

    print("\n================================")
    print("OFFICE WORKFORCE AI STARTED")
    print("CNN-LSTM Activity Detection")
    print("Press Q to quit")
    print("================================\n")

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera frame not received.")
            break

        timestamp = int(
            time.monotonic() * 1000
        )

        frame_height, frame_width = frame.shape[:2]

        # --------------------------------
        # PERSON DETECTION + TRACKING
        # --------------------------------

        result = detect_people(frame)

        # --------------------------------
        # MEDIAPIPE POSE DETECTION
        # --------------------------------

        poses = pose_model.detect(
            frame,
            timestamp
        )

        detected_ids = set()

        active_raw_ids = set()

        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):

            boxes = result.boxes.xyxy.cpu().numpy()

            raw_ids = result.boxes.id.int().cpu().tolist()

            active_raw_ids = set(raw_ids)

            # --------------------------------
            # PROCESS EACH TRACKED PERSON
            # --------------------------------

            for box, raw_id in zip(boxes, raw_ids):

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

                # Temporary tracking identity.
                # No face-based employee identification.
                person_id = f"Track_{raw_id}"

                detected_ids.add(person_id)

                # Keep coordinates inside frame
                x1 = max(0, x1)
                y1 = max(0, y1)

                x2 = min(frame_width, x2)
                y2 = min(frame_height, y2)

                # --------------------------------
                # CNN-LSTM PREDICTION
                # --------------------------------

                raw_activity = "UNCERTAIN"
                confidence = 0.0

                best_pose = find_best_pose(
                    poses,
                    (x1, y1, x2, y2),
                    frame_width,
                    frame_height
                )

                if best_pose is not None:

                    # Extract 132 features
                    pose_features = extract_pose_features(
                        best_pose
                    )

                    # Add current frame to this person's sequence
                    pose_sequences[raw_id].append(
                        pose_features
                    )

                    # Predict only after collecting 10 frames
                    if len(pose_sequences[raw_id]) == SEQUENCE_LENGTH:

                        sequence = np.asarray(
                            pose_sequences[raw_id],
                            dtype=np.float32
                        )

                        prediction = activity_predictor.predict(
                            sequence
                        )

                        raw_activity = prediction["activity"]

                        confidence = prediction["confidence"]

                else:

                    # Don't combine disconnected pose sequences
                    pose_sequences[raw_id].clear()

                # --------------------------------
                # TEMPORAL SMOOTHING
                # --------------------------------

                activity = smooth_activity(
                    person_id,
                    raw_activity
                )

                # --------------------------------
                # ACTIVITY TIMER
                # --------------------------------

                update_activity_timer(
                    person_id,
                    activity
                )

                # --------------------------------
                # DRAW BOUNDING BOX
                # --------------------------------

                if activity == "STANDING":

                    color = (0, 255, 0)

                elif activity == "SITTING":

                    color = (255, 150, 0)

                elif activity == "WALKING":

                    color = (0, 0, 255)

                else:

                    color = (150, 150, 150)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Show confidence only when prediction is available
                label = f"{person_id} | {activity}"

                if raw_activity != "UNCERTAIN":

                    label += f" | {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                # Show sequence collection progress
                sequence_count = len(
                    pose_sequences[raw_id]
                )

                if sequence_count < SEQUENCE_LENGTH:

                    progress_text = (
                        f"Collecting: {sequence_count}/10"
                    )

                    cv2.putText(
                        frame,
                        progress_text,
                        (x1, min(y2 + 20, frame_height - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )

            # --------------------------------
            # CLEAN UP LOST TRACKING IDS
            # --------------------------------

            for raw_id in list(pose_sequences.keys()):

                if raw_id not in active_raw_ids:

                    pose_sequences.pop(raw_id, None)

            # --------------------------------
            # CLOSE TIMERS FOR LOST PEOPLE
            # --------------------------------

            for person_id in list(activity_timers.keys()):

                if person_id not in detected_ids:

                    close_activity(person_id)

                    activity_history.pop(person_id, None)
                    stable_activity.pop(person_id, None)

        else:

            # No tracked people in current frame
            for person_id in list(activity_timers.keys()):

                close_activity(person_id)

            activity_history.clear()
            stable_activity.clear()
            pose_sequences.clear()

        # --------------------------------
        # DISPLAY CAMERA
        # --------------------------------

        cv2.imshow(
            "Office Workforce AI - CNN LSTM",
            frame
        )

        key = cv2.waitKey(10) & 0xFF

        if key == ord("q") or key == ord("Q") or key == 27:

            print("Stopping camera...")
            break


# --------------------------------
# 7. CLEANUP AND SAVE
# --------------------------------

finally:

    # Close remaining activity timers
    for person_id in list(activity_timers.keys()):

        close_activity(person_id)

    # Save activity records
    fieldnames = [
        "Tracking_ID",
        "Activity",
        "Start_Time",
        "End_Time",
        "Duration_Seconds",
        "Duration_Minutes"
    ]

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(activity_records)

    camera.release()

    if pose_model is not None:

        pose_model.close()

    cv2.destroyAllWindows()

    print("\n================================")
    print("ACTIVITY RECORDING COMPLETED")
    print("Total activity records:", len(activity_records))
    print("Saved CSV:", CSV_PATH)
    print("================================")
