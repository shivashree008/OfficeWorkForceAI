import os
import cv2
import time
import csv
import sqlite3
from datetime import datetime
from collections import defaultdict, deque

from detector import detect_people
from activity import PoseActivity, classify_pose
from face_reid import FaceReID

from activity_timer import ActivityTimer

# --------------------------------
# 0. DATABASE HELPER
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "employees.db")

def log_activity_to_db(emp_label, activity, start_text, end_text, duration_sec, duration_min):
    # "EMP001 | shiva" -> emp_id="EMP001", name="shiva"
    if " | " not in emp_label:
        return  # Skip Unknown_ / Checking_ tracks

    emp_id, name = emp_label.split(" | ", 1)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO activity_logs (
            emp_id, name, activity, start_time, end_time, duration_seconds, duration_minutes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        emp_id,
        name,
        activity,
        start_text,
        end_text,
        round(duration_sec, 2),
        round(duration_min, 2)
    ))
    conn.commit()
    conn.close()


# --------------------------------
# 1. CAMERA & MODEL INITIALIZATION
# --------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    raise SystemExit

pose_model = PoseActivity()
reid = FaceReID(db_path="employees.db", threshold=0.50)

person_history = defaultdict(lambda: deque(maxlen=15))
activity_history = defaultdict(lambda: deque(maxlen=9))
stable_activity = {}

# Activity timer storage
activity_timers = {}
activity_records = []

print("Camera started. Press Q to quit.")


# --------------------------------
# 2. CLOSE ACTIVITY TIMER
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
        "Employee_ID": person_id,
        "Activity": data["activity"],
        "Start_Time": data["start_text"],
        "End_Time": end_text,
        "Duration_Seconds": round(duration, 2),
        "Duration_Minutes": round(duration_min, 2)
    })

    # Save to SQLite database
    log_activity_to_db(
        person_id,
        data["activity"],
        data["start_text"],
        end_text,
        duration,
        duration_min
    )


# --------------------------------
# 3. UPDATE ACTIVITY TIMER
# --------------------------------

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
# 4. MAIN CAMERA LOOP
# --------------------------------

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame not received.")
            break

        timestamp = int(time.monotonic() * 1000)

        # Detect people
        result = detect_people(frame)

        # Detect body poses
        poses = pose_model.detect(frame, timestamp)

        detected_ids = set()

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            raw_ids = result.boxes.id.int().cpu().tolist()
            active_raw_ids = set(raw_ids)

            h_frame, w_frame = frame.shape[:2]

            for box, raw_id in zip(boxes, raw_ids):

                x1, y1, x2, y2 = map(int, box)

                # Safe crop coordinates inside frame
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w_frame, x2), min(h_frame, y2)
                person_crop = frame[cy1:cy2, cx1:cx2]

                # Match face against employees.db
                person_id = reid.identify(raw_id, person_crop)

                detected_ids.add(person_id)

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                width = x2 - x1

                history = person_history[person_id]
                history.append((center_x, center_y))

                raw_activity = "UNCERTAIN"


                # ------------------------
                # WALKING DETECTION (WEBCAM TUNED)
                # ------------------------

                if len(history) >= 15:

                    old_x, old_y = history[0]

                    dx = abs(center_x - old_x)
                    dy = abs(center_y - old_y)
                    total_dist = (dx ** 2 + dy ** 2) ** 0.5

                    if dx > max(60, width * 0.40) and total_dist > max(85, width * 0.70):
                        raw_activity = "WALKING"


                # ------------------------
                # POSE DETECTION
                # ------------------------

                if raw_activity != "WALKING":

                    best_pose = None
                    best_distance = float("inf")

                    for landmarks in poses:

                        left_hip = landmarks[23]
                        right_hip = landmarks[24]

                        pose_x = (
                            (left_hip.x + right_hip.x) / 2
                        ) * frame.shape[1]

                        pose_y = (
                            (left_hip.y + right_hip.y) / 2
                        ) * frame.shape[0]

                        if x1 <= pose_x <= x2 and y1 <= pose_y <= y2:

                            distance = (
                                (pose_x - center_x) ** 2 +
                                (pose_y - center_y) ** 2
                            ) ** 0.5

                            if distance < best_distance:

                                best_distance = distance
                                best_pose = landmarks

                    if best_pose is not None:
                        raw_activity = classify_pose(best_pose)


                # ------------------------
                # TEMPORAL SMOOTHING
                # ------------------------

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

                    if counts[best_activity] >= 6:
                        stable_activity[person_id] = best_activity

                activity = stable_activity.get(
                    person_id,
                    "UNCERTAIN"
                )


                # ------------------------
                # UPDATE ACTIVITY TIMER
                # ------------------------

                update_activity_timer(
                    person_id,
                    activity
                )


                # ------------------------
                # DRAW BOUNDING BOX
                # ------------------------

                color = (
                    (0, 255, 0) if activity == "STANDING"
                    else (255, 150, 0) if activity == "SITTING"
                    else (0, 0, 255) if activity == "WALKING"
                    else (150, 150, 150)
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = f"{person_id} | {activity}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            # Clean up exited ByteTrack raw IDs
            reid.cleanup_lost_raw_tracks(active_raw_ids)
        else:
            reid.cleanup_lost_raw_tracks(set())


        # ------------------------
        # CLOSE INTERVALS FOR LOST TRACKS
        # ------------------------

        for person_id in list(activity_timers.keys()):

            if person_id not in detected_ids:
                close_activity(person_id)


        # ------------------------
        # DISPLAY CAMERA
        # ------------------------

        cv2.imshow("Office Workforce AI", frame)

        key = cv2.waitKey(10) & 0xFF

        if key == ord("q") or key == ord("Q") or key == 27:
            print("Stopping camera...")
            break


# --------------------------------
# 5. SAVE CSV AND RELEASE CAMERA
# --------------------------------

finally:

    # Close remaining timers
    for person_id in list(activity_timers.keys()):
        close_activity(person_id)

    # Save activity records
    filename = "activity_duration.csv"

    with open(filename, "w", newline="") as file:

        fieldnames = [
            "Employee_ID",
            "Activity",
            "Start_Time",
            "End_Time",
            "Duration_Seconds",
            "Duration_Minutes"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(activity_records)

    camera.release()
    pose_model.close()
    cv2.destroyAllWindows()

    print("\nActivity recording completed!")
    print(f"Total activity records: {len(activity_records)}")
    print(f"Saved file: {filename}")
    print(f"Saved DB: {DB_PATH}")