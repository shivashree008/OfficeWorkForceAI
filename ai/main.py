
import cv2
import time
from collections import defaultdict, deque

from detector import detect_people
from activity import PoseActivity, classify_pose

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

pose_model = PoseActivity()

# Store movement history separately for each person
person_history = defaultdict(lambda: deque(maxlen=10))

# Store recent activity predictions
activity_history = defaultdict(lambda: deque(maxlen=9))

# Store stable activity
stable_activity = {}

print("Camera started. Press Q to quit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        timestamp = int(time.monotonic() * 1000)

        # Detect people
        result = detect_people(frame)

        # Detect poses
        poses = pose_model.detect(frame, timestamp)

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()

            for box, person_id in zip(boxes, ids):

                x1, y1, x2, y2 = map(int, box)

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                width = x2 - x1

                history = person_history[person_id]
                history.append((center_x, center_y))

                raw_activity = "UNCERTAIN"

                # WALKING DETECTION
                if len(history) >= 10:

                    old_x, old_y = history[0]

                    distance = (
                        (center_x - old_x) ** 2 +
                        (center_y - old_y) ** 2
                    ) ** 0.5

                    if distance > max(45, width * 0.55):
                        raw_activity = "WALKING"

                # POSE DETECTION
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

                # TEMPORAL SMOOTHING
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

                # DRAW BOX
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

                label = f"ID: {person_id} | {activity}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        cv2.imshow("Office Workforce AI", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    pose_model.close()
    cv2.destroyAllWindows()
