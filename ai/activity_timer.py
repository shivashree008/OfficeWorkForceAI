
import csv
import os
import time
from datetime import datetime


class ActivityTimer:

    def __init__(
        self,
        filename="activity_duration.csv",
        grace_seconds=2.0
    ):
        self.filename = filename
        self.grace_seconds = grace_seconds

        self.timers = {}
        self.records = []

    def start(self, track_id, activity, now):

        self.timers[track_id] = {
            "activity": activity,
            "start": now,
            "last_seen": now,
            "last_activity_time": now,
            "start_text": datetime.fromtimestamp(
                now
            ).strftime("%Y-%m-%d %H:%M:%S")
        }

    def update(self, track_id, activity):

        now = time.time()
        current = self.timers.get(track_id)

        # Don't start a timer for an uncertain activity
        if current is None:

            if activity == "UNCERTAIN":
                return

            self.start(track_id, activity, now)
            return

        # The person is still visible, even if activity is uncertain
        current["last_seen"] = now

        if activity == "UNCERTAIN":
            return

        # Same activity continues
        if current["activity"] == activity:

            current["last_activity_time"] = now
            return

        # Activity changed: close previous activity
        self.close(track_id)

        # Start the new activity
        self.start(track_id, activity, now)

    def close(self, track_id):

        data = self.timers.pop(track_id, None)

        if data is None:
            return

        # Use last confirmed activity time
        end_time = data["last_activity_time"]

        duration = max(
            0,
            end_time - data["start"]
        )

        end_text = datetime.fromtimestamp(
            end_time
        ).strftime("%Y-%m-%d %H:%M:%S")

        self.records.append({
            "Track_ID": track_id,
            "Activity": data["activity"],
            "Start_Time": data["start_text"],
            "End_Time": end_text,
            "Duration_Seconds": round(duration, 2),
            "Duration_Minutes": round(duration / 60, 2)
        })

    def cleanup(self, active_ids):

        now = time.time()

        for track_id, data in list(self.timers.items()):

            if track_id not in active_ids:

                if now - data["last_seen"] > self.grace_seconds:
                    self.close(track_id)

    def save(self):

        # Close remaining active timers
        for track_id in list(self.timers.keys()):
            self.close(track_id)

        fields = [
            "Track_ID",
            "Activity",
            "Start_Time",
            "End_Time",
            "Duration_Seconds",
            "Duration_Minutes"
        ]

        folder = os.path.dirname(
            os.path.abspath(self.filename)
        )

        os.makedirs(folder, exist_ok=True)

        with open(
            self.filename,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )

            writer.writeheader()
            writer.writerows(self.records)

        print(
            f"[TIMER] Saved {len(self.records)} records to {self.filename}"
        )
