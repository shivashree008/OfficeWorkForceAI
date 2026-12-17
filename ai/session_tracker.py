
import time
import csv
import os


class SessionTracker:

    def __init__(self, filename="activity_events.csv"):
        self.sessions = {}
        self.filename = filename
        self.timeout = 300  # 5 minutes

        if not os.path.exists(filename):
            with open(filename, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Session_ID",
                    "Activity",
                    "Timestamp"
                ])

    def start_session(self, session_id):
        self.sessions[session_id] = {
            "last_seen": time.time(),
            "active": True
        }

    def update(self, session_id, activity):
        now = time.time()

        if session_id not in self.sessions:
            self.start_session(session_id)

        session = self.sessions[session_id]
        session["last_seen"] = now
        session["active"] = True

        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                session_id,
                activity,
                time.strftime("%Y-%m-%d %H:%M:%S")
            ])

    def pause_session(self, session_id):
        if session_id in self.sessions:
            self.sessions[session_id]["active"] = False

    def resume_session(self, session_id):
        if session_id in self.sessions:
            self.sessions[session_id]["last_seen"] = time.time()
            self.sessions[session_id]["active"] = True

    def cleanup(self):
        now = time.time()

        for session_id in list(self.sessions):
            session = self.sessions[session_id]

            if (
                not session["active"]
                and now - session["last_seen"] > self.timeout
            ):
                del self.sessions[session_id]
