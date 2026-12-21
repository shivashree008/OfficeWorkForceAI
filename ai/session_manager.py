
import time


class SessionManager:

    def __init__(self, timeout=60):
        self.timeout = timeout
        self.sessions = {}
        self.track_to_session = {}
        self.next_id = 1

    def check_in(self, employee_id, raw_id):
        now = time.time()

        # Reuse an existing employee session within 60 seconds
        if employee_id in self.sessions:
            session = self.sessions[employee_id]

            if now - session["last_seen"] <= self.timeout:
                session["raw_id"] = raw_id
                session["last_seen"] = now
                session["active"] = True

                self.track_to_session[raw_id] = employee_id
                return employee_id

        # Create a new session
        session_id = f"Person_{self.next_id}"
        self.next_id += 1

        self.sessions[employee_id] = {
            "session_id": session_id,
            "raw_id": raw_id,
            "last_seen": now,
            "active": True
        }

        self.track_to_session[raw_id] = employee_id

        return session_id

    def get_session(self, raw_id):
        employee_id = self.track_to_session.get(raw_id)

        if employee_id is None:
            return f"Track_{raw_id}"

        return self.sessions[employee_id]["session_id"]

    def mark_missing(self, active_raw_ids):
        now = time.time()

        for employee_id, session in self.sessions.items():
            if session["raw_id"] not in active_raw_ids:
                session["active"] = False

            if now - session["last_seen"] > self.timeout:
                session["active"] = False
