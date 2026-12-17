import os
import cv2
import sqlite3
import numpy as np
import time
from collections import Counter
from insightface.app import FaceAnalysis

class FaceReID:
    def __init__(self, db_path="employees.db", threshold=0.50, confirm_frames=3, frame_skip=4):
        self.db_path = db_path
        self.threshold = threshold
        self.confirm_frames = confirm_frames  # Require N matching frames before locking
        self.frame_skip = frame_skip          # Run InsightFace every Nth frame if unlocked

        print("Loading InsightFace model for recognition...")
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(320, 320))

        self.employees = []
        self.load_employees()

        # ByteTrack raw_id -> {"label": "EMP001 | Name", "last_seen": float}
        self.track_cache = {}
        # Temporary vote buffer before locking: raw_id -> list of matched labels
        self.vote_buffer = {}
        # Frame counter per unlocked track
        self.track_frame_count = {}
        self.raw_track_grace_seconds = 2.0

    def load_employees(self):
        self.employees = []
        base_dir = os.path.dirname(os.path.abspath(__file__))
        db_full_path = os.path.join(base_dir, self.db_path)

        conn = sqlite3.connect(db_full_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                emp_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("SELECT emp_id, name, embedding FROM employees")
        for emp_id, name, emb_blob in cursor.fetchall():
            emb = np.frombuffer(emb_blob, dtype=np.float32)
            self.employees.append({
                "emp_id": emp_id,
                "name": name,
                "embedding": emb
            })
        conn.close()
        print(f"[DB] Loaded {len(self.employees)} employees from {db_full_path}")

    def _is_blurry(self, image, min_variance=35.0):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < min_variance

    def identify(self, raw_id, person_crop):
        now = time.time()

        # 1. Reuse locked identity immediately (fast path)
        if raw_id in self.track_cache:
            self.track_cache[raw_id]["last_seen"] = now
            return self.track_cache[raw_id]["label"]

        if person_crop is None or person_crop.size == 0 or not self.employees:
            return f"Unknown_{raw_id}"

        # 2. Skip InsightFace on intermediate frames to keep webcam FPS smooth
        count = self.track_frame_count.get(raw_id, 0)
        self.track_frame_count[raw_id] = count + 1
        if count % self.frame_skip != 0:
            return f"Checking_{raw_id}"

        # 3. Skip blurry frames
        if self._is_blurry(person_crop):
            return f"Checking_{raw_id}"

        faces = self.app.get(person_crop)
        if not faces:
            return f"Checking_{raw_id}"

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        # 4. Ignore tiny faces (too far / noisy crop)
        face_w = face.bbox[2] - face.bbox[0]
        face_h = face.bbox[3] - face.bbox[1]
        if face_w < 50 or face_h < 50:
            return f"Checking_{raw_id}"

        emb = face.normed_embedding.astype(np.float32)

        # One-to-one lock: skip employees already assigned to another active track
        used_labels = {
            info["label"]
            for rid, info in self.track_cache.items()
            if rid != raw_id
        }

        best_emp = None
        best_score = -1.0

        for emp in self.employees:
            emp_label = f"{emp['emp_id']} | {emp['name']}"
            if emp_label in used_labels:
                continue

            score = float(np.dot(emb, emp["embedding"]))
            if score > best_score:
                best_score = score
                best_emp = emp

        # 5. Multi-frame voting before locking the track
        if best_emp is not None and best_score >= self.threshold:
            candidate = f"{best_emp['emp_id']} | {best_emp['name']}"
            votes = self.vote_buffer.setdefault(raw_id, [])
            votes.append(candidate)

            # Keep only the most recent votes
            if len(votes) > self.confirm_frames:
                votes.pop(0)

            top_label, top_count = Counter(votes).most_common(1)[0]
            if top_count >= self.confirm_frames:
                self.track_cache[raw_id] = {"label": top_label, "last_seen": now}
                self.vote_buffer.pop(raw_id, None)
                self.track_frame_count.pop(raw_id, None)
                print(f"[LOCKED] Track {raw_id} -> {top_label} (score: {best_score:.2f}, votes: {top_count}/{self.confirm_frames})")
                return top_label

            return f"Checking_{raw_id}"

        return f"Unknown_{raw_id}"

    def cleanup_lost_raw_tracks(self, active_raw_ids):
        now = time.time()
        for rid in list(self.track_cache.keys()):
            if rid not in active_raw_ids:
                if now - self.track_cache[rid]["last_seen"] > self.raw_track_grace_seconds:
                    del self.track_cache[rid]

        for rid in list(self.vote_buffer.keys()):
            if rid not in active_raw_ids:
                self.vote_buffer.pop(rid, None)
                self.track_frame_count.pop(rid, None)