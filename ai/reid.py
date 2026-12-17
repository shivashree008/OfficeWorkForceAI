import cv2
import numpy as np
import time


class PersonReID:
    def __init__(self, similarity_threshold=0.55, memory_seconds=3600):
        self.similarity_threshold = similarity_threshold
        self.memory_seconds = memory_seconds

        # raw_id -> {"global_id": int, "last_seen": float}
        self.track_to_global = {}

        # global_id -> {"embedding": np.array, "last_seen": float, "name": str}
        self.gallery = {}

        self.next_global_id = 1
        # Keep raw_id mapping alive for 2 seconds in case ByteTrack flickers
        self.raw_track_grace_seconds = 2.0

    def extract_embedding(self, person_crop):
        if person_crop is None or person_crop.size == 0:
            return None

        h, w = person_crop.shape[:2]
        if h < 40 or w < 20:
            return None

        # Crop center torso area
        torso = person_crop[int(h * 0.20):int(h * 0.70), int(w * 0.20):int(w * 0.80)]
        if torso.size == 0:
            torso = person_crop

        # Resize to fixed size for consistent histograms
        torso = cv2.resize(torso, (64, 128))
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        # Use ONLY Hue & Saturation (ignores lighting/brightness changes!)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
        return hist.flatten()

    def cosine_similarity(self, vec1, vec2):
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))

    def get_persistent_id(self, raw_id, person_crop, active_raw_ids):
        now = time.time()

        # 1. Already mapped raw_id (even if it flickered for < 2 sec)
        if raw_id in self.track_to_global:
            global_id = self.track_to_global[raw_id]["global_id"]
            self.track_to_global[raw_id]["last_seen"] = now
            if global_id in self.gallery:
                self.gallery[global_id]["last_seen"] = now
            return global_id

        emb = self.extract_embedding(person_crop)
        if emb is None:
            return None

        active_global_ids = {
            info["global_id"]
            for rid, info in self.track_to_global.items()
            if rid in active_raw_ids
        }

        best_match_id = None
        best_score = 0.0

        for gid, data in list(self.gallery.items()):
            if now - data["last_seen"] > self.memory_seconds:
                del self.gallery[gid]
                continue

            if gid in active_global_ids:
                continue

            score = self.cosine_similarity(emb, data["embedding"])
            if score > best_score:
                best_score = score
                best_match_id = gid

        # Debug print so you can see the exact similarity score
        if best_match_id is not None:
            print(f"[CHECK] Best match for ByteTrack {raw_id} is ID {best_match_id} -> {best_score*100:.1f}%")

        if best_match_id is not None and best_score >= self.similarity_threshold:
            print(f"[RE-ID MATCH] ByteTrack {raw_id} -> Restored ID {best_match_id}")
            self.track_to_global[raw_id] = {"global_id": best_match_id, "last_seen": now}
            # Gentle moving average
            old_emb = self.gallery[best_match_id]["embedding"]
            updated = 0.8 * old_emb + 0.2 * emb
            self.gallery[best_match_id]["embedding"] = updated / (np.linalg.norm(updated) + 1e-6)
            self.gallery[best_match_id]["last_seen"] = now
            return best_match_id

        # No match -> Create new ID
        new_id = self.next_global_id
        self.next_global_id += 1
        self.track_to_global[raw_id] = {"global_id": new_id, "last_seen": now}
        self.gallery[new_id] = {
            "embedding": emb,
            "last_seen": now,
            "name": f"Person_{new_id}"
        }
        print(f"[NEW PERSON] ByteTrack {raw_id} -> Assigned Global ID {new_id}")
        return new_id

    def cleanup_lost_raw_tracks(self, active_raw_ids):
        now = time.time()
        for rid in list(self.track_to_global.keys()):
            if rid not in active_raw_ids:
                if now - self.track_to_global[rid]["last_seen"] > self.raw_track_grace_seconds:
                    del self.track_to_global[rid]