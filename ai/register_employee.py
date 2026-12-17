import cv2
import sqlite3
import numpy as np
from insightface.app import FaceAnalysis

# 1. Connect to SQLite database
conn = sqlite3.connect("employees.db")
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS employees (
        emp_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        embedding BLOB NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.commit()

# 2. Load InsightFace model
print("Loading InsightFace model...")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

emp_id = input("Enter Employee ID (e.g., EMP001): ").strip()
name = input("Enter Employee Name: ").strip()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not detected!")
    conn.close()
    raise SystemExit

print("\nClick on the webcam window, look at the camera, and press 'S' to save (or 'Q' to quit).")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera frame not received.")
        break

    faces = app.get(frame)

    # Sort faces by size (largest face first)
    faces = sorted(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        reverse=True
    )

    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = map(int, face.bbox)
        # Green box for the main (largest) face, grey for any background face
        color = (0, 255, 0) if idx == 0 else (150, 150, 150)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # On-screen status
    status = f"Faces: {len(faces)} | Click window & press S to Save, Q to Quit"
    cv2.putText(
        frame,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow("Register Employee", frame)
    key = cv2.waitKey(15) & 0xFF

    if key in (ord("s"), ord("S")):
        if len(faces) >= 1:
            main_face = faces[0]
            emb = main_face.normed_embedding.astype(np.float32)
            cursor.execute(
                "INSERT OR REPLACE INTO employees (emp_id, name, embedding) VALUES (?, ?, ?)",
                (emp_id, name, emb.tobytes())
            )
            conn.commit()
            print(f"\n[SAVED] {name} ({emp_id}) saved to employees.db!")
            break
        else:
            print("[WAIT] No face detected. Look at the camera with good light and press S again.")

    elif key in (ord("q"), ord("Q"), 27):
        print("Cancelled.")
        break

cap.release()
conn.close()
cv2.destroyAllWindows()