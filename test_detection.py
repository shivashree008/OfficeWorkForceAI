
import cv2 
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open laptop webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not available!")
    exit()

print("AI Person Detection Started!")
print("Press Q to stop")

while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera")
        break

    # Detect and track people
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Draw detection boxes and IDs
    output = results[0].plot()

    cv2.imshow("Office Workforce AI", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
