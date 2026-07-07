import os

import cv2
from ultralytics import YOLO


# ==========================================
# Path Setup
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best.pt")


# ==========================================
# Load Custom YOLO Model
# ==========================================

model = YOLO(model_path)


# ==========================================
# Initialize Webcam
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam")


# ==========================================
# Real-Time Object Detection
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break


        # Run custom YOLO model on the current frame

        results = model(
            frame,
            verbose=False
        )


        # Draw bounding boxes, class names,
        # and confidence scores

        annotated_frame = results[0].plot()


        # Display detection results

        cv2.imshow(
            "YOLO Object Detection",
            annotated_frame
        )


        # Press 'q' to exit

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    cv2.destroyAllWindows()