import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ==========================================
# Configuration
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best.pt")

# Calibration factor used to convert MiDaS
# depth values into approximate distances.
#
# This value was obtained experimentally using
# an object placed at a known reference distance.

CALIBRATION_SCALE = 0.0625

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# Load Custom YOLO Model
# ==========================================

model = YOLO(model_path)


# ==========================================
# Load MiDaS Depth Estimation Model
# ==========================================

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small"
)

midas = midas.to(device)
midas.eval()


# Load the image transformation required
# by the MiDaS Small model.

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

midas_transform = midas_transforms.small_transform


# ==========================================
# Initialize Webcam
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam")


# ==========================================
# Real-Time Detection and Depth Estimation
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break


        # ------------------------------------------
        # Run YOLO Object Detection
        # ------------------------------------------

        results = model(
            frame,
            verbose=False
        )


        # ------------------------------------------
        # Generate MiDaS Depth Map
        # ------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        input_batch = midas_transform(
            rgb_frame
        ).to(device)

        with torch.no_grad():

            depth_prediction = midas(
                input_batch
            )


        depth_map = (
            depth_prediction
            .squeeze()
            .cpu()
            .numpy()
        )

        depth_map = cv2.resize(
            depth_map,
            (
                frame.shape[1],
                frame.shape[0]
            )
        )


        # Store detected objects and their
        # approximate distance estimates.

        detected_objects = {}


        # ------------------------------------------
        # Process YOLO Detections
        # ------------------------------------------

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )


                # Calculate the center of the
                # detected bounding box.

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2


                # ------------------------------------------
                # Sample MiDaS Depth Around Object Center
                # ------------------------------------------

                depth_height, depth_width = depth_map.shape

                x1_safe = max(
                    0,
                    center_x - 3
                )

                x2_safe = min(
                    depth_width,
                    center_x + 3
                )

                y1_safe = max(
                    0,
                    center_y - 3
                )

                y2_safe = min(
                    depth_height,
                    center_y + 3
                )


                depth_region = depth_map[
                    y1_safe:y2_safe,
                    x1_safe:x2_safe
                ]


                # Calculate approximate distance
                # using the calibrated scale factor.

                if depth_region.size > 0:

                    depth_value = np.mean(
                        depth_region
                    )

                    approximate_distance_cm = (
                        depth_value
                        * CALIBRATION_SCALE
                    )

                else:

                    approximate_distance_cm = 0


                # ------------------------------------------
                # Retrieve Detected Class
                # ------------------------------------------

                class_id = int(
                    box.cls[0]
                )

                class_name = model.names[
                    class_id
                ]

                detected_objects[
                    class_name
                ] = approximate_distance_cm


                # ------------------------------------------
                # Draw Detection Results
                # ------------------------------------------

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    (
                        f"{class_name} "
                        f"{approximate_distance_cm:.1f} cm"
                    ),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )


        # ==========================================
        # Compare Detected Object Distances
        # ==========================================

        if len(detected_objects) >= 2:

            objects = list(
                detected_objects.items()
            )

            object_1, distance_1 = objects[0]
            object_2, distance_2 = objects[1]


            if distance_1 < distance_2:

                closer_text = (
                    f"{object_1} is closer by "
                    f"{abs(distance_1 - distance_2):.1f} cm"
                )

            else:

                closer_text = (
                    f"{object_2} is closer by "
                    f"{abs(distance_1 - distance_2):.1f} cm"
                )


            cv2.putText(
                frame,
                closer_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # ==========================================
        # Display Results
        # ==========================================

        cv2.imshow(
            "Object Detection and Depth Estimation",
            frame
        )


        # Press 'q' to exit.

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    cv2.destroyAllWindows()