# Object Detection and Depth Estimation

A real-time computer vision system that combines a custom-trained YOLOv8 object detector with MiDaS monocular depth estimation.

The project uses a custom dataset containing two object classes, `pen` and `case`. YOLOv8 detects and localizes objects in webcam frames, while MiDaS generates relative depth information. The two outputs are combined to estimate approximate object distances and compare their positions relative to the camera.

## Project Highlights

- Created and manually annotated a custom two-class object detection dataset.
- Trained a YOLOv8 model to detect pens and cases in real-time webcam footage.
- Integrated YOLO detections with MiDaS monocular depth estimation.
- Mapped detected object locations to corresponding regions in the MiDaS depth map.
- Used regional depth averaging to reduce noise from individual depth predictions.
- Applied a manually determined calibration factor to convert relative MiDaS outputs into approximate distance estimates.
- Compared the estimated distances of detected objects in real time.

## System Pipeline

The system processes each webcam frame using two models:

1. YOLOv8 detects objects and returns their class labels and bounding box coordinates.
2. MiDaS generates a relative depth map for the entire frame.
3. The center of each YOLO bounding box is mapped to the corresponding location in the depth map.
4. A small region around the bounding box center is sampled and averaged to reduce noise.
5. The averaged MiDaS value is converted into an approximate distance using an experimentally determined calibration factor.
6. Estimated distances are displayed alongside each detected object.
7. When multiple objects are detected, their estimated distances are compared.

```text
Webcam Frame
      │
      ├─────────────────────┐
      │                     │
      ▼                     ▼
Custom YOLOv8            MiDaS
      │                     │
Object Detection       Relative Depth Map
and Localization             │
      │                     │
      └──────────┬──────────┘
                 │
                 ▼
       Map Detection Centers
          to Depth Regions
                 │
                 ▼
        Average Depth Values
                 │
                 ▼
       Apply Calibration Scale
                 │
                 ▼
     Approximate Object Distance
```

## Custom Object Detection

The object detector was trained on a manually annotated dataset containing two classes:

- `pen`
- `case`

Annotations use the YOLO format:

```text
class_id center_x center_y width height
```

The trained model weights are stored in `best.pt`.

During inference, the model processes webcam frames and returns:

- Object class
- Bounding box coordinates
- Detection confidence

### Detection Results

The custom YOLOv8 model detects both trained object classes in real-time webcam footage.

![YOLO Detection Demo](images/yolo_detection_demo.png)

## Depth Estimation

MiDaS Small is used to generate relative depth information for each webcam frame.

YOLO and MiDaS serve different purposes in the system:

- YOLO identifies what objects are present and where they are located.
- MiDaS estimates relative depth across the entire image.

The center of each detected bounding box is used to locate the corresponding region in the MiDaS depth map.

Instead of using a single depth value, the system averages a small region around the center of each detection. This reduces the effect of noisy individual depth predictions and produces a more stable estimate.

## Distance Calibration

MiDaS produces relative depth estimates rather than absolute distances in centimetres.

To obtain approximate distance measurements, a calibration factor was determined experimentally using an object placed at a known reference distance from the camera.

The system applies the resulting scale factor to the averaged MiDaS depth value:

```text
Approximate Distance = Mean Depth Value × Calibration Scale
```

This provides approximate distance estimates under conditions similar to those used during calibration. The system is not intended to provide general-purpose metric depth measurements.

## Detection and Depth Estimation Results

The complete pipeline combines custom object detection with depth estimation.

For each detected object, the system:

- Draws the YOLO bounding box.
- Displays the detected class.
- Estimates its approximate distance from the camera.
- Compares the estimated distances when multiple objects are present.

![Depth Estimation Demo](images/depth_estimation_demo.png)

In the demonstrated example, the system detected both trained classes, estimated their approximate distances, and identified which object was closer to the camera.

## Engineering Decisions

- Used a custom-trained YOLOv8 model rather than the pretrained detector to support project-specific object classes.
- Used MiDaS Small to balance depth estimation capability with real-time webcam inference.
- Resized the MiDaS depth map to match the webcam frame dimensions, allowing YOLO bounding box coordinates to correspond to depth-map locations.
- Sampled a small region around each bounding box center instead of using a single pixel to reduce noise in depth estimates.
- Used an experimentally determined calibration factor while explicitly treating the resulting measurements as approximate distances.
- Used `torch.no_grad()` during MiDaS inference to avoid unnecessary gradient computation.
- Automatically selected CUDA when available and fell back to CPU execution otherwise.
- Used `try/finally` blocks to ensure webcam resources and OpenCV windows are released correctly.

## Repository Structure

```text
Object_Detection/
│
├── dataset/
│   ├── images/
│   └── labels/
│
├── images/
│   ├── yolo_detection_demo.png
│   └── depth_estimation_demo.png
│
├── best.pt
├── data.yaml
├── detect.py
├── detect_depth.py
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone <https://github.com/RadicalAxis/object-detection-depth-estimation>
cd Object-Detection-
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Run Custom Object Detection

```bash
python detect.py
```

This starts real-time webcam inference using the custom-trained YOLOv8 model.

Press `q` to exit.

### Run Object Detection with Depth Estimation

```bash
python detect_depth.py
```

This starts the complete YOLOv8 and MiDaS pipeline, displaying approximate object distances and comparing detected objects.

Press `q` to exit.

The first execution may require downloading the MiDaS Small model through PyTorch Hub.

## Technologies

Python · PyTorch · YOLOv8 · Ultralytics · MiDaS · OpenCV · NumPy · Computer Vision · Object Detection · Monocular Depth Estimation

## Limitations and Future Work

- Split the custom dataset into separate training and validation sets for more reliable model evaluation.
- Evaluate object detection performance using precision, recall, and mAP.
- Replace single-reference depth calibration with a more robust multi-point calibration method.
- Improve depth sampling by using object segmentation masks or larger adaptive regions instead of fixed bounding box centers.
- Evaluate distance estimation accuracy across different cameras, lighting conditions, and object positions.
- Expand the custom dataset with additional object classes and more varied training samples.