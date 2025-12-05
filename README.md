# Monocular Object Following Pipeline (Two-Stage + Synthetic Data)

## 1. Overview

This document describes a lightweight yet high-accuracy pipeline for tracking a **known object** in 3D using a **single RGB camera**, without full 6D pose estimation. The system outputs:

- **Distance to the object** (approximate metric depth)
- **Bearing** (horizontal angle from camera/robot forward axis)
- **Heading bin** (discrete yaw of the object relative to the camera)

Core design:

1. **Stage 1:** Ultralytics **YOLO11-small** model detects up to **2 objects** per frame.
2. **Stage 2:** EfficientNet-Lite0 model estimates a **heading bin** from the cropped object image.
3. **Geometry + bins:** Known object size + camera intrinsics + heading bin → distance, bearing, heading.
4. **Data:** Training data is generated primarily using **Isaac Sim Replicator** from the CAD model.

---

## 2. High-Level Architecture

### 2.1 Components

- **RGB Camera**
  - Single monocular camera mounted rigidly to the robot.
  - Calibrated intrinsics: \( f_x, f_y, c_x, c_y \).

- **Detector: Ultralytics YOLO11-small**
  - Lightweight object detector (Ultralytics YOLO11-small).
  - Trained for **one specific object class** (the target object).
  - At inference, detects up to **2 instances** of the object.

- **Heading Classifier: EfficientNet-Lite0**
  - Backbone: EfficientNet-Lite0 (ImageNet-pretrained).
  - Input: cropped object patch from detector, resized to fixed resolution.
  - Output: **heading bin** (up to 12 bins) representing object yaw relative to camera.

- **Geometry Module**
  - Uses:
    - Bbox size (height/width in pixels),
    - Known real-world size of object from CAD,
    - Camera intrinsics,
  - to estimate **distance** and **bearing**.

- **Control/Integration Layer** (outside of this document’s scope)
  - Consumes \((\text{distance}, \text{bearing}, \text{heading\_bin})\).
  - Generates motion commands to approach and align with the object.

---

## 3. Coordinate Frames & Definitions

- **Camera Frame**:
  - Origin at camera optical center.
  - \( +Z \): forward along optical axis.
  - \( +X \): to the right.
  - \( +Y \): down (usual computer vision convention).

- **Image Coordinates**:
  - Pixel coordinates \((u, v)\).
  - Principal point (optical center) at \((c_x, c_y)\).
  - Focal lengths \(f_x, f_y\) in pixels.

- **Outputs:**
  - **Distance** \(d\): approximate Euclidean distance from camera to object center.
  - **Bearing** \(\theta\): horizontal angle of object relative to camera forward axis.
  - **Heading yaw** \(\psi\): object’s yaw relative to camera; discretized into bins.

---

## 4. Heading Bins (EfficientNet-Lite0 Output)

The EfficientNet-Lite0 classifier predicts a **discrete heading bin** corresponding to object yaw \(\psi\) in camera frame. Up to **12 bins** are used, e.g.:

- **12-bin example (30° each)**:
  - Bin 0: \(-15° \to +15°\) (front)
  - Bin 1: \(+15° \to +45°\)
  - Bin 2: \(+45° \to +75°\)
  - ...
  - Bin 6: around \(180°\) (back)
  - ...
  - Bin 11: \(-45° \to -15°\)

(Exact bin boundaries can be adjusted; bins are defined during data generation and training.)

Each bin corresponds to a representative yaw angle, e.g. the bin center, which is used as the approximate heading.

---

## 5. Inference Pipeline

### 5.1 Step-by-Step Data Flow

For each RGB frame:

1. **Input Frame Acquisition**
   - Capture RGB image from camera: `frame_rgb` (H×W×3).

2. **Stage 1 – YOLO11-small Detection**
   - Preprocess `frame_rgb` (resize, normalize).
   - Run Ultralytics YOLO11-small model on GPU.
   - Get detections: bounding boxes \((u, v, w, h)\), class scores.
   - Keep up to **2 highest-confidence target detections**:
     - For each detection \(i\):
       - Bbox center: \((u_{c,i}, v_{c,i})\)
       - Bbox height: \(h_{\text{px}, i}\)
       - Bbox width: \(w_{\text{px}, i}\)

3. **Crop & Resize for Heading Model**
   - For each detection:
     - Crop the image patch corresponding to the bbox from `frame_rgb`.
     - Resize crop to heading model input size (e.g. 160×160 or 192×192).
     - Apply EfficientNet-Lite0 preprocessing (normalize, etc.).

4. **Stage 2 – EfficientNet-Lite0 Heading Classification**
   - Run EfficientNet-Lite0 on each cropped patch.
   - Output: probability distribution over heading bins.
   - Select `heading_bin_i = argmax(probabilities)`.
   - Optionally also compute a **representative yaw**:
     - \(\psi_i = \text{bin\_center}[heading\_bin_i]\).

5. **Geometry-Based Distance Estimation**
   - From CAD, select a stable dimension, e.g. **real object height** \(H_{\text{real}}\).
   - For detection \(i\), using image bbox height \(h_{\text{px}, i}\) and camera intrinsics:
     \[
     d_i \approx \frac{f_y \cdot H_{\text{real}}}{h_{\text{px}, i}}
     \]
   - Optionally refine via regression using measured data:
     - e.g. \( d_i \approx a / h_{\text{px},i} + b \).

6. **Bearing Computation**
   - For bbox center \((u_{c,i}, v_{c,i})\):
     - Normalized x:
       \[
       x_{n,i} = \frac{u_{c,i} - c_x}{f_x}
       \]
     - Bearing:
       \[
       \theta_i = \arctan(x_{n,i})
       \]
   - \(\theta_i\) is the horizontal angle from the camera’s forward direction.

7. **Output Per Object**
   For each detected object \(i\), the pipeline outputs:

   - **Distance**: \(d_i\) (approx. meters).
   - **Bearing**: \(\theta_i\) (radians or degrees).
   - **Heading bin**: `heading_bin_i` (0–11 or similar).
   - Optional: **Represented heading yaw**: \(\psi_i\) (bin center angle).

---

## 6. Synthetic Data Generation (Isaac Sim Replicator)

### 6.1 Purpose

Isaac Sim Replicator is used to generate labeled data for:

- **Detector training** (YOLO11-small):
  - 2D bounding boxes.
- **Heading classifier training** (EfficientNet-Lite0):
  - Cropped object patches + heading bin labels.
- Optional calibration/refinement dataset for **distance regression** vs bbox size.

### 6.2 Data Generation Setup

1. **Import CAD Model**
   - Import the target object’s CAD into Isaac Sim.
   - Define its “front” direction in the model frame.

2. **Scene Configuration**
   - Set up multiple environments or randomize:
     - Backgrounds (textures, structures).
     - Lighting conditions.
     - Camera poses (position, height, roll/pitch).

3. **Object Pose Sampling**
   For each synthetic frame:

   - Randomize object pose:
     - Position in front of camera at random distances within [\(d_{\min}, d_{\max}\)].
     - Random yaw angle \(\psi \in [-180°, 180°]\).
     - Optional small variation in roll/pitch.

   - Ensure object is visible and not occluded beyond a threshold.

4. **Label Generation via Replicator**
   - Camera captures RGB image.
   - Replicator provides:
     - 2D bounding boxes for the object.
     - Ground truth 3D pose, including yaw relative to camera → heading yaw \(\psi\).
   - For each frame:
     - Save full frame + bbox data for detector training.
     - Crop object patch using bbox → training sample for heading classifier.
     - Compute **heading bin** for classifier label:
       - Assign \(\psi\) to one of 12 bins based on defined intervals.
     - Log ground truth distance (from camera and/or world coordinates) for any optional regression fitting.

5. **Dataset Composition**
   - Generate **tens of thousands** of samples with:
     - Various yaw angles,
     - Distances,
     - Lighting,
     - Backgrounds,
     - Optional image augmentations.

### 6.3 Training Targets

- **YOLO11-small Detector:**
  - Input: full synthetic frames.
  - Labels: bounding boxes + object class (target object).
  - Goal: robust detection across yaw, distance, and environments.

- **EfficientNet-Lite0 Heading Classifier:**
  - Input: cropped patches (from synthetic bbox).
  - Labels: heading bin index (0 to N_bins−1).
  - Goal: accurately classify object yaw into discrete bins.

---

## 7. Summary of Outputs & Intended Use

For each frame (and per-object up to 2 objects), the final system produces:

- `distance` \(\approx d_i\):  
  Approximate metric distance from camera to object center.

- `bearing` \(\approx \theta_i\):  
  Horizontal angle of the object relative to camera’s forward axis.

- `heading_bin` (and optional `heading_yaw` \(\psi_i\)):  
  Discrete orientation of object (front/side/back/etc.) relative to camera.

These outputs can be consumed by a motion controller which:

- Approaches the object until \(d_i \to d_\text{target}\),
- Rotates to align bearing \(\theta_i\) with zero (centered),
- Optionally uses heading \(\psi_i\) to position the robot **in front** of the object rather than at its sides or back.

---
