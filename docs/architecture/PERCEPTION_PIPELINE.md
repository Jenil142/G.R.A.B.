# Perception Pipeline

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Sensor Inputs

- RGB / depth camera stream (sensor selection pending freeze)
- Camera intrinsics and extrinsics relative to robot base frame

## 2. Processing Stages

- Image acquisition and preprocessing
- Warehouse box detection and bounding/pose estimation
- QR code detection and payload decoding
- Target pose projection into `base_link` / `map` frames

## 3. Outputs and Consumers

- Detection messages and target poses via `grab_interfaces`
- Consumed by `grab_mission_manager` for alignment and pickup verification

## 4. Open Decisions

- Model format, inference runtime, and target frame rate (pending hardware benchmark)
- Lighting and occlusion test tolerances
