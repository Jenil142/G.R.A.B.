# Warehouse YOLO11n ONNX Models

Drop your Google Colab fine-tuned ONNX model here as:

```text
warehouse_yolo11n.onnx
```

Required class index mapping (3 classes):
- `0`: `rack`
- `1`: `pallet`
- `2`: `cone`

When `slam_navigation.launch.py` runs with default `detector_type:=auto`, `semantic_keepout_mapper_node` automatically loads `warehouse_yolo11n.onnx` if present, and falls back to `WarehouseColorDetector` otherwise.
