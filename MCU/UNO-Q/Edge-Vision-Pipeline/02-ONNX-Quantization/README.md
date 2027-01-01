# Task 2: ONNX Export & Static INT8 Quantization

Part of the **UNO Q Edge Vision Pipeline** project.

## What This Does

Exports a pretrained `mobilenet_v3_small` (ImageNet-1K) model from PyTorch to ONNX and performs static post-training quantization to INT8:

- **FP32 ONNX Export:** Exports `mobilenet_v3_small` with input shape `(1, 3, 224, 224)` (`input`) and output shape `(1, 1000)` (`logits`) using `opset_version=18` and constant folding.
- **Static INT8 Quantization:** Runs `quantize_static` using a calibration reader over `sample_images/` with `QuantFormat.QDQ`.
- **Model Inspection:** Prints file sizes and input/output tensor metadata for both the FP32 and INT8 models.

## Notes on Generated Artifacts & File Sizes

- **External weights (`.onnx.data`):** Depending on the PyTorch ONNX exporter path, the FP32 model may write a small `.onnx` graph file alongside an external `mobilenet_v3_small_fp32.onnx.data` weights file, whereas the static INT8 output can be a self-contained `.onnx` file including quantization (`QDQ`) nodes and metadata.
- **Git hygiene:** Generated `.onnx` and `.onnx.data` files are typically excluded from version control and regenerated locally by running the script.

## Folder Contents

- `export_and_quantize_mobilenet.py` — Exports the FP32 ONNX model, runs static INT8 quantization using calibration images, and verifies tensor shapes/types.
- `sample_images/` — Calibration images used during static quantization.
- `README.md` — This summary.
