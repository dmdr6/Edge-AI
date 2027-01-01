# Edge Vision Pipeline — Arduino UNO Q

An end-to-end edge computer vision workflow using PyTorch `mobilenet_v3_small` (ImageNet-1K), ONNX export and static INT8 quantization, and `onnxruntime` CPU inference on the Arduino UNO Q inside Arduino App Lab.

## Pipeline Overview

- **01 — Image Input & Preprocessing:** Loads test images (`sample_images/`) and formats them into `(1, 3, 224, 224)` `float32` tensors using resizing, BGR-to-RGB conversion, ImageNet mean/std normalization, and NCHW layout.
- **02 — ONNX Export & Static INT8 Quantization:** Exports `mobilenet_v3_small` (`opset_version=18`) to ONNX and runs static post-training quantization (`quantize_static`, `QDQ`) using calibration images.
- **03 — ONNX Runtime Inference & Benchmarking (UNO Q):** Runs `mobilenet_v3_small_fp32.onnx` and `mobilenet_v3_small_int8.onnx` in Arduino App Lab using `onnxruntime` (`1.32.0`) with `CPUExecutionProvider`, measuring average latency, throughput (FPS), peak process memory (RSS), and Top-1 predictions.

## UNO Q Benchmark Summary

Measured across the 5 sample images (`dog.jpg`, `landscape.jpg`, `mug.jpg`, `night_street.jpg`, `plant.jpg`) with 3 warm-up runs and 10 timed runs per image on `CPUExecutionProvider`:

| Metric | `mobilenet_v3_small_fp32.onnx` | `mobilenet_v3_small_int8.onnx` | Notes |
| :--- | :--- | :--- | :--- |
| **Overall Avg Latency** | `59.33 ms` | `23.40 ms` | ~2.54x speedup with INT8 |
| **Throughput** | `16.86 FPS` | `42.74 FPS` | Higher CPU frame-rate headroom with INT8 |
| **Peak RSS Memory** | `211.7 MB` | `211.7 MB` | Peak process memory across the benchmark run |
| **Top-1 Predictions** | Varied across sample images (`207`, `970`, `708`, `819`, `738`) | Repeated classes (`599`, `904`, `794`) | Static INT8 traded prediction consistency for speed |

## Key Takeaways

- **Speed vs. accuracy trade-off:** Static INT8 quantization delivered a ~2.54x latency reduction on the UNO Q CPU (`23.40 ms` vs. `59.33 ms`), while a small calibration set contributed to repeated Top-1 class predictions compared to FP32.
- **Deployment setup:** In Arduino App Lab, `onnxruntime` is installed into the app environment via `requirements.txt`, and `.onnx` / `.onnx.data` model files are placed locally for execution rather than committed to the repository.

## Next Steps

- Expand calibration data and test quantization settings to reduce Top-1 prediction drift in the INT8 model.
- Map ImageNet-1K class indices (`0–999`) to human-readable labels for clearer inspection output.
- Connect live camera capture or Arduino sketch integration when expanding beyond static sample images.
