# 03 — ONNX Runtime Inference & Benchmarking (Arduino UNO Q)

Part of the **UNO Q Edge Vision Pipeline** project.

## What This Does

Runs `mobilenet_v3_small` ONNX inference on the Arduino UNO Q using `onnxruntime` (`CPUExecutionProvider`) across the sample images (the same set as in `01-Image-Input-Preprocessing`), comparing FP32 and static INT8 performance:

- **Preprocessing & Tensor Contract:** Preprocesses images into `(1, 3, 224, 224)` `float32` tensors and decodes `(1, 1000)` logits via softmax into Top-1 class indices and probabilities.
- **Warm-Up & Timed Benchmarking:** Runs warm-up iterations before timing repeated inference passes to measure average latency (ms), throughput (FPS), and peak process memory (RSS in MB).
- **Side-by-Side Model Comparison:** Evaluates both `mobilenet_v3_small_fp32.onnx` (with external `mobilenet_v3_small_fp32.onnx.data` weights) and `mobilenet_v3_small_int8.onnx`.

## Benchmark Results (UNO Q CPU)

Measured in Arduino App Lab with `onnxruntime 1.32.0` and `CPUExecutionProvider` (3 warm-up runs, 10 timed runs per image across the 5 sample images):

| Metric | `mobilenet_v3_small_fp32.onnx` | `mobilenet_v3_small_int8.onnx` | Notes |
| :--- | :--- | :--- | :--- |
| **Overall Avg Latency** | `59.33 ms` | `23.40 ms` | ~2.54x speedup with INT8 |
| **Throughput** | `16.86 FPS` | `42.74 FPS` | Higher CPU frame-rate headroom with INT8 |
| **Peak RSS Memory** | `211.7 MB` | `211.7 MB` | Process peak RSS across the run |
| **Top-1 Predictions** | Varied across sample images (`207`, `970`, `708`, `819`, `738`) | Repeated classes (`599`, `904`, `794`) | Static INT8 traded prediction consistency for speed |

## Folder Contents

- `main.py` — Runs ONNX Runtime inference and benchmarks FP32 vs. INT8 latency, FPS, peak RSS, and Top-1 predictions.
- `requirements.txt` — Python dependency (`onnxruntime`) for the App Lab environment.
- `README.md` — This summary.

## Benchmark Output Screenshot

![Arduino UNO Q FP32 vs. INT8 benchmark output](screenshots/uno_q_fp32_vs_int8_benchmark.png)
