# Focused Quantization Lab

A beginner-friendly, CPU-only PyTorch lab that walks through **Post-Training Quantization (PTQ)**, evaluates **FP32 vs. INT8** trade-offs, and handles **ONNX export** with safe fallbacks.

## What Each Script Does

- **`01_int8_quantization.py`**
  - Sets a deterministic seed (`42`) and uses `torch.device("cpu")`.
  - Creates a synthetic dataset (`600` training samples, `16` features, `3` classes) and a small MLP (`Linear(16, 32) -> ReLU -> Linear(32, 3)`).
  - Trains briefly on CPU, switches to `.eval()`, applies dynamic INT8 quantization (`torchao` first, with safe fallbacks), and checks output shapes and finiteness.
- **`02_fp32_vs_int8_eval.py`**
  - Evaluates FP32 vs. INT8 on a held-out synthetic test split (`180` samples).
  - Measures **Top-1 Accuracy**, **Serialized Size (KB and MB)** via temporary `.pt` files, and **Max Absolute Output Difference**.
- **`03_onnx_and_summary.py`**
  - Attempts to export the trained FP32 model to `tiny_mlp_fp32.onnx` with safe error handling.
  - Prints the final summary table of quantization mode, finiteness check, ONNX status, and FP32 vs. INT8 metrics.

## How to Run

Run each script on CPU:

```bash
python 01_int8_quantization.py
python 02_fp32_vs_int8_eval.py
python 03_onnx_and_summary.py
