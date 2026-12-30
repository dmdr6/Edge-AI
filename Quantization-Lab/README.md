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
```

## Results

* **Quantization Mode:** `INT8 Dynamic (torchao quantize_)`
* **Finite Outputs OK:** `True`
* **ONNX Export:** `Skipped (AttributeError: 'NoneType' object has no attribute 'flush')`

| Metric | FP32 | INT8 |
| --- | --- | --- |
| **Accuracy (%)** | `100.00` | `100.00` |
| **Size (KB)** | `4.94` | `5.07` |
| **Size (MB)** | `0.004827` | `0.004949` |
| **Max Abs Output Diff** | `0.000000` | `0.099195` |

## Key Takeaways

* **Why INT8 is slightly larger here (`5.07 KB` vs. `4.94 KB`):** This tiny model has about 611 parameters (~2.4 KB of raw FP32 weights). Quantization metadata and tensor wrapper overhead outweigh the small weight savings on tiny models, whereas larger models show clear size reductions.
* **Accuracy and numerical difference:** Both models reached `100.00%` accuracy on the synthetic test split, with a max output difference of `0.099195`.
* **Safe fallbacks:** Checking `torchao` first (with a legacy fallback) and wrapping ONNX export in `try/except` keeps the scripts from crashing when optional packages or stream handlers vary.
