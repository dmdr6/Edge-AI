import copy
import importlib.util
import os
import tempfile
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)



# Section 1: Setup, Seed, Tiny Data, Training, and INT8 Quantization
torch.manual_seed(42)
device = torch.device("cpu")


def make_split(n_samples: int, num_features: int = 16, num_classes: int = 3) -> TensorDataset:
    x = torch.randn(n_samples, num_features, device=device)
    y = torch.randint(0, num_classes, (n_samples,), device=device)
    for c in range(num_classes):
        x[y == c, c] += 4.0
    return TensorDataset(x, y)


train_loader = DataLoader(make_split(600), batch_size=32, shuffle=True)
test_loader = DataLoader(make_split(180), batch_size=32, shuffle=False)

fp32_model = nn.Sequential(
    nn.Linear(16, 32),
    nn.ReLU(),
    nn.Linear(32, 3),
).to(device)

fp32_model.train()
optimizer = torch.optim.Adam(fp32_model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

for _ in range(10):
    for xb, yb in train_loader:
        if xb.numel() == 0:
            continue
        optimizer.zero_grad()
        loss = criterion(fp32_model(xb), yb)
        loss.backward()
        optimizer.step()

fp32_model.eval()
int8_model = copy.deepcopy(fp32_model).eval()
quant_status = "Fallback FP32 (no quantization backend available)"

if importlib.util.find_spec("torchao") is not None:
    try:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

        quantize_(int8_model, Int8DynamicActivationInt8WeightConfig())
        int8_model.eval()
        quant_status = "INT8 Dynamic (torchao quantize_)"
    except Exception as exc:
        quant_status = f"Fallback FP32 (torchao error: {type(exc).__name__})"
else:
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    if engines and engines != ["none"]:
        for eng in ("fbgemm", "qnnpack"):
            if eng in engines:
                torch.backends.quantized.engine = eng
                break
        try:
            int8_model = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(fp32_model).eval(),
                {nn.Linear},
                dtype=torch.qint8,
            ).eval()
            quant_status = f"INT8 Dynamic legacy fallback ({torch.backends.quantized.engine})"
        except Exception as exc:
            quant_status = f"Fallback FP32 (torch.ao error: {type(exc).__name__})"



# Section 2: Evaluate FP32 vs. INT8 (Accuracy, Size in KB/MB, Max Output Diff)
def measure_size_kb_mb(model: nn.Module) -> tuple[float, float]:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(model.state_dict(), tmp_path)
        size_kb = os.path.getsize(tmp_path) / 1024.0
        size_mb = size_kb / 1024.0
        return size_kb, size_mb
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


fp32_correct = 0
int8_correct = 0
total_samples = 0
max_abs_diff = 0.0
all_finite = True

with torch.no_grad():
    for xb, yb in test_loader:
        if xb.numel() == 0 or yb.numel() == 0:
            continue

        fp32_out = fp32_model(xb)
        int8_out = int8_model(xb)
        if int8_out.is_quantized:
            int8_out = int8_out.dequantize()

        fp32_float = fp32_out.to(torch.float32)
        int8_float = int8_out.to(torch.float32)

        batch_finite = bool(
            torch.isfinite(fp32_float).all().item() and torch.isfinite(int8_float).all().item()
        )
        all_finite = all_finite and batch_finite

        batch_diff = (fp32_float - int8_float).abs().max().item()
        if batch_diff > max_abs_diff:
            max_abs_diff = batch_diff

        fp32_correct += (fp32_float.argmax(dim=-1) == yb).sum().item()
        int8_correct += (int8_float.argmax(dim=-1) == yb).sum().item()
        total_samples += yb.shape[0]

fp32_acc = (fp32_correct / total_samples * 100.0) if total_samples > 0 else 0.0
int8_acc = (int8_correct / total_samples * 100.0) if total_samples > 0 else 0.0

fp32_kb, fp32_mb = measure_size_kb_mb(fp32_model)
int8_kb, int8_mb = measure_size_kb_mb(int8_model)


# Section 3: ONNX Export of FP32 Model & Summary Table Printout
def export_fp32_onnx(model: nn.Module, sample_input: torch.Tensor, output_path: str = "tiny_mlp_fp32.onnx") -> str:
    model.eval()
    try:
        onnx_program = torch.onnx.export(model, (sample_input,), dynamo=False)
        if onnx_program is not None and hasattr(onnx_program, "save"):
            onnx_program.save(output_path)
        elif not os.path.exists(output_path):
            torch.onnx.export(model, (sample_input,), output_path, dynamo=False)
        return output_path
    except Exception as exc:
        return f"Skipped ({type(exc).__name__}: {exc})"


sample_input = torch.randn(1, 16, device=device)
onnx_status = export_fp32_onnx(fp32_model, sample_input, output_path="tiny_mlp_fp32.onnx")

header = f"{'Metric':<24} | {'FP32':<16} | {'INT8':<16}"
divider = "-" * len(header)

print("\n=== Focused Quantization Lab Summary ===")
print(f"Quantization mode : {quant_status}")
print(f"Finite outputs OK : {all_finite}")
print(f"ONNX export       : {onnx_status}\n")
print(header)
print(divider)
print(f"{'Accuracy (%)':<24} | {fp32_acc:<16.2f} | {int8_acc:<16.2f}")
print(f"{'Size (KB)':<24} | {fp32_kb:<16.2f} | {int8_kb:<16.2f}")
print(f"{'Size (MB)':<24} | {fp32_mb:<16.6f} | {int8_mb:<16.6f}")
print(f"{'Max Abs Output Diff':<24} | {'0.000000':<16} | {max_abs_diff:<16.6f}")
print(divider)
