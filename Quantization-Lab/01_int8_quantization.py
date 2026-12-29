import copy
import importlib.util
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 1. Setup, Seed, and Tiny Synthetic Data on CPU
torch.manual_seed(42)
device = torch.device("cpu")

x_train = torch.randn(600, 16, device=device)
y_train = torch.randint(0, 3, (600,), device=device)
for c in range(3):
    x_train[y_train == c, c] += 4.0

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)

# 2. Tiny Model and Quick CPU Training
model = nn.Sequential(
    nn.Linear(16, 32),
    nn.ReLU(),
    nn.Linear(32, 3),
).to(device)

model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

for _ in range(10):
    for xb, yb in train_loader:
        if xb.numel() == 0:
            continue
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

# 3. Switch to .eval() and Apply INT8 Quantization (with Fallbacks)
model.eval()
quantized_model = copy.deepcopy(model).eval()
quant_status = "Fallback FP32 (no quantization backend available)"

# Preferred path: modern 'torchao' dynamic INT8 quantization.
if importlib.util.find_spec("torchao") is not None:
    try:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

        quantize_(quantized_model, Int8DynamicActivationInt8WeightConfig())
        quantized_model.eval()
        quant_status = "INT8 Dynamic (torchao quantize_)"
    except Exception as exc:
        quant_status = f"Fallback FP32 (torchao error: {type(exc).__name__})"

# Secondary fallback: 'torch.ao.quantization.quantize_dynamic' if CPU engine exists.
if not quant_status.startswith("INT8"):
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    if engines and engines != ["none"]:
        for eng in ("fbgemm", "qnnpack"):
            if eng in engines:
                torch.backends.quantized.engine = eng
                break
        try:
            quantized_model = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(model).eval(),
                {nn.Linear},
                dtype=torch.qint8,
            ).eval()
            quant_status = f"INT8 Dynamic legacy fallback ({torch.backends.quantized.engine})"
        except Exception as exc:
            quant_status = f"Fallback FP32 (torch.ao error: {type(exc).__name__})"

# Quick sanity check on a sample batch
sample_x = torch.randn(4, 16, device=device)
with torch.no_grad():
    fp32_logits = model(sample_x)
    int8_logits = quantized_model(sample_x)
    if int8_logits.is_quantized:
        int8_logits = int8_logits.dequantize()

has_valid_outputs = bool(
    torch.isfinite(fp32_logits).all().item() and torch.isfinite(int8_logits).all().item()
)

print(f"Quantization status : {quant_status}")
print(f"Sample input shape  : {tuple(sample_x.shape)}")
print(f"FP32 output shape   : {tuple(fp32_logits.shape)}")
print(f"INT8 output shape   : {tuple(int8_logits.shape)}")
print(f"Finite outputs OK   : {has_valid_outputs}")
