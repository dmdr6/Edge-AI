import os
import tempfile
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. Setup, Seed, Small Model, and INT8 Quantization
def set_deterministic_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible synthetic data, weights, and runs."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

class TinyMLP(nn.Module):
    """Compact multi-layer perceptron for fast CPU experimentation."""

    def __init__(self, in_features: int = 32, hidden_dim: int = 64, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_synthetic_loaders(
    num_train: int = 640,
    num_test: int = 200,
    in_features: int = 32,
    num_classes: int = 4,
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader]:
    """Create small synthetic train and test DataLoaders with clear class structure."""
    def _build_split(n_samples: int, offset: float) -> TensorDataset:
        x = torch.randn(n_samples, in_features)
        y = torch.randint(0, num_classes, (n_samples,))
        # Add a class-specific signal so a tiny MLP learns above chance quickly.
        for c in range(num_classes):
            mask = y == c
            x[mask, c % in_features] += 2.0 + offset * 0.0
        return TensorDataset(x, y)

    train_ds = _build_split(num_train, offset=0.0)
    test_ds = _build_split(num_test, offset=0.0)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )

def train_tiny_model(model: nn.Module, train_loader: DataLoader, epochs: int = 8, lr: float = 1e-2) -> nn.Module:
    """Train the FP32 model briefly on CPU."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x_batch, y_batch in train_loader:
            if x_batch.numel() == 0:
                continue
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def quantize_dynamic_int8(fp32_model: nn.Module) -> Tuple[nn.Module, str]:
    """
    Apply INT8 dynamic post-training quantization to nn.Linear layers on CPU.
    Falls back safely if the local PyTorch build lacks quantization backend support.
    """
    fp32_model.eval()
    supported_engines = getattr(torch.backends.quantized, "supported_engines", [])
    if not supported_engines or supported_engines == ["none"]:
        return fp32_model, "Fallback (no quantized CPU engine available; using FP32 copy)"

    # Prefer fbgemm on x86/desktop CPUs and qnnpack on ARM/mobile CPUs if available
    for engine in ("fbgemm", "qnnpack"):
        if engine in supported_engines:
            torch.backends.quantized.engine = engine
            break

    try:
        int8_model = torch.ao.quantization.quantize_dynamic(
            fp32_model,
            {nn.Linear},
            dtype=torch.qint8,
        )
        int8_model.eval()
        return int8_model, f"INT8 Dynamic PTQ ({torch.backends.quantized.engine})"
    except (RuntimeError, NotImplementedError, ValueError) as exc:
        return fp32_model, f"Fallback ({type(exc).__name__}: {exc})"

# 2. FP32 vs. INT8 Evaluation
def measure_serialized_size_kb(model: nn.Module, suffix: str) -> float:
    """Save state_dict to a temporary file and return its size in kilobytes."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(model.state_dict(), tmp_path)
        size_bytes = os.path.getsize(tmp_path)
        return size_bytes / 1024.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
