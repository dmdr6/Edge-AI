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

# 1. Setup, Seed, and Tiny Synthetic Train + Test Data on CPU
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

