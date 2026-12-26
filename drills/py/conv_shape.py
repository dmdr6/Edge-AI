import torch
import torch.nn as nn

def main() -> None:
    # 1. Build a 3x3 stem conv (bias=True by default) and synthetic input
    conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
    x = torch.randn(1, 3, 16, 16)

    # 2. Inference-only forward pass (no autograd graph or saved activations)
    with torch.no_grad():
        y = conv(x)

    # 3. Verify weight geometry, parameter count, and closed-form accounting
    total_params = sum(p.numel() for p in conv.parameters())
    manual_params = 8 * (3 * 3 * 3) + 8
    print(f"in={tuple(x.shape)} out={tuple(y.shape)} weight={tuple(conv.weight.shape)}")
    print(f"params={total_params} manual={manual_params}")

if __name__ == "__main__":
    main()
