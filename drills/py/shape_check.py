import torch

def main() -> None:
    # 1. Allocate a CPU batch: (N=4 patches, C=3 channels, H=8, W=8)
    patches = torch.zeros((4, 3, 8, 8), dtype=torch.float32)

    # 2. Write a 4x4 bright corner into patch 0, channel 0 (assumed Red here)
    patches[0, 0, :4, :4] = 1.0

    # 3. Inspect layout, bounds, and sparsity before downstread ops
    nonzero_count = int(torch.count_nonzero(patches).item())
    print(f"shape={tuple(patches.shape)} dtype={patches.dtype} numel={patches.numel()}")
    print(f"min={patches.min().item():.1f} max={patches.max().item():.1f} nonzero={nonzero_count}")

if __name__ == "__main__":
    main()
