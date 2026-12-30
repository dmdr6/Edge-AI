from pathlib import Path
import cv2
import numpy as np


def preprocess_image(
    bgr_image: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Resize a BGR image to (width, height), convert BGR -> RGB,
    normalize to [0, 1] with mean/std scaling, and convert HWC -> CHW
    with a batch dimension: shape (1, 3, H, W), dtype float32.
    """
    target_w, target_h = target_size

    # 1. Resize image to target (width, height)
    resized = cv2.resize(bgr_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # 2. Convert color space from BGR (OpenCV default) to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # 3. Convert to float32 and scale to [0.0, 1.0]
    img_float = rgb.astype(np.float32) / 255.0

    # 4. Apply per-channel mean and std normalization (still HWC: H, W, C)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (img_float - mean_arr) / std_arr

    # 5. Transpose from HWC (H, W, C) to CHW (C, H, W), then add batch dim -> (1, C, H, W)
    chw = np.transpose(normalized, (2, 0, 1))
    tensor = np.expand_dims(chw, axis=0).astype(np.float32)

    return tensor


def run_folder_pipeline(input_dir: str, target_size: tuple[int, int] = (224, 224)) -> None:
    folder = Path(input_dir)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    image_paths = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in valid_exts
    )

    if not image_paths:
        print(f"No images found in {folder.resolve()}")
        return

    for img_path in image_paths:
        raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw is None:
            print(f"Failed to read image: {img_path.name}")
            continue

        tensor = preprocess_image(raw, target_size=target_size)

        print(
            f"{img_path.name} | raw={raw.shape} ({raw.dtype}) -> "
            f"tensor={tensor.shape} ({tensor.dtype}) | "
            f"min={tensor.min():.4f}, max={tensor.max():.4f}"
        )

if __name__ == "__main__":
    run_folder_pipeline("./sample_images", target_size=(224, 224))
