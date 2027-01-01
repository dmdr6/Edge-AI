from pathlib import Path
import resource
import time
import cv2
import numpy as np
import onnxruntime as ort


def preprocess_image(
    bgr_image: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    # Resize to model input dimensions (width, height) using bilinear interpolation
    target_w, target_h = target_size
    resized = cv2.resize(bgr_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Convert from OpenCV's BGR layout to RGB expected by ImageNet weights
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img_float = rgb.astype(np.float32) / 255.0

    # Broadcast per-channel mean and std across spatial dimensions for normalization
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (img_float - mean_arr) / std_arr

    # Reorder axes from HWC to CHW and add a batch dimension -> (1, 3, 224, 224)
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def softmax(logits_1d: np.ndarray) -> np.ndarray:
    # Subtract max logit first to avoid overflow when exponentiating
    shifted = logits_1d - np.max(logits_1d)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def resolve_model_path(script_dir: Path, filename: str) -> Path:
    # Check common locations across App Lab's python folder and project root
    candidates = [
        script_dir / "models" / filename,
        script_dir / filename,
        script_dir.parent / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in {[str(c) for c in candidates]}")


def benchmark_model(
    model_path: Path,
    images: list[tuple[str, np.ndarray]],
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> None:
    # Explicitly select CPUExecutionProvider for deterministic UNO Q CPU benchmarking
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Run warm-up passes so one-time session/graph setup does not skew timings
    _, sample_tensor = images[0]
    for _ in range(warmup_runs):
        session.run([output_name], {input_name: sample_tensor})

    print(f"\n=== Model: {model_path.name} ===")
    all_latencies_ms: list[float] = []

    for name, tensor in images:
        latencies_ms: list[float] = []
        last_logits = None

        # Measure pure inference time per pass using high-resolution timer
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            outputs = session.run([output_name], {input_name: tensor})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            last_logits = outputs[0][0]

        avg_ms = float(np.mean(latencies_ms))
        all_latencies_ms.extend(latencies_ms)

        # Convert final pass logits into probabilities for Top-1 inspection
        probs = softmax(last_logits)
        top1_idx = int(np.argmax(probs))
        top1_conf = float(probs[top1_idx] * 100.0)
        print(f"  {name:18s} | avg: {avg_ms:6.2f} ms | Top-1: class {top1_idx} ({top1_conf:5.1f}%)")

    # Compute overall latency, throughput (FPS), and peak memory (RSS in MB)
    overall_avg_ms = float(np.mean(all_latencies_ms))
    fps = 1000.0 / overall_avg_ms if overall_avg_ms > 0 else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print(
        f"  --> Overall avg latency: {overall_avg_ms:.2f} ms | "
        f"Throughput: {fps:.2f} FPS | Peak RSS: {rss_mb:.1f} MB"
    )


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    images_dir = script_dir / "sample_images"
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Load and preprocess all valid sample images once before timing models
    images: list[tuple[str, np.ndarray]] = []
    for img_path in sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            images.append((img_path.name, preprocess_image(bgr)))

    if not images:
        raise RuntimeError(f"No readable images found in {images_dir}")

    # Benchmark FP32 first, then static INT8 under identical inputs and run counts
    for filename in ["mobilenet_v3_small_fp32.onnx", "mobilenet_v3_small_int8.onnx"]:
        model_path = resolve_model_path(script_dir, filename)
        benchmark_model(model_path, images, warmup_runs=3, timed_runs=10)


if __name__ == "__main__":
    main()
