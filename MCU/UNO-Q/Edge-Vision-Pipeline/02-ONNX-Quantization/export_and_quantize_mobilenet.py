from pathlib import Path
import cv2
import numpy as np
import onnx
import torch
import torchvision.models as models
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


def preprocess_for_model(
    bgr_image: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Match Task 1 preprocessing: BGR -> RGB, resize, [0,1] float32, mean/std, NCHW"""
    target_w, target_h = target_size
    resized = cv2.resize(bgr_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img_float = rgb.astype(np.float32) / 255.0

    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (img_float - mean_arr) / std_arr

    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


class FolderCalibrationDataReader(CalibrationDataReader):
    """Feeds preprocessed sample images into quantize_static for activation calibration"""

    def __init__(self, image_dir: Path, input_name: str, target_size=(224, 224)) -> None:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted(
            p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        if not self.paths:
            raise ValueError(f"No calibration images found in {image_dir.resolve()}")

        self.input_name = input_name
        self.target_size = target_size
        self._iter = self._generator()

    def _generator(self):
        for p in self.paths:
            raw = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            tensor = preprocess_for_model(raw, target_size=self.target_size)
            yield {self.input_name: tensor}

    def get_next(self):
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = self._generator()


def inspect_onnx_model(onnx_path: Path, label: str) -> tuple[str, list]:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)

    print(f"\n=== {label}: {onnx_path.name} ({size_mb:.2f} MB) ===")
    for inp in model.graph.input:
        shape = [
            d.dim_value if d.dim_value > 0 else (d.dim_param or "dynamic")
            for d in inp.type.tensor_type.shape.dim
        ]
        dtype = inp.type.tensor_type.elem_type
        print(f"  Input : name='{inp.name}', shape={shape}, elem_type={dtype}")

    for out in model.graph.output:
        shape = [
            d.dim_value if d.dim_value > 0 else (d.dim_param or "dynamic")
            for d in out.type.tensor_type.shape.dim
        ]
        dtype = out.type.tensor_type.elem_type
        print(f"  Output: name='{out.name}', shape={shape}, elem_type={dtype}")

    first_input = model.graph.input[0]
    input_name = first_input.name
    input_shape = [
        d.dim_value if d.dim_value > 0 else 1
        for d in first_input.type.tensor_type.shape.dim
    ]
    return input_name, input_shape


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    sample_dir = work_dir / "sample_images"
    fp32_path = work_dir / "mobilenet_v3_small_fp32.onnx"
    int8_path = work_dir / "mobilenet_v3_small_int8.onnx"

    # 1. Load compact pretrained vision classifier in eval mode
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.eval()

    # 2. Export baseline FP32 ONNX model with fixed (1, 3, 224, 224) input
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_input,),
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
    )

    input_name, input_shape = inspect_onnx_model(fp32_path, "Baseline FP32 ONNX")
    target_hw = (input_shape[3], input_shape[2]) if len(input_shape) == 4 else (224, 224)

    # 3. Static INT8 quantization using calibration images
    reader = FolderCalibrationDataReader(
        image_dir=sample_dir,
        input_name=input_name,
        target_size=target_hw,
    )
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    inspect_onnx_model(int8_path, "Quantized INT8 ONNX")


if __name__ == "__main__":
    main()
