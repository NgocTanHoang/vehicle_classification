"""Export EfficientNet-B0 to ONNX, verify numerical parity, and benchmark on CPU."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

# Import torch FIRST on Windows to avoid OpenMP/DLL conflicts
import torch
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, PROJECT_ROOT
from src.data.augmentation import get_eval_transforms
from src.models.efficientnet import build_efficientnet_b0


def _load_pytorch_efficientnet(ckpt_path: Path) -> torch.nn.Module:
    model = build_efficientnet_b0(num_classes=len(CLASS_NAMES), pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_efficientnet_onnx(
    ckpt_path: Path = MODELS_DIR / "efficientnet_b0" / "best_model.pth",
    onnx_path: Path = MODELS_DIR / "efficientnet_b0" / "model.onnx",
    img_size: int = IMG_SIZE,
    opset_version: int = 17,
) -> tuple[torch.nn.Module, Path]:
    """Export EfficientNet-B0 checkpoint to ONNX and validate with onnx.checker."""
    model = _load_pytorch_efficientnet(ckpt_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"ONNX export & onnx.checker.check_model() PASSED: {onnx_path}")
    return model, onnx_path


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def verify_numerical_parity(
    pt_model: torch.nn.Module,
    onnx_path: Path,
    sample_dir: Path = PROJECT_ROOT / "app" / "sample_images",
    img_size: int = IMG_SIZE,
) -> dict[str, Any]:
    """Compare PyTorch FP32 and ONNX Runtime CPU outputs on sample images."""
    eval_tf = get_eval_transforms(img_size)
    image_paths = sorted(
        f
        for f in sample_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No sample images found in {sample_dir}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    top1_matches = 0

    with torch.no_grad():
        for fp in image_paths:
            with Image.open(fp) as img:
                tensor = eval_tf(img.convert("RGB")).unsqueeze(0)
            pt_logits = pt_model(tensor).cpu().numpy()
            ort_logits = sess.run(None, {input_name: tensor.numpy()})[0]

            pt_probs = _softmax_np(pt_logits)
            ort_probs = _softmax_np(ort_logits)

            max_logit_diff = max(
                max_logit_diff, float(np.max(np.abs(pt_logits - ort_logits)))
            )
            max_prob_diff = max(
                max_prob_diff, float(np.max(np.abs(pt_probs - ort_probs)))
            )
            if int(np.argmax(pt_logits, axis=1)[0]) == int(
                np.argmax(ort_logits, axis=1)[0]
            ):
                top1_matches += 1

    n = len(image_paths)
    return {
        "num_samples": n,
        "max_abs_diff_logits": float(f"{max_logit_diff:.6e}"),
        "max_abs_diff_probs": float(f"{max_prob_diff:.6e}"),
        "top1_matches": top1_matches,
        "top1_match_rate": round(top1_matches / n, 4),
    }


def _benchmark_ort_session(
    onnx_path: Path,
    dummy_np: np.ndarray,
    warmup: int,
    runs: int,
) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy_np})
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = sess.run(None, {input_name: dummy_np})
    elapsed = time.perf_counter() - t0
    return (elapsed / runs) * 1000.0


def benchmark_cpu(
    pt_model: torch.nn.Module,
    onnx_path: Path,
    warmup: int = 10,
    runs: int = 100,
    img_size: int = IMG_SIZE,
) -> dict[str, Any]:
    """Benchmark batch-size=1 CPU latency for PyTorch FP32 and ONNX Runtime FP32."""
    dummy_t = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    dummy_np = dummy_t.numpy()

    with torch.no_grad():
        for _ in range(warmup):
            _ = pt_model(dummy_t)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = pt_model(dummy_t)
        pt_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    ort_ms = _benchmark_ort_session(onnx_path, dummy_np, warmup=warmup, runs=runs)
    return {
        "warmup": warmup,
        "runs": runs,
        "pytorch_fp32_ms": round(pt_ms, 2),
        "onnx_fp32_ms": round(ort_ms, 2),
        "speedup_vs_pytorch": round(pt_ms / max(ort_ms, 1e-6), 2),
    }


def try_quantize_int8(
    onnx_path: Path,
    int8_path: Path,
    pt_model: torch.nn.Module,
    sample_dir: Path,
    ort_fp32_ms: float,
    warmup: int = 10,
    runs: int = 100,
    img_size: int = IMG_SIZE,
) -> dict[str, Any]:
    """Attempt dynamic INT8 quantization; keep only if valid, accurate, and faster."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        parity = verify_numerical_parity(pt_model, int8_path, sample_dir, img_size)
        dummy_np = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
        int8_ms = _benchmark_ort_session(int8_path, dummy_np, warmup=warmup, runs=runs)
        size_mb = round(int8_path.stat().st_size / (1024**2), 2)

        if parity["top1_match_rate"] < 1.0 or int8_ms >= ort_fp32_ms:
            int8_path.unlink(missing_ok=True)
            return {
                "kept": False,
                "reason": (
                    f"top1_match_rate={parity['top1_match_rate']}, "
                    f"int8_ms={int8_ms:.2f} vs fp32_ms={ort_fp32_ms:.2f}"
                ),
                "size_mb": size_mb,
                "int8_ms": round(int8_ms, 2),
                **parity,
            }
        return {
            "kept": True,
            "path": str(int8_path),
            "size_mb": size_mb,
            "int8_ms": round(int8_ms, 2),
            **parity,
        }
    except Exception as exc:
        int8_path.unlink(missing_ok=True)
        return {"kept": False, "reason": f"Quantization failed: {exc}"}


def main() -> None:
    eff_dir = MODELS_DIR / "efficientnet_b0"
    ckpt_path = eff_dir / "best_model.pth"
    onnx_path = eff_dir / "model.onnx"
    int8_path = eff_dir / "model_int8.onnx"
    sample_dir = PROJECT_ROOT / "app" / "sample_images"
    bench_path = eff_dir / "onnx_benchmark.json"

    pt_model, _ = export_efficientnet_onnx(ckpt_path=ckpt_path, onnx_path=onnx_path)
    parity = verify_numerical_parity(pt_model, onnx_path, sample_dir=sample_dir)
    bench = benchmark_cpu(pt_model, onnx_path, warmup=10, runs=100)
    int8_info = try_quantize_int8(
        onnx_path=onnx_path,
        int8_path=int8_path,
        pt_model=pt_model,
        sample_dir=sample_dir,
        ort_fp32_ms=bench["onnx_fp32_ms"],
        warmup=10,
        runs=100,
    )

    report = {
        "model": "efficientnet_b0",
        "opset_version": 17,
        "input_shape": [1, 3, IMG_SIZE, IMG_SIZE],
        "onnx_checker_passed": True,
        "sizes_mb": {
            "pytorch_fp32": round(ckpt_path.stat().st_size / (1024**2), 2),
            "onnx_fp32": round(onnx_path.stat().st_size / (1024**2), 2),
        },
        "numerical_verification": parity,
        "cpu_benchmark": bench,
        "int8_quantization": int8_info,
    }
    bench_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== ONNX EXPORT & BENCHMARK SUMMARY ===")
    print(f"PyTorch FP32 : {report['sizes_mb']['pytorch_fp32']:.2f} MB | {bench['pytorch_fp32_ms']:.2f} ms/img")
    print(f"ONNX FP32    : {report['sizes_mb']['onnx_fp32']:.2f} MB | {bench['onnx_fp32_ms']:.2f} ms/img (speedup {bench['speedup_vs_pytorch']:.2f}x)")
    print(f"Parity       : max_abs_diff_logits={parity['max_abs_diff_logits']:.2e}, max_abs_diff_probs={parity['max_abs_diff_probs']:.2e}, top1_match={parity['top1_matches']}/{parity['num_samples']}")
    print(f"INT8 attempt : kept={int8_info.get('kept')} ({int8_info.get('reason', 'OK')})")
    print(f"Saved report : {bench_path}")


if __name__ == "__main__":
    main()
