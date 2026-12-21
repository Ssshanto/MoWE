#!/usr/bin/env python
"""Parameter, FLOP, latency and memory profile of the U-Net models.

MoWE evaluates every expert densely and masks the results with the routing
map, so the DWT/IDWT cost grows with the number of experts.

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode``, which works
at the dispatcher level and so correctly sees the ``F.conv2d`` /
``F.conv_transpose2d`` calls made functionally inside FixedDWT/FixedIDWT. Tools
that walk ``nn.Module`` trees (thop, ptflops) miss those entirely and would
under-report MoWE.

Usage:
    python scripts/profile_models.py --models UNet MoWEUNet \
        --image-size 256 --batch-size 1 --repeats 50 --output experiments/results/profile.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train import build_model, default_config  # noqa: E402


def count_flops(model: torch.nn.Module, sample: torch.Tensor) -> float | None:
    """Forward FLOPs for one batch, or None if the counter is unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    was_training = model.training
    model.eval()
    try:
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model(sample)
        return float(counter.get_total_flops())
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"    [flops] counter failed: {type(exc).__name__}: {exc}")
        return None
    finally:
        model.train(was_training)


def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_forward(
    model: torch.nn.Module, sample: torch.Tensor, device: str, repeats: int, warmup: int
) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        _sync(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        _sync(device)
        elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / max(1, repeats)


def time_forward_backward(
    model: torch.nn.Module, sample: torch.Tensor, device: str, repeats: int, warmup: int
) -> float:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    def step():
        optimizer.zero_grad(set_to_none=True)
        out = model(sample)
        out.float().pow(2).mean().backward()
        optimizer.step()

    for _ in range(warmup):
        step()
    _sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    _sync(device)
    return 1000.0 * (time.perf_counter() - start) / max(1, repeats)


def peak_memory_mb(fn, device: str) -> float | None:
    if not str(device).startswith("cuda"):
        fn()
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0**2)


def profile_one(
    model_name: str,
    *,
    image_size: int,
    batch_size: int,
    repeats: int,
    warmup: int,
    device: str,
    experts: list[str] | None,
    wavelet: str,
    num_classes: int,
) -> dict:
    config = default_config()
    config.model = model_name
    config.device = torch.device(device)
    config.SIZE = int(image_size)
    config.num_classes = int(num_classes)
    if experts:
        config.fixed_experts = list(experts)
    config.wavelet = str(wavelet)

    model = build_model(config)
    resolved_experts = list(getattr(model, "experts", []))
    sample = torch.randn(
        batch_size, config.n_channels, image_size, image_size, device=device
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    flops = count_flops(model, sample)
    infer_mem = peak_memory_mb(
        lambda: time_forward(model, sample, device, repeats=3, warmup=1), device
    )
    fwd_ms = time_forward(model, sample, device, repeats, warmup)
    train_mem = peak_memory_mb(
        lambda: time_forward_backward(model, sample, device, repeats=3, warmup=1), device
    )
    step_ms = time_forward_backward(model, sample, device, repeats, warmup)

    record = {
        "model": model_name,
        "experts": ",".join(resolved_experts),
        "wavelet": wavelet if model_name == "FixedDWTUNet" else "",
        "image_size": image_size,
        "batch_size": batch_size,
        "device": device,
        "total_params_M": round(total_params / 1e6, 4),
        "trainable_params_M": round(trainable_params / 1e6, 4),
        "gflops_fwd": round(flops / 1e9, 4) if flops is not None else None,
        "fwd_ms": round(fwd_ms, 3),
        "train_step_ms": round(step_ms, 3),
        "fps_infer": round(batch_size * 1000.0 / fwd_ms, 2) if fwd_ms > 0 else None,
        "peak_mem_infer_MB": round(infer_mem, 1) if infer_mem is not None else None,
        "peak_mem_train_MB": round(train_mem, 1) if train_mem is not None else None,
        "torch": torch.__version__,
    }

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "UNet",
            "FixedDWTUNet",
            "MoWEUNet",
        ],
        help="Model names to profile (must exist in wavelet_moe.models)",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-classes", type=int, default=1)
    parser.add_argument("--wavelet", default="haar")
    parser.add_argument(
        "--experts",
        nargs="+",
        default=None,
        help="Expert bank for MoWE models (default: haar db2 db4)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device to profile on. CPU timings are not comparable to GPU timings.",
    )
    parser.add_argument(
        "--output", default="experiments/results/profile.csv", help="Output CSV path"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not str(args.device).startswith("cuda"):
        print(
            "[profile][WARNING] profiling on CPU. Latency and memory numbers are "
            "not representative of the RTX 3090 results and must not be reported "
            "as such; only params/FLOPs are device-independent."
        )

    records = []
    for name in args.models:
        print(f"[profile] {name} ...")
        try:
            record = profile_one(
                name,
                image_size=args.image_size,
                batch_size=args.batch_size,
                repeats=args.repeats,
                warmup=args.warmup,
                device=args.device,
                experts=args.experts,
                wavelet=args.wavelet,
                num_classes=args.num_classes,
            )
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            continue
        records.append(record)
        print(
            f"    params={record['total_params_M']}M "
            f"gflops={record['gflops_fwd']} fwd={record['fwd_ms']}ms "
            f"step={record['train_step_ms']}ms "
            f"mem_train={record['peak_mem_train_MB']}MB"
        )

    if not records:
        print("[profile] nothing profiled successfully")
        return 1

    frame = pd.DataFrame(records)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"\n[profile] wrote {len(frame)} rows -> {out_path}\n")
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
