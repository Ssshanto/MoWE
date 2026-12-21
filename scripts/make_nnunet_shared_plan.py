#!/usr/bin/env python
"""Set a common nnU-Net plan and batch size for both models."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path


def _dataset_dir(root: Path, dataset_id: int) -> Path:
    matches = sorted(root.glob(f"Dataset{dataset_id:03d}_*"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one Dataset{dataset_id:03d}_* in {root}, found {matches}."
        )
    return matches[0]


def _network_fits(
    builder, plans_manager, configuration, channels, outputs, batch, device
):
    import torch

    network = builder(
        plans_manager,
        configuration,
        channels,
        outputs,
        enable_deep_supervision=True,
    ).to(device)
    optimizer = torch.optim.SGD(network.parameters(), lr=1e-2, momentum=0.99)
    try:
        torch.cuda.reset_peak_memory_stats(device)
        data = torch.randn(batch, channels, *configuration.patch_size, device=device)
        prediction = network(data)
        predictions = (
            prediction if isinstance(prediction, (tuple, list)) else [prediction]
        )
        loss = sum(item.square().mean() for item in predictions)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        return True, peak
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error).lower():
            raise
        return False, float("nan")
    finally:
        del optimizer, network
        if "data" in locals():
            del data
        if "prediction" in locals():
            del prediction
        gc.collect()
        torch.cuda.empty_cache()


def _calibrate(plans: dict, dataset_json: dict, configuration_name: str) -> int:
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.label_handling.label_handling import (
        determine_num_input_channels,
    )
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    from wavelet_moe.nnunetv2.trainer import nnUNetTrainerMoWE

    if not torch.cuda.is_available():
        raise RuntimeError("--calibrate requires an idle CUDA GPU.")
    device = torch.device("cuda", torch.cuda.current_device())
    manager = PlansManager(plans)
    configuration = manager.get_configuration(configuration_name)
    channels = determine_num_input_channels(manager, configuration, dataset_json)
    outputs = manager.get_label_manager(dataset_json).num_segmentation_heads
    maximum = int(configuration.batch_size)

    def fits(batch: int) -> bool:
        for name, builder in (
            ("nnUNet", nnUNetTrainer.build_network_architecture),
            ("nnUNet+MoWE", nnUNetTrainerMoWE.build_network_architecture),
        ):
            ok, peak = _network_fits(
                builder, manager, configuration, channels, outputs, batch, device
            )
            print(
                f"batch={batch} {name}: {'fits' if ok else 'OOM'}"
                + (f" ({peak:.2f} GiB allocated)" if ok else "")
            )
            if not ok:
                return False
        return True

    if maximum < 2 or not fits(2):
        raise RuntimeError(
            "The two arms do not both fit nnU-Net's minimum batch size 2."
        )
    low, high = 2, maximum
    while low < high:
        candidate = (low + high + 1) // 2
        if fits(candidate):
            low = candidate
        else:
            high = candidate - 1
    return low


def main(args: argparse.Namespace) -> None:
    preprocessed_env = args.nnunet_preprocessed or os.environ.get("nnUNet_preprocessed")
    raw_env = args.nnunet_raw or os.environ.get("nnUNet_raw")
    if not preprocessed_env or not raw_env:
        raise ValueError("Set nnUNet_preprocessed and nnUNet_raw, or pass both paths.")
    preprocessed = _dataset_dir(Path(preprocessed_env).resolve(), args.dataset_id)
    raw = _dataset_dir(Path(raw_env).resolve(), args.dataset_id)
    source = preprocessed / f"{args.source_plan}.json"
    destination = preprocessed / f"{args.output_plan}.json"
    with source.open(encoding="utf-8") as handle:
        plans = json.load(handle)
    with (raw / "dataset.json").open(encoding="utf-8") as handle:
        dataset_json = json.load(handle)

    configuration = plans["configurations"].get(args.configuration)
    if configuration is None:
        raise ValueError(f"Plan {source} has no {args.configuration!r} configuration.")
    architecture = configuration["architecture"]
    if not architecture["network_class_name"].endswith("PlainConvUNet"):
        raise ValueError("MoWE comparison requires the official PlainConvUNet plan.")
    strides = architecture["arch_kwargs"]["strides"]
    if strides[0] not in (1, [1, 1]) or any(
        stride not in (2, [2, 2]) for stride in strides[1:]
    ):
        raise ValueError(f"MoWE supports only isotropic 2D strides, got {strides}.")

    if args.calibrate:
        batch_size = _calibrate(plans, dataset_json, args.configuration)
    elif args.batch_size is not None:
        batch_size = args.batch_size
    else:
        raise ValueError("Pass --batch-size or --calibrate.")
    if batch_size < 2:
        raise ValueError("nnU-Net requires batch size >= 2.")
    planned_batch = int(configuration["batch_size"])
    if batch_size > planned_batch:
        raise ValueError(
            f"Shared batch {batch_size} exceeds the official planned batch {planned_batch}."
        )

    plans["plans_name"] = args.output_plan
    plans["configurations"][args.configuration]["batch_size"] = int(batch_size)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(plans, handle, indent=4)
    shutil.copy2(raw / "splits_final.json", preprocessed / "splits_final.json")
    print(f"Wrote {destination} with shared batch size {batch_size}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_id", type=int)
    parser.add_argument("--nnunet-preprocessed")
    parser.add_argument("--nnunet-raw")
    parser.add_argument("--source-plan", default="nnUNetPlans")
    parser.add_argument("--output-plan", default="nnUNetPlansMoWE")
    parser.add_argument("--configuration", default="2d")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--batch-size", type=int)
    choice.add_argument("--calibrate", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
