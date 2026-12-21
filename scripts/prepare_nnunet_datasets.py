#!/usr/bin/env python
"""Convert project datasets to nnU-Net v2 raw format and write fixed CV splits."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

from wavelet_moe.data.datasets import (
    CAMUS_VIEW_PHASE_ORDER,
    _collect_camus_samples,
    _read_camus_2d,
    _tn3k_pair_folders,
    load_bus_uclm_dataset,
    load_dataset,
    load_udiat_dataset,
)
from wavelet_moe.data.groups import extract_group_ids, validate_groups


DATASETS = {
    "BUSI": (501, "BUSI", "datasets/Dataset_BUSI_with_GT"),
    "BUS-UCLM": (502, "BUSUCLM", "datasets/BUS-UCLM"),
    "UDIAT": (503, "UDIAT", "datasets/UDIAT_Dataset_B"),
    "TN3K": (504, "TN3K", "datasets/tn3k"),
    "CAMUS": (505, "CAMUS", "datasets/CAMUS"),
}


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    if not value:
        raise ValueError("Cannot make an nnU-Net case id from an empty filename.")
    return value


def _read_gray(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _write_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(array)):
        raise OSError(f"Could not write {path}")


def _binary_mask(paths, threshold: int = 0) -> np.ndarray:
    merged = None
    for path in np.atleast_1d(paths):
        current = _read_gray(str(path)) > threshold
        merged = current if merged is None else merged | current
    if merged is None:
        raise ValueError("A case has no masks.")
    return merged.astype(np.uint8)


def _case_id(dataset: str, index: int, source: str | Path, suffix: str = "") -> str:
    stem = Path(source).name
    if stem.lower().endswith(".nii.gz"):
        stem = stem[:-7]
    else:
        stem = Path(stem).stem
    tail = f"_{_slug(suffix)}" if suffix else ""
    return f"{_slug(dataset)}_{index:04d}_{_slug(stem)}{tail}"


def _balanced_group_folds(
    case_ids: list[str], groups: list[str], seed: int
) -> list[dict]:
    if len(case_ids) != len(groups):
        raise ValueError("case_ids and groups must have equal length.")
    unique = sorted(set(groups))
    if len(unique) < 5:
        raise ValueError(
            f"Five-fold CV requires at least five groups, got {len(unique)}."
        )

    rng = np.random.default_rng(seed)
    tie_order = {group: float(rng.random()) for group in unique}
    counts = {group: groups.count(group) for group in unique}
    ordered = sorted(unique, key=lambda group: (-counts[group], tie_order[group]))
    fold_groups: list[list[str]] = [[] for _ in range(5)]
    fold_sizes = [0] * 5
    for group in ordered:
        target = min(range(5), key=lambda fold: (fold_sizes[fold], fold))
        fold_groups[target].append(group)
        fold_sizes[target] += counts[group]

    all_cases = set(case_ids)
    folds = []
    for validation_groups in fold_groups:
        validation_set = set(validation_groups)
        val = sorted(
            case for case, group in zip(case_ids, groups) if group in validation_set
        )
        train = sorted(all_cases.difference(val))
        folds.append({"train": train, "val": val})
    return folds


def _write_case(
    output: Path,
    case_id: str,
    image: np.ndarray,
    mask: np.ndarray,
    split: str = "Tr",
    image_size: int | None = None,
) -> None:
    if image.ndim != 2 or mask.ndim != 2 or image.shape != mask.shape:
        raise ValueError(
            f"{case_id}: expected matching 2D image/mask, got {image.shape}/{mask.shape}."
        )
    if image_size is not None:
        size = int(image_size)
        if size < 1:
            raise ValueError(f"image_size must be positive, got {size}.")
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    _write_png(output / f"images{split}" / f"{case_id}_0000.png", image)
    _write_png(output / f"labels{split}" / f"{case_id}.png", mask)


def _convert_binary(
    dataset: str,
    root: Path,
    output: Path,
    group_regex: str | None,
    image_size: int | None = None,
):
    if dataset == "BUSI":
        images, masks = load_dataset(str(root))
        masks = np.asarray(
            [
                [
                    str(path)
                    for path in sorted(
                        Path(str(image)).parent.glob(
                            f"{Path(str(image)).stem}_mask*.png"
                        )
                    )
                ]
                for image in images
            ],
            dtype=object,
        )
    elif dataset == "BUS-UCLM":
        if not group_regex:
            raise ValueError(
                "BUS-UCLM requires --group-regex identifying its patients."
            )
        images, masks = load_bus_uclm_dataset(str(root), filter_empty=False)
    elif dataset == "UDIAT":
        images, masks = load_udiat_dataset(str(root), filter_empty=True)
    else:
        raise ValueError(dataset)

    order = np.argsort(images.astype(str))
    images, masks = images[order], masks[order]
    if not len(images):
        raise ValueError(f"No paired {dataset} cases found under {root}.")

    if dataset == "BUS-UCLM":
        groups_array = extract_group_ids(images, group_regex)
        validate_groups(groups_array, dataset=dataset)
        groups = list(map(str, groups_array))
    else:
        groups = [Path(str(path)).stem for path in images]

    cases, manifest = [], []
    for index, (image_path, mask_paths, group) in enumerate(zip(images, masks, groups)):
        case = _case_id(dataset, index, str(image_path))
        image = _read_gray(str(image_path))
        mask = _binary_mask(mask_paths)
        _write_case(output, case, image, mask, image_size=image_size)
        cases.append(case)
        manifest.append(
            {
                "case_id": case,
                "image": str(Path(str(image_path)).resolve()),
                "masks": [
                    str(Path(str(path)).resolve()) for path in np.atleast_1d(mask_paths)
                ],
                "group": group,
                "split": "trainval",
            }
        )
    return cases, groups, manifest, {"background": 0, "lesion": 1}


def _convert_tn3k(
    root: Path, output: Path, threshold: int, image_size: int | None = None
):
    train_images, train_masks = _tn3k_pair_folders(
        str(root / "trainval-image"), str(root / "trainval-mask")
    )
    test_images, test_masks = _tn3k_pair_folders(
        str(root / "test-image"), str(root / "test-mask")
    )
    if not len(train_images) or not len(test_images):
        raise ValueError(f"TN3K trainval/test pairs not found under {root}.")

    cases, manifest = [], []
    for split, images, masks in (
        ("Tr", train_images, train_masks),
        ("Ts", test_images, test_masks),
    ):
        for index, (image_path, mask_path) in enumerate(zip(images, masks)):
            suffix = "trainval" if split == "Tr" else "test"
            case = _case_id("tn3k", index, str(image_path), suffix)
            _write_case(
                output,
                case,
                _read_gray(str(image_path)),
                _binary_mask([mask_path], threshold),
                split,
                image_size,
            )
            if split == "Tr":
                cases.append(case)
            manifest.append(
                {
                    "case_id": case,
                    "image": str(Path(str(image_path)).resolve()),
                    "masks": [str(Path(str(mask_path)).resolve())],
                    "group": Path(str(image_path)).stem,
                    "split": "trainval" if split == "Tr" else "test",
                }
            )

    folds = []
    for fold in range(5):
        path = root / f"tn3k-trainval-fold{fold}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing official TN3K split: {path}")
        with path.open(encoding="utf-8") as handle:
            indices = json.load(handle)
        train = [cases[int(index)] for index in indices["train"]]
        val = [cases[int(index)] for index in indices["val"]]
        if set(train) & set(val) or set(train) | set(val) != set(cases):
            raise ValueError(f"Invalid TN3K partition in {path}.")
        folds.append({"train": train, "val": val})
    return cases, folds, manifest, {"background": 0, "thyroid_nodule": 1}


def _camus_image(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    low, high = float(array.min()), float(array.max())
    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)
    return np.rint((array - low) * (255.0 / (high - low))).astype(np.uint8)


def _convert_camus(root: Path, output: Path, image_size: int | None = None):
    patients = _collect_camus_samples(str(root), require_complete_views=True)
    cases, groups, manifest = [], [], []
    index = 0
    for patient in sorted(patients):
        for view, phase in CAMUS_VIEW_PHASE_ORDER:
            image_path, mask_path = patients[patient][(view, phase)]
            case = _case_id("camus", index, image_path, f"{view}_{phase}")
            image = _camus_image(_read_camus_2d(image_path))
            mask = np.asarray(_read_camus_2d(mask_path), dtype=np.uint8)
            if mask.min() < 0 or mask.max() > 3:
                raise ValueError(f"CAMUS labels outside [0, 3]: {mask_path}")
            _write_case(output, case, image, mask, image_size=image_size)
            cases.append(case)
            groups.append(patient)
            manifest.append(
                {
                    "case_id": case,
                    "image": str(Path(image_path).resolve()),
                    "masks": [str(Path(mask_path).resolve())],
                    "group": patient,
                    "split": "trainval",
                }
            )
            index += 1
    return (
        cases,
        groups,
        manifest,
        {
            "background": 0,
            "left_ventricle": 1,
            "myocardium": 2,
            "left_atrium": 3,
        },
    )


def convert(args: argparse.Namespace) -> Path:
    dataset = args.dataset.upper().replace("_", "-")
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset {args.dataset!r}.")
    default_id, nnunet_name, default_root = DATASETS[dataset]
    dataset_id = args.dataset_id or default_id
    root = Path(args.source_root or default_root).resolve()
    raw_value = args.nnunet_raw or os.environ.get("nnUNet_raw")
    if not raw_value:
        raise ValueError("Set nnUNet_raw or pass --nnunet-raw.")
    raw_root = Path(raw_value)
    output = raw_root.resolve() / f"Dataset{dataset_id:03d}_{nnunet_name}"
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    if dataset in {"BUSI", "BUS-UCLM", "UDIAT"}:
        cases, groups, manifest, labels = _convert_binary(
            dataset, root, output, args.group_regex, args.image_size
        )
        folds = _balanced_group_folds(cases, groups, args.seed)
    elif dataset == "TN3K":
        cases, folds, manifest, labels = _convert_tn3k(
            root, output, args.mask_threshold, args.image_size
        )
    else:
        cases, groups, manifest, labels = _convert_camus(root, output, args.image_size)
        folds = _balanced_group_folds(cases, groups, args.seed)

    generate_dataset_json(
        str(output),
        channel_names={0: "grayscale"},
        labels=labels,
        num_training_cases=len(cases),
        file_ending=".png",
        dataset_name=nnunet_name,
        overwrite_image_reader_writer="NaturalImage2DIO",
        license="See the source dataset license.",
        converted_by="MoE-XUNet",
    )
    with (output / "splits_final.json").open("w", encoding="utf-8") as handle:
        json.dump(folds, handle, indent=2)
    with (output / "conversion_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Converted {dataset}: {len(cases)} training cases -> {output}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--dataset-id", type=int)
    parser.add_argument("--source-root")
    parser.add_argument("--nnunet-raw")
    parser.add_argument("--group-regex", help="Required patient-id regex for BUS-UCLM.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Resize converted images and labels to a square size before nnU-Net preprocessing.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    convert(parse_args())
