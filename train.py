from __future__ import annotations

import argparse
import fcntl
import getpass
import hashlib
import json
import os
import random
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from albumentations import Compose, Flip, RandomRotate90
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    train_test_split,
)
from torch.optim import Adam, SGD, lr_scheduler
from torchsummary import summary

from wavelet_moe import models
from wavelet_moe.models.baselines.wavelet_unet import MoWEUNet
from wavelet_moe.data.datasets import (
    BUSIDataset,
    BUSUCLMDataset,
    CAMUSDataset,
    TN3KDataset,
    UDIATDataset,
    load_bus_uclm_dataset,
    load_camus_predefined_split,
    load_dataset,
    load_tn3k_predefined_split,
    load_udiat_dataset,
)
from wavelet_moe.data.groups import (
    GROUPING_REQUIRED,
    default_group_regex,
    extract_group_ids,
    normalize_dataset_name,
    validate_groups,
)
from wavelet_moe.training.engine import train_epoch, validate_epoch
from wavelet_moe.training.losses import BCEDiceLoss, MulticlassDiceCELoss


def default_config():
    cfg = argparse.Namespace()
    cfg.model = "MoWEUNet"
    cfg.dataset = "BUSI"
    cfg.SIZE = 256
    cfg.batch_size = 28
    cpu_count = os.cpu_count() or 1
    cfg.num_workers = min(4, max(1, cpu_count - 1)) if torch.cuda.is_available() else 0
    cfg.pin_memory = torch.cuda.is_available()
    cfg.persistent_workers = cfg.num_workers > 0
    cfg.prefetch_factor = 2
    cfg.n_channels = 1
    cfg.lr = 0.0001
    cfg.min_lr = 0.00001
    cfg.epochs = 200
    cfg.early_stopping = 25
    cfg.patience = cfg.early_stopping
    cfg.seed = 42
    cfg.base_dir = ""
    cfg.root_path = os.path.join(cfg.base_dir, "datasets/Dataset_BUSI_with_GT/")
    cfg.root_path_uclm = os.path.join(cfg.base_dir, "datasets/BUS-UCLM/")
    cfg.root_path_udiat = os.path.join(cfg.base_dir, "datasets/UDIAT_Dataset_B/")
    cfg.root_path_tn3k = os.path.join(cfg.base_dir, "datasets/tn3k/")
    cfg.root_path_camus = os.path.join(cfg.base_dir, "datasets/CAMUS/")
    cfg.tn3k_fold = 0
    cfg.tn3k_mask_threshold = 127
    # Split protocol. These are recorded in the manifest and the summary CSV so
    # the reported protocol always matches what was executed.
    cfg.split_train_ratio = 0.6
    cfg.split_val_ratio = 0.2
    cfg.split_test_ratio = 0.2
    cfg.group_split = "auto"  # auto | none
    cfg.group_regex = None
    cfg.cv_folds = None  # set to enable k-fold CV instead of a single holdout
    cfg.cv_fold = 0
    cfg.cv_val_fraction = 0.15
    cfg.camus_train_ratio = 0.6
    cfg.camus_val_ratio = 0.2
    cfg.camus_test_ratio = 0.2
    cfg.camus_require_complete_views = True
    cfg.semantic = False
    cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg.classes = ["normal", "benign", "malignant"]
    cfg.labels = ["cancer"]
    cfg.num_classes = 1
    cfg.optimizer = "Adam"
    cfg.scheduler = "CosineAnnealingLR"
    cfg.weight_decay = 1e-4
    cfg.momentum = 0.9
    cfg.nesterov = False
    cfg.gate_warmup_epochs = 5
    cfg.gate_temperature = 1.0
    cfg.gate_temperature_min = 0.5
    cfg.gate_temperature_anneal = True
    cfg.mowe_router_context_enabled = True
    cfg.mowe_router_context_reduction = 8
    cfg.mowe_router_context_scale = 0.5
    cfg.gate_balance_weight = 0.005
    cfg.fixed_experts = ["haar", "db2", "db4"]
    cfg.wavelet = "haar"
    cfg.use_detail_adapter = None
    cfg.amp = torch.cuda.is_available()
    cfg.print_summary = True
    cfg.progress_mode = "auto"
    cfg.progress_updates = 8
    cfg.progress_mininterval = 5.0
    cfg.progress_leave = False
    cfg.run_tag = None
    return cfg


def _now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return os.environ.get("MOWE_GIT_COMMIT", "unknown")


def _write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _resolve_fixed_experts(config: argparse.Namespace) -> list[str]:
    config.fixed_experts = list(config.fixed_experts or ["haar", "db2", "db4"])
    return config.fixed_experts


# Bumped whenever the summary schema changes in a way that makes older rows
# non-comparable. v2 adds the executed split protocol, non-degenerate boundary
# metrics, and the empty-prediction rate.
SUMMARY_SCHEMA_VERSION = 2


def _atomic_append_summary(summary_path: Path, summary_record: dict) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = summary_path.with_suffix(summary_path.suffix + ".lock")
    lock_path.touch(exist_ok=True)
    with open(lock_path, "r+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if summary_path.exists():
            existing = pd.read_csv(summary_path)
            # Rows written before the split-protocol/per-case columns existed
            # were produced under a protocol this file no longer describes.
            # Flag them rather than letting them pool with new results.
            if "schema_version" in existing.columns:
                legacy = int(existing["schema_version"].isna().sum())
            else:
                legacy = int(len(existing))
            if legacy:
                print(
                    f"[results][WARNING] {summary_path} contains {legacy} row(s) "
                    f"from an earlier schema with no recorded split protocol. Do "
                    f"not aggregate them with new rows; filter on "
                    f"schema_version == {SUMMARY_SCHEMA_VERSION}."
                )
            for col in summary_record:
                if col not in existing.columns:
                    existing[col] = None
            updated = pd.concat(
                [existing, pd.DataFrame([summary_record])], ignore_index=True
            )
        else:
            updated = pd.DataFrame([summary_record])
        tmp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
        updated.to_csv(tmp_path, index=False)
        os.replace(tmp_path, summary_path)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _dataset_slug(dataset: str) -> str:
    return (
        dataset.strip().replace(" ", "_").replace("/", "-").replace("\\", "-").upper()
    )


def _apply_dataset_protocol(config: argparse.Namespace) -> None:
    dataset_name = str(config.dataset).lower()
    if dataset_name == "camus":
        # CAMUS multiclass labels: background, LV, myocardium, left atrium.
        config.semantic = True
        config.num_classes = 4
        config.classes = ["background", "lv", "myocardium", "left_atrium"]


def _resolve_eval_mode(config: argparse.Namespace) -> str:
    if str(config.dataset).lower() == "camus":
        return "camus_multiclass"
    return "binary_union"


def _resolve_dataset_bundle(config: argparse.Namespace):
    dataset_name = str(config.dataset).lower()
    if dataset_name in {"tn3k", "tn-3k"}:
        root_path = getattr(config, "root_path_tn3k")
        fold = int(getattr(config, "tn3k_fold", 0) or 0)
        mask_threshold = int(getattr(config, "tn3k_mask_threshold", 127) or 127)
        split_data = load_tn3k_predefined_split(
            root_path=root_path,
            fold=fold,
            filter_empty=True,
            mask_threshold=mask_threshold,
        )
        dataset_kwargs = {"mask_threshold": mask_threshold}
        return root_path, None, None, TN3KDataset, split_data, dataset_kwargs

    if dataset_name == "camus":
        root_path = getattr(config, "root_path_camus")
        split_data = load_camus_predefined_split(
            root_path=root_path,
            seed=int(config.seed),
            split_dir=Path("experiments/splits/shared"),
            train_ratio=float(getattr(config, "camus_train_ratio", 0.6)),
            val_ratio=float(getattr(config, "camus_val_ratio", 0.2)),
            test_ratio=float(getattr(config, "camus_test_ratio", 0.2)),
            require_complete_views=bool(
                getattr(config, "camus_require_complete_views", True)
            ),
        )
        dataset_kwargs = {"num_classes": int(config.num_classes)}
        return root_path, None, None, CAMUSDataset, split_data, dataset_kwargs

    registry = (
        ({"busi"}, "root_path", load_dataset, BUSIDataset),
        (
            {"bus-uclm", "bus_uclm", "uclm"},
            "root_path_uclm",
            load_bus_uclm_dataset,
            BUSUCLMDataset,
        ),
        (
            {"udiat", "udiat_b", "udiat-dataset-b"},
            "root_path_udiat",
            load_udiat_dataset,
            UDIATDataset,
        ),
    )
    for aliases, root_attr, loader, dataset_cls in registry:
        if dataset_name in aliases:
            root_path = getattr(config, root_attr)
            if dataset_name in {"bus-uclm", "bus_uclm", "uclm"}:
                image_paths, mask_paths = loader(root_path, filter_empty=False)
            else:
                image_paths, mask_paths = loader(root_path)
            return root_path, image_paths, mask_paths, dataset_cls, None, {}
    raise ValueError(f"Unsupported dataset: {config.dataset}")


def _sorted_pairs(
    image_paths: np.ndarray, mask_paths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sort samples by image path for deterministic splitting."""
    order = np.argsort(image_paths.astype(str))
    return image_paths[order], mask_paths[order]


def _paths_exist(paths: np.ndarray) -> bool:
    for path in paths:
        if not os.path.exists(str(path)):
            return False
    return True


def _masks_exist(mask_paths: np.ndarray) -> bool:
    for entry in mask_paths:
        if isinstance(entry, (list, tuple, np.ndarray)):
            for path in entry:
                if not os.path.exists(str(path)):
                    return False
            continue
        if not os.path.exists(str(entry)):
            return False
    return True


def get_or_create_shared_split(
    dataset: str,
    seed: int,
    image_paths: np.ndarray,
    mask_paths: np.ndarray,
    *,
    split_dir: Path,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    groups: np.ndarray | None = None,
    group_regex: str | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path
]:
    """Load (or create) a deterministic split file reused across all models.

    When ``groups`` is supplied, the split is made at the group (patient) level
    via :class:`GroupShuffleSplit`, so no group appears in more than one of
    train/val/test. Grouped and ungrouped splits are cached under different
    filenames so they can never be silently interchanged.
    """

    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and 0 < test_ratio < 1):
        raise ValueError("Split ratios must be in (0,1).")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.")
    if groups is not None and len(groups) != len(image_paths):
        raise ValueError(
            f"groups has length {len(groups)} but there are {len(image_paths)} images."
        )

    split_dir.mkdir(parents=True, exist_ok=True)
    slug = _dataset_slug(dataset)
    grouped_tag = _grouping_tag(groups, group_regex)
    split_path = (
        split_dir
        / f"{slug}_seed{seed}_split{int(train_ratio * 100)}_{int(val_ratio * 100)}_{int(test_ratio * 100)}{grouped_tag}.npz"
    )

    def _valid_loaded(splits: dict) -> bool:
        required = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
        if any(k not in splits for k in required):
            return False
        total = len(splits["X_train"]) + len(splits["X_val"]) + len(splits["X_test"])
        if total != len(image_paths):
            return False
        if not _paths_exist(splits["X_train"]):
            return False
        if not _paths_exist(splits["X_val"]):
            return False
        if not _paths_exist(splits["X_test"]):
            return False
        if not _masks_exist(splits["y_train"]):
            return False
        if not _masks_exist(splits["y_val"]):
            return False
        if not _masks_exist(splits["y_test"]):
            return False
        current = set(map(str, image_paths))
        if not set(map(str, splits["X_train"])).issubset(current):
            return False
        if not set(map(str, splits["X_val"])).issubset(current):
            return False
        if not set(map(str, splits["X_test"])).issubset(current):
            return False
        return True

    if split_path.exists():
        loaded = np.load(split_path, allow_pickle=True)
        splits = {k: loaded[k] for k in loaded.files}
        if _valid_loaded(splits):
            return (
                splits["X_train"],
                splits["y_train"],
                splits["X_val"],
                splits["y_val"],
                splits["X_test"],
                splits["y_test"],
                split_path,
            )
        print(f"Split file invalid or stale; regenerating: {split_path}")

    order = np.argsort(image_paths.astype(str))
    image_paths, mask_paths = image_paths[order], mask_paths[order]
    if groups is not None:
        groups = np.asarray(groups, dtype=object)[order]

    temp_ratio = 1.0 - train_ratio
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)

    if groups is None:
        X_train, X_temp, y_train, y_temp = train_test_split(
            image_paths, mask_paths, test_size=temp_ratio, random_state=seed
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1.0 - val_fraction_of_temp), random_state=seed
        )
    else:
        outer = GroupShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
        train_idx, temp_idx = next(outer.split(image_paths, groups=groups))
        inner = GroupShuffleSplit(
            n_splits=1, test_size=(1.0 - val_fraction_of_temp), random_state=seed
        )
        rel_val_idx, rel_test_idx = next(
            inner.split(image_paths[temp_idx], groups=groups[temp_idx])
        )
        val_idx = temp_idx[rel_val_idx]
        test_idx = temp_idx[rel_test_idx]

        X_train, y_train = image_paths[train_idx], mask_paths[train_idx]
        X_val, y_val = image_paths[val_idx], mask_paths[val_idx]
        X_test, y_test = image_paths[test_idx], mask_paths[test_idx]

        _assert_group_disjoint(
            {
                "train": groups[train_idx],
                "val": groups[val_idx],
                "test": groups[test_idx],
            }
        )

    np.savez(
        split_path,
        dataset=slug,
        seed=seed,
        grouped=bool(groups is not None),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, split_path


def _grouping_tag(groups: np.ndarray | None, group_regex: str | None) -> str:
    """Cache-key fragment identifying the grouping used to build a split.

    The regex must be part of the key: two different --group-regex values
    produce genuinely different partitions, and a filename that ignored the
    regex would silently reload the partition built by the previous one.
    """
    if groups is None:
        return ""
    if not group_regex:
        return "_grouped"
    digest = hashlib.sha1(str(group_regex).encode("utf-8")).hexdigest()[:8]
    return f"_grouped-{digest}"


def _assert_group_disjoint(splits: dict[str, np.ndarray]) -> None:
    """Fail loudly if any group id appears in more than one split."""
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = set(map(str, splits[a])) & set(map(str, splits[b]))
            if overlap:
                preview = ", ".join(sorted(overlap)[:5])
                raise RuntimeError(
                    f"Group leakage between {a} and {b}: {len(overlap)} shared "
                    f"group id(s) (e.g. {preview})."
                )


def get_or_create_cv_split(
    dataset: str,
    seed: int,
    image_paths: np.ndarray,
    mask_paths: np.ndarray,
    *,
    split_dir: Path,
    n_folds: int,
    fold: int,
    val_fraction: float = 0.15,
    groups: np.ndarray | None = None,
    group_regex: str | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path
]:
    """K-fold cross-validation split, for datasets too small for a single holdout.

    UDIAT has 163 images; a single 20% test split is ~33 cases, which cannot
    separate methods that differ by a point or two of Dice. Cross-validation puts
    every case in the test set exactly once across folds.

    The test partition is fold ``fold`` of ``n_folds``; the validation set is
    carved from the remaining folds (never from the test fold). When ``groups``
    is given, :class:`GroupKFold` keeps groups intact -- note that GroupKFold is
    deterministic, so ``seed`` then affects only initialisation and shuffling,
    not the fold assignment.
    """
    if not (0 <= int(fold) < int(n_folds)):
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    split_dir.mkdir(parents=True, exist_ok=True)
    slug = _dataset_slug(dataset)
    grouped_tag = _grouping_tag(groups, group_regex)
    split_path = (
        split_dir
        / f"{slug}_seed{seed}_cv{int(n_folds)}fold{int(fold)}{grouped_tag}.npz"
    )

    def _valid_loaded(splits: dict) -> bool:
        required = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
        if any(k not in splits for k in required):
            return False
        total = len(splits["X_train"]) + len(splits["X_val"]) + len(splits["X_test"])
        if total != len(image_paths):
            return False
        current = set(map(str, image_paths))
        for key in ("X_train", "X_val", "X_test"):
            if not set(map(str, splits[key])).issubset(current):
                return False
        return _paths_exist(splits["X_train"]) and _masks_exist(splits["y_train"])

    if split_path.exists():
        loaded = np.load(split_path, allow_pickle=True)
        splits = {k: loaded[k] for k in loaded.files}
        if _valid_loaded(splits):
            return (
                splits["X_train"],
                splits["y_train"],
                splits["X_val"],
                splits["y_val"],
                splits["X_test"],
                splits["y_test"],
                split_path,
            )
        print(f"CV split file invalid or stale; regenerating: {split_path}")

    order = np.argsort(image_paths.astype(str))
    image_paths, mask_paths = image_paths[order], mask_paths[order]
    if groups is not None:
        groups = np.asarray(groups, dtype=object)[order]

    if groups is None:
        splitter = KFold(n_splits=int(n_folds), shuffle=True, random_state=int(seed))
        folds = list(splitter.split(image_paths))
    else:
        splitter = GroupKFold(n_splits=int(n_folds))
        folds = list(splitter.split(image_paths, groups=groups))

    rest_idx, test_idx = folds[int(fold)]

    if groups is None:
        rel_train, rel_val = train_test_split(
            np.arange(len(rest_idx)),
            test_size=float(val_fraction),
            random_state=int(seed),
        )
    else:
        inner = GroupShuffleSplit(
            n_splits=1, test_size=float(val_fraction), random_state=int(seed)
        )
        rel_train, rel_val = next(
            inner.split(rest_idx, groups=groups[rest_idx])
        )
    train_idx = rest_idx[rel_train]
    val_idx = rest_idx[rel_val]

    if groups is not None:
        _assert_group_disjoint(
            {
                "train": groups[train_idx],
                "val": groups[val_idx],
                "test": groups[test_idx],
            }
        )

    X_train, y_train = image_paths[train_idx], mask_paths[train_idx]
    X_val, y_val = image_paths[val_idx], mask_paths[val_idx]
    X_test, y_test = image_paths[test_idx], mask_paths[test_idx]

    np.savez(
        split_path,
        dataset=slug,
        seed=seed,
        grouped=bool(groups is not None),
        n_folds=int(n_folds),
        fold=int(fold),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, split_path


def build_model(config: argparse.Namespace) -> torch.nn.Module:
    """Construct the model named by ``config.model`` (shared with profiling)."""
    adapter_flag = getattr(config, "use_detail_adapter", None)
    use_detail_adapter = True if adapter_flag is None else bool(adapter_flag)
    common = dict(
        n_channels=config.n_channels,
        n_classes=config.num_classes,
        n_layers=int(getattr(config, "n_layers", 4)),
    )
    if config.model == "MoWEUNet":
        model = models.MoWEUNet(
            **common,
            experts=list(config.fixed_experts or ["haar", "db2", "db4"]),
            use_detail_adapter=use_detail_adapter,
            use_router_context=bool(config.mowe_router_context_enabled),
            router_context_reduction=int(config.mowe_router_context_reduction),
            router_context_scale=float(config.mowe_router_context_scale),
            gate_balance_weight=float(config.gate_balance_weight),
        )
    elif config.model == "FixedDWTUNet":
        model = models.FixedDWTUNet(
            **common,
            wavelet=str(config.wavelet),
            use_detail_adapter=use_detail_adapter,
        )
    else:
        model = models.UNet(**common)

    return model.to(config.device)


def add_split_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register split-protocol flags."""
    group = parser.add_argument_group("split protocol")
    group.add_argument(
        "--split-train-ratio",
        type=float,
        default=None,
        help="Train fraction for the holdout split (default 0.6)",
    )
    group.add_argument(
        "--split-val-ratio",
        type=float,
        default=None,
        help="Validation fraction for the holdout split (default 0.2)",
    )
    group.add_argument(
        "--split-test-ratio",
        type=float,
        default=None,
        help="Test fraction for the holdout split (default 0.2)",
    )
    group.add_argument(
        "--group-split",
        choices=("auto", "none"),
        default=None,
        help=(
            "'auto' splits at the patient/case level where a grouping is known "
            "(required for BUS-UCLM); 'none' forces an image-level split"
        ),
    )
    group.add_argument(
        "--group-regex",
        type=str,
        default=None,
        help=(
            "Regex with one capture group, applied to the filename stem, that "
            "yields the patient/case id. Overrides the per-dataset default."
        ),
    )
    group.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Enable k-fold cross-validation with this many folds (e.g. 5 for UDIAT)",
    )
    group.add_argument(
        "--cv-fold",
        type=int,
        default=None,
        help="Which fold is the test partition (0-indexed)",
    )
    group.add_argument(
        "--cv-val-fraction",
        type=float,
        default=None,
        help="Fraction of the non-test folds held out for validation (default 0.15)",
    )
    return parser


def _resolve_groups(
    config: argparse.Namespace, image_paths: np.ndarray
) -> tuple[np.ndarray | None, dict]:
    """Derive patient/case group ids according to the configured policy.

    Returns ``(groups, info)``. ``groups`` is None for an image-level split.
    ``info`` is recorded in the manifest so the executed protocol is auditable.
    """
    policy = str(getattr(config, "group_split", "auto") or "auto").lower()
    dataset = normalize_dataset_name(config.dataset)
    explicit_regex = getattr(config, "group_regex", None)

    if policy == "none" and not explicit_regex:
        if dataset in GROUPING_REQUIRED:
            print(
                f"[split][WARNING] {dataset} contains multiple images per patient "
                f"but --group-split none was requested. The test set will share "
                f"patients with train; results are not comparable to a "
                f"patient-level protocol."
            )
        return None, {"group_split": "none", "group_regex": None, "n_groups": None}

    regex = explicit_regex or default_group_regex(dataset)
    if regex is None:
        if dataset in GROUPING_REQUIRED:
            raise ValueError(
                f"{dataset} requires patient-level splitting but no group regex is "
                f"configured. Pass --group-regex, or --group-split none to record "
                f"an image-level split deliberately."
            )
        return None, {
            "group_split": "image_level",
            "group_regex": None,
            "n_groups": None,
        }

    groups = extract_group_ids(image_paths, regex)
    stats = validate_groups(groups, dataset=dataset)
    print(
        f"[split] {dataset}: grouping by {regex!r} -> {stats['n_groups']} groups "
        f"over {stats['n_images']} images "
        f"(largest {stats['largest_group_fraction']:.1%}, "
        f"median size {stats['median_group_size']:.1f})"
    )
    info = {"group_split": "grouped", "group_regex": regex}
    info.update(stats)
    return groups, info


def resolve_split(
    config: argparse.Namespace,
    image_paths: np.ndarray,
    mask_paths: np.ndarray,
    *,
    split_dir: Path,
):
    """Build the train/val/test split and a record of the protocol used."""
    groups, group_info = _resolve_groups(config, image_paths)
    cv_folds = getattr(config, "cv_folds", None)

    if cv_folds:
        result = get_or_create_cv_split(
            dataset=config.dataset,
            seed=int(config.seed),
            image_paths=image_paths,
            mask_paths=mask_paths,
            split_dir=split_dir,
            n_folds=int(cv_folds),
            fold=int(getattr(config, "cv_fold", 0) or 0),
            val_fraction=float(getattr(config, "cv_val_fraction", 0.15)),
            groups=groups,
            group_regex=group_info.get("group_regex"),
        )
        protocol = {
            "split_protocol": f"cv{int(cv_folds)}",
            "cv_folds": int(cv_folds),
            "cv_fold": int(getattr(config, "cv_fold", 0) or 0),
            "train_ratio": None,
            "val_ratio": None,
            "test_ratio": None,
        }
    else:
        result = get_or_create_shared_split(
            dataset=config.dataset,
            seed=int(config.seed),
            image_paths=image_paths,
            mask_paths=mask_paths,
            split_dir=split_dir,
            train_ratio=float(getattr(config, "split_train_ratio", 0.6)),
            val_ratio=float(getattr(config, "split_val_ratio", 0.2)),
            test_ratio=float(getattr(config, "split_test_ratio", 0.2)),
            groups=groups,
            group_regex=group_info.get("group_regex"),
        )
        protocol = {
            "split_protocol": "holdout",
            "cv_folds": None,
            "cv_fold": None,
            "train_ratio": float(getattr(config, "split_train_ratio", 0.6)),
            "val_ratio": float(getattr(config, "split_val_ratio", 0.2)),
            "test_ratio": float(getattr(config, "split_test_ratio", 0.2)),
        }

    protocol.update(group_info)
    X_train, y_train, X_val, y_val, X_test, y_test, split_path = result
    protocol.update(
        {
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
        }
    )
    print(
        f"[split] protocol={protocol['split_protocol']} "
        f"n_train={protocol['n_train']} n_val={protocol['n_val']} "
        f"n_test={protocol['n_test']}"
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, split_path, protocol


def set_wavelet_moe_gate_temperature(
    model: torch.nn.Module, temperature: float
) -> None:
    """Set the MoWE router Gumbel-Softmax temperature."""

    if temperature <= 0:
        raise ValueError(f"gate_temperature must be > 0, got {temperature}.")

    dwt_layers = getattr(model, "dwt_layers", None)
    if dwt_layers is None:
        return

    for layer in dwt_layers:
        gate = getattr(layer, "gate", None)
        if gate is None:
            continue
        setattr(layer, "gate_temperature", float(temperature))


def set_wavelet_moe_force_uniform(model: torch.nn.Module, enabled: bool) -> None:
    """Force MoE to use uniform weights across experts (useful for warmup/ablations)."""

    dwt_layers = getattr(model, "dwt_layers", None)
    if dwt_layers is None:
        return

    for layer in dwt_layers:
        setattr(layer, "force_uniform", bool(enabled))


def _ramp_aux_weight(
    base_weight: float,
    epoch: int,
    warmup_epochs: int,
    total_epochs: int,
) -> float:
    base = float(base_weight)
    if base <= 0.0:
        return 0.0
    start = max(0, int(warmup_epochs))
    if epoch < start:
        return 0.0
    span = max(1, int(total_epochs) - start)
    progress = float(epoch - start + 1) / float(span)
    progress = max(0.0, min(1.0, progress))
    return base * progress


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


_WAVELET_SHARE_BASE_PALETTE = np.array(
    [
        [0.8039, 0.2314, 0.1725],
        [0.1725, 0.4706, 0.7059],
        [0.2000, 0.6275, 0.1725],
        [0.8510, 0.3725, 0.0078],
        [0.4784, 0.1804, 0.5569],
        [0.0549, 0.5216, 0.5216],
    ],
    dtype=np.float32,
)


def _set_dwt_layer_attr(
    model: torch.nn.Module,
    attr_name: str,
    value: object,
) -> list[tuple[object, object | None, bool]]:
    restore: list[tuple[object, object | None, bool]] = []
    dwt_layers = getattr(model, "dwt_layers", None)
    if dwt_layers is None:
        return restore
    for layer in dwt_layers:
        had_attr = hasattr(layer, attr_name)
        prev = getattr(layer, attr_name, None)
        restore.append((layer, prev, had_attr))
        setattr(layer, attr_name, value)
    return restore


def _restore_dwt_layer_attr(
    restore: list[tuple[object, object | None, bool]],
    attr_name: str,
) -> None:
    for layer, prev, had_attr in restore:
        if not had_attr:
            if hasattr(layer, attr_name):
                delattr(layer, attr_name)
            continue
        setattr(layer, attr_name, prev)


def main(
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    tn3k_fold: Optional[int] = None,
    tn3k_mask_threshold: Optional[int] = None,
    split_train_ratio: Optional[float] = None,
    split_val_ratio: Optional[float] = None,
    split_test_ratio: Optional[float] = None,
    group_split: Optional[str] = None,
    group_regex: Optional[str] = None,
    cv_folds: Optional[int] = None,
    cv_fold: Optional[int] = None,
    cv_val_fraction: Optional[float] = None,
    seed: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    early_stopping: Optional[int] = None,
    image_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    amp: Optional[bool] = None,
    print_summary: Optional[bool] = None,
    gate_warmup_epochs: Optional[int] = None,
    gate_temperature: Optional[float] = None,
    gate_temperature_min: Optional[float] = None,
    gate_temperature_anneal: Optional[bool] = None,
    mowe_router_context_enabled: Optional[bool] = None,
    mowe_router_context_reduction: Optional[int] = None,
    mowe_router_context_scale: Optional[float] = None,
    gate_balance_weight: Optional[float] = None,
    fixed_experts: Optional[list[str]] = None,
    wavelet: Optional[str] = None,
    use_detail_adapter: Optional[bool] = None,
    progress_mode: Optional[str] = None,
    progress_updates: Optional[int] = None,
    progress_mininterval: Optional[float] = None,
    progress_leave: Optional[bool] = None,
    run_tag: Optional[str] = None,
):
    config = default_config()
    if model_name is not None:
        config.model = model_name
    if dataset_name is not None:
        config.dataset = dataset_name
    if tn3k_fold is not None:
        config.tn3k_fold = int(tn3k_fold)
    if tn3k_mask_threshold is not None:
        config.tn3k_mask_threshold = int(tn3k_mask_threshold)
    if split_train_ratio is not None:
        config.split_train_ratio = float(split_train_ratio)
    if split_val_ratio is not None:
        config.split_val_ratio = float(split_val_ratio)
    if split_test_ratio is not None:
        config.split_test_ratio = float(split_test_ratio)
    if group_split is not None:
        config.group_split = str(group_split)
    if group_regex is not None:
        config.group_regex = str(group_regex)
    if cv_folds is not None:
        config.cv_folds = int(cv_folds)
    if cv_fold is not None:
        config.cv_fold = int(cv_fold)
    if cv_val_fraction is not None:
        config.cv_val_fraction = float(cv_val_fraction)
    if seed is not None:
        config.seed = seed
    if epochs is not None:
        config.epochs = epochs
    if batch_size is not None:
        config.batch_size = int(batch_size)
    if early_stopping is not None:
        config.early_stopping = int(early_stopping)
        config.patience = config.early_stopping
    if image_size is not None:
        config.SIZE = image_size
    if num_workers is not None:
        config.num_workers = max(0, int(num_workers))
        config.persistent_workers = config.num_workers > 0
    if amp is not None:
        config.amp = bool(amp)
    if print_summary is not None:
        config.print_summary = print_summary
    if gate_warmup_epochs is not None:
        config.gate_warmup_epochs = gate_warmup_epochs
    if gate_temperature is not None:
        config.gate_temperature = gate_temperature
    if gate_temperature_min is not None:
        config.gate_temperature_min = gate_temperature_min
    if gate_temperature_anneal is not None:
        config.gate_temperature_anneal = gate_temperature_anneal
    if mowe_router_context_enabled is not None:
        config.mowe_router_context_enabled = bool(mowe_router_context_enabled)
    if mowe_router_context_reduction is not None:
        config.mowe_router_context_reduction = int(mowe_router_context_reduction)
    if mowe_router_context_scale is not None:
        config.mowe_router_context_scale = float(mowe_router_context_scale)
    if gate_balance_weight is not None:
        config.gate_balance_weight = gate_balance_weight
    if fixed_experts is not None:
        config.fixed_experts = fixed_experts
    if wavelet is not None:
        config.wavelet = str(wavelet)
    if use_detail_adapter is not None:
        config.use_detail_adapter = use_detail_adapter
    if progress_mode is not None:
        config.progress_mode = str(progress_mode)
    if progress_updates is not None:
        config.progress_updates = max(1, int(progress_updates))
    if progress_mininterval is not None:
        config.progress_mininterval = max(0.0, float(progress_mininterval))
    if progress_leave is not None:
        config.progress_leave = bool(progress_leave)
    if run_tag is not None:
        config.run_tag = run_tag
    if not getattr(config, "run_tag", None):
        raise ValueError("run_tag is required for all training runs.")
    if config.model == "MoWEUNet":
        _resolve_fixed_experts(config)

    _apply_dataset_protocol(config)
    eval_mode = _resolve_eval_mode(config)
    set_seed(config.seed)

    if normalize_dataset_name(config.dataset) == "TN3K":
        fold_token = f"_fold{int(config.tn3k_fold)}"
    elif getattr(config, "cv_folds", None) is not None:
        fold_token = f"_cv{int(config.cv_fold)}of{int(config.cv_folds)}"
    else:
        fold_token = ""
    base_run_id = (
        f"{config.model}_{config.dataset}{fold_token}_seed{config.seed}_ep{config.epochs}"
    )
    tag = getattr(config, "run_tag", None)
    run_id = f"{base_run_id}_{tag}" if tag else base_run_id
    checkpoint_dir = Path("experiments/checkpoints") / config.model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = checkpoint_dir / f"{run_id}_best.pth"

    run_log_dir = Path("experiments/logs") / "runs" / config.model
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_log_dir / f"{run_id}.csv"

    manifest_path = Path("experiments/manifests") / f"{run_id}.json"
    manifest = {
        "run_id": run_id,
        "status": "started",
        "started_at": _now_iso(),
        "finished_at": None,
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "model": config.model,
        "dataset": config.dataset,
        "seed": int(config.seed),
        "epochs": int(config.epochs),
        "checkpoint_path": str(best_checkpoint),
        "log_path": str(log_path),
        "split_path": None,
        "config": _json_safe(dict(sorted(config.__dict__.items()))),
        "metrics": None,
    }
    _write_manifest(manifest_path, manifest)

    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "test_metrics.csv"

    print("-" * 20)
    print(f"Run ID: {run_id}")
    for key, value in sorted(config.__dict__.items()):
        print(f"{key}: {value}")
    print("-" * 20)

    # CAMUS targets are mutually exclusive classes scored with softmax+argmax, so
    # the objective must be a softmax objective too; a channel-wise sigmoid BCE
    # optimises a different problem than the one being measured.
    if eval_mode == "camus_multiclass":
        criterion = MulticlassDiceCELoss(include_background=False).to(config.device)
    else:
        criterion = BCEDiceLoss().to(config.device)
    print(f"[loss] using {type(criterion).__name__} (eval_mode={eval_mode})")
    model = build_model(config)

    # gate_balance_weight is now handled internally by MoWE models in __init__
    # but we set it here for non-MoWE models or if config overrides are needed
    if not hasattr(model, "_track_gate_balance"):
        setattr(
            model,
            "_track_gate_balance",
            bool(float(getattr(config, "gate_balance_weight", 0.0) or 0.0)),
        )
    set_wavelet_moe_gate_temperature(
        model, float(getattr(config, "gate_temperature", 1.0))
    )

    # Compute and log parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Total parameters: {total_params:,}")
    print(f"[model] Trainable parameters: {trainable_params:,}")

    if getattr(config, "print_summary", True):
        summary(model, (config.n_channels, config.SIZE, config.SIZE))

    params = (p for p in model.parameters() if p.requires_grad)
    if config.optimizer == "Adam":
        optimizer = Adam(params, lr=config.lr, weight_decay=config.weight_decay)
    elif config.optimizer == "SGD":
        optimizer = SGD(
            params,
            lr=config.lr,
            momentum=config.momentum,
            nesterov=config.nesterov,
            weight_decay=config.weight_decay,
        )
    else:
        raise NotImplementedError

    if config.scheduler == "CosineAnnealingLR":
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs, eta_min=config.min_lr
        )
    elif config.scheduler == "ReduceLROnPlateau":
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=0.1,
            patience=config.patience,
            verbose=1,
            min_lr=config.min_lr,
        )
    else:
        scheduler = None

    (
        config.root_path,
        image_paths,
        mask_paths,
        dataset_cls,
        predefined_split,
        dataset_kwargs,
    ) = _resolve_dataset_bundle(config)

    train_transform = Compose([RandomRotate90(), Flip()])

    if predefined_split is not None:
        X_train, y_train, X_val, y_val, X_test, y_test, split_path = predefined_split
        split_protocol = {
            "split_protocol": "predefined",
            "group_split": (
                "patient_level" if str(config.dataset).lower() == "camus" else "dataset_official"
            ),
            "group_regex": None,
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
        }
        if str(config.dataset).lower() in {"tn3k", "tn-3k"}:
            split_protocol["cv_fold"] = int(getattr(config, "tn3k_fold", 0) or 0)
        print(
            f"[split] protocol=predefined n_train={split_protocol['n_train']} "
            f"n_val={split_protocol['n_val']} n_test={split_protocol['n_test']}"
        )
    else:
        (
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            split_path,
            split_protocol,
        ) = resolve_split(
            config,
            image_paths,
            mask_paths,
            split_dir=Path("experiments/splits/shared"),
        )
    manifest["split_path"] = str(split_path)
    manifest["split_protocol"] = _json_safe(split_protocol)
    _write_manifest(manifest_path, manifest)

    train_dataset = dataset_cls(
        image_paths=X_train,
        mask_paths=y_train,
        size=config.SIZE,
        transform=train_transform,
        device="cpu",
        **dataset_kwargs,
    )
    val_dataset = dataset_cls(
        image_paths=X_val,
        mask_paths=y_val,
        size=config.SIZE,
        transform=None,
        device="cpu",
        **dataset_kwargs,
    )
    test_dataset = dataset_cls(
        image_paths=X_test,
        mask_paths=y_test,
        size=config.SIZE,
        transform=None,
        device="cpu",
        **dataset_kwargs,
    )

    pin_memory = bool(
        getattr(config, "pin_memory", False) and str(config.device).startswith("cuda")
    )
    num_workers = max(0, int(getattr(config, "num_workers", 0) or 0))
    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": num_workers,
        "drop_last": False,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(
            getattr(config, "persistent_workers", True)
        )
        loader_kwargs["prefetch_factor"] = int(
            getattr(config, "prefetch_factor", 2) or 2
        )
        loader_kwargs["worker_init_fn"] = _seed_worker

    train_generator = torch.Generator()
    train_generator.manual_seed(int(config.seed))
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, **loader_kwargs
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, shuffle=False, **loader_kwargs
    )

    epoch_log_columns = [
        "epoch",
        "train_lr",
        "train_loss",
        "train_iou",
        "train_dice",
        "val_loss",
        "val_iou",
        "val_dice",
    ]
    pd.DataFrame(columns=epoch_log_columns).to_csv(log_path, index=False)

    best_iou = float("-inf")
    best_dice = float("-inf")
    best_epoch = -1
    trigger = 0
    use_amp = bool(
        getattr(config, "amp", False) and str(config.device).startswith("cuda")
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    print(f"[train] AMP: {'enabled' if use_amp else 'disabled'}")
    last_val_log = None

    for epoch in range(config.epochs):
        print(f"Epoch [{epoch}/{config.epochs}]")
        warmup_epochs = int(getattr(config, "gate_warmup_epochs", 0) or 0)

        # Temperature annealing for Gumbel-Softmax gating
        # After warmup, anneal from gate_temperature to gate_temperature_min
        if getattr(config, "gate_temperature_anneal", True) and epoch >= warmup_epochs:
            temp_start = float(getattr(config, "gate_temperature", 1.0))
            temp_min = float(getattr(config, "gate_temperature_min", 0.5))
            # Linear annealing over remaining epochs after warmup
            remaining_epochs = config.epochs - warmup_epochs
            epochs_since_warmup = epoch - warmup_epochs
            if remaining_epochs > 0:
                progress = epochs_since_warmup / remaining_epochs
                current_temp = temp_start - (temp_start - temp_min) * progress
                current_temp = max(temp_min, current_temp)
            else:
                current_temp = temp_min
            set_wavelet_moe_gate_temperature(model, current_temp)
        else:
            set_wavelet_moe_gate_temperature(
                model, float(getattr(config, "gate_temperature", 1.0))
            )

        set_wavelet_moe_force_uniform(model, epoch < warmup_epochs)

        gate_balance_weight_epoch = _ramp_aux_weight(
            float(getattr(config, "gate_balance_weight", 0.0) or 0.0),
            epoch=epoch,
            warmup_epochs=warmup_epochs,
            total_epochs=int(config.epochs),
        )

        train_log = train_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            config.device,
            gate_balance_weight=gate_balance_weight_epoch,
            amp=use_amp,
            scaler=scaler,
            progress_mode=str(getattr(config, "progress_mode", "auto")),
            progress_updates=int(getattr(config, "progress_updates", 8) or 8),
            progress_mininterval=float(
                getattr(config, "progress_mininterval", 5.0) or 5.0
            ),
            progress_leave=bool(getattr(config, "progress_leave", False)),
            eval_mode=eval_mode,
        )
        restore_eval_det = []
        if isinstance(model, MoWEUNet):
            restore_eval_det = _set_dwt_layer_attr(model, "deterministic_gate", True)
        try:
            val_log = validate_epoch(
                val_loader,
                model,
                criterion,
                config.device,
                progress_mode=str(getattr(config, "progress_mode", "auto")),
                progress_updates=int(getattr(config, "progress_updates", 8) or 8),
                progress_mininterval=float(
                    getattr(config, "progress_mininterval", 5.0) or 5.0
                ),
                progress_leave=bool(getattr(config, "progress_leave", False)),
                progress_phase="val",
                eval_mode=eval_mode,
            )
        finally:
            _restore_dwt_layer_attr(restore_eval_det, "deterministic_gate")

        if scheduler is not None:
            if config.scheduler == "ReduceLROnPlateau":
                scheduler.step(val_log["loss"])
            else:
                scheduler.step()

        print(
            f"loss {train_log['loss']:.4f} - iou {train_log['iou']:.4f} - dice {train_log['dice']:.4f} "
            f"- val_loss {val_log['loss']:.4f} - val_iou {val_log['iou']:.4f} - val_dice {val_log['dice']:.4f}"
        )
        last_val_log = val_log
        epoch_record = {
            "epoch": epoch,
            "train_lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_log["loss"],
            "train_iou": train_log["iou"],
            "train_dice": train_log["dice"],
            "val_loss": val_log["loss"],
            "val_iou": val_log["iou"],
            "val_dice": val_log["dice"],
        }
        pd.DataFrame([epoch_record]).to_csv(
            log_path, mode="a", index=False, header=False
        )

        trigger += 1

        if val_log["dice"] > best_dice:
            torch.save(model.state_dict(), best_checkpoint)
            best_iou = val_log["iou"]
            best_dice = val_log["dice"]
            best_epoch = epoch
            print("=> saved best model")
            trigger = 0

        if 0 <= config.early_stopping <= trigger:
            print("=> early stopping")
            break

    if last_val_log is not None:
        print(
            f"Val Loss: {last_val_log['loss']:.4f} - Val IOU: {last_val_log['iou']:.4f} - Val Dice: {last_val_log['dice']:.4f}"
        )

    if best_checkpoint.exists():
        model.load_state_dict(torch.load(best_checkpoint, map_location=config.device))

    if hasattr(model, "reset_expert_usage"):
        model.reset_expert_usage()

    restore_test_det = []
    if isinstance(model, MoWEUNet):
        restore_test_det = _set_dwt_layer_attr(model, "deterministic_gate", True)
    per_case_records: list[dict] = []
    try:
        test_log = validate_epoch(
            test_loader,
            model,
            criterion,
            config.device,
            compute_boundary_metrics=True,
            progress_mode=str(getattr(config, "progress_mode", "auto")),
            progress_updates=int(getattr(config, "progress_updates", 8) or 8),
            progress_mininterval=float(
                getattr(config, "progress_mininterval", 5.0) or 5.0
            ),
            progress_leave=bool(getattr(config, "progress_leave", False)),
            progress_phase="test",
            eval_mode=eval_mode,
            per_case_sink=per_case_records,
        )
    finally:
        _restore_dwt_layer_attr(restore_test_det, "deterministic_gate")
    print(
        f"Test Loss: {test_log['loss']:.4f} - Test IOU: {test_log['iou']:.4f} - "
        f"Test Dice: {test_log['dice']:.4f} - Test HD95: {test_log['hd95']:.4f} - "
        f"Test ASSD: {test_log['assd']:.4f}"
    )
    print(
        f"Test HD95 (both masks non-empty): {test_log['hd95_defined']:.4f} - "
        f"Test ASSD (both non-empty): {test_log['assd_defined']:.4f} - "
        f"Empty prediction rate: {test_log['empty_pred_rate'] * 100:.2f}%"
    )
    per_case_path = _write_per_case_metrics(
        run_id=run_id,
        config=config,
        image_paths=X_test,
        records=per_case_records,
    )
    maybe_log_expert_usage(model)
    expert_usage_path = _write_expert_usage(run_id=run_id, config=config, model=model)

    summary_record = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "run_id": run_id,
        "model": config.model,
        "dataset": config.dataset,
        "seed": config.seed,
        "epochs": config.epochs,
        "image_size": config.SIZE,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_metric": "val_dice",
        "best_val_iou": best_iou,
        "best_val_dice": best_dice,
        "test_loss": test_log["loss"],
        "test_iou": test_log["iou"],
        "test_dice": test_log["dice"],
        "test_hd95": test_log["hd95"],
        "test_assd": test_log["assd"],
        # Boundary metrics restricted to cases where both masks are non-empty,
        # plus the miss rate that drives the penalised values above.
        "test_hd95_defined": test_log["hd95_defined"],
        "test_assd_defined": test_log["assd_defined"],
        "test_empty_pred_rate": test_log["empty_pred_rate"],
        # Executed split protocol, so a results row is self-describing.
        "split_protocol": split_protocol.get("split_protocol"),
        "group_split": split_protocol.get("group_split"),
        "group_regex": split_protocol.get("group_regex"),
        "n_groups": split_protocol.get("n_groups"),
        "cv_folds": split_protocol.get("cv_folds"),
        "cv_fold": split_protocol.get("cv_fold"),
        "train_ratio": split_protocol.get("train_ratio"),
        "val_ratio": split_protocol.get("val_ratio"),
        "test_ratio": split_protocol.get("test_ratio"),
        "n_train": split_protocol.get("n_train"),
        "n_val": split_protocol.get("n_val"),
        "n_test": split_protocol.get("n_test"),
        "loss": type(criterion).__name__,
        "per_case_path": str(per_case_path) if per_case_path else "",
        "expert_usage_path": str(expert_usage_path) if expert_usage_path else "",
        "git_commit": manifest.get("git_commit", "unknown"),
    }
    _atomic_append_summary(summary_path, summary_record)

    manifest["status"] = "completed"
    manifest["finished_at"] = _now_iso()
    manifest["metrics"] = {
        "best_epoch": int(best_epoch),
        "best_val_iou": float(best_iou),
        "best_val_dice": float(best_dice),
        "test_loss": float(test_log["loss"]),
        "test_iou": float(test_log["iou"]),
        "test_dice": float(test_log["dice"]),
        "test_hd95": float(test_log["hd95"]),
        "test_assd": float(test_log["assd"]),
        "test_hd95_defined": float(test_log["hd95_defined"]),
        "test_assd_defined": float(test_log["assd_defined"]),
        "test_empty_pred_rate": float(test_log["empty_pred_rate"]),
    }
    _write_manifest(manifest_path, manifest)


def _write_per_case_metrics(
    *,
    run_id: str,
    config: argparse.Namespace,
    image_paths: np.ndarray,
    records: list[dict],
) -> Path | None:
    """Write one row per test case, keyed to the image path.

    Aggregate means cannot support a paired significance test; per-case rows can.
    Rows are emitted in test-loader order, which is the order of ``image_paths``
    because the test loader is unshuffled with ``drop_last=False``.
    """
    if not records:
        return None

    out_dir = Path("experiments/results/per_case")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.csv"

    rows = []
    for record in records:
        idx = int(record.get("case_index", -1))
        row = {
            "run_id": run_id,
            "model": config.model,
            "dataset": config.dataset,
            "seed": int(config.seed),
            "case_index": idx,
        }
        if 0 <= idx < len(image_paths):
            path = image_paths[idx]
            row["image_path"] = str(path)
            row["image_stem"] = os.path.splitext(os.path.basename(str(path)))[0]
        else:
            row["image_path"] = ""
            row["image_stem"] = ""
        row.update({k: v for k, v in record.items() if k != "case_index"})
        rows.append(row)

    if len(records) != len(image_paths):
        # Happens when --max-test-steps truncates evaluation. Such a run must not
        # be pooled with a full evaluation, so make it visible rather than silent.
        print(
            f"[per_case][WARNING] wrote {len(records)} rows for {len(image_paths)} "
            f"test images; evaluation was truncated and is not comparable to a "
            f"full test pass."
        )

    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[per_case] wrote {len(rows)} rows -> {out_path}")
    return out_path


def _write_expert_usage(
    *, run_id: str, config: argparse.Namespace, model
) -> Path | None:
    """Write the per-level routing shares of a MoWE run to CSV."""
    if not isinstance(model, MoWEUNet):
        return None
    if not hasattr(model, "expert_usage_percent_per_level"):
        return None

    try:
        per_level = model.expert_usage_percent_per_level().detach().cpu().numpy()
        overall = model.expert_usage_percent().detach().cpu().numpy()
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"[expert_usage][WARNING] could not read usage: {exc}")
        return None

    experts = list(getattr(model, "experts", []))
    rows = []
    for expert_idx, name in enumerate(experts):
        rows.append(
            {
                "run_id": run_id,
                "model": config.model,
                "dataset": config.dataset,
                "seed": int(config.seed),
                "level": "overall",
                "expert_idx": expert_idx,
                "expert": name,
                "usage_fraction": float(overall[expert_idx]),
            }
        )
    for level, row in enumerate(per_level):
        for expert_idx, name in enumerate(experts):
            rows.append(
                {
                    "run_id": run_id,
                    "model": config.model,
                    "dataset": config.dataset,
                    "seed": int(config.seed),
                    "level": str(level),
                    "expert_idx": expert_idx,
                    "expert": name,
                    "usage_fraction": float(row[expert_idx]),
                }
            )

    out_path = Path("experiments/results/expert_usage.csv")
    _atomic_append_rows(out_path, rows)
    print(f"[expert_usage] appended {len(rows)} rows -> {out_path}")
    return out_path


def _atomic_append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a CSV under an exclusive lock (concurrent-run safe)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.touch(exist_ok=True)
    with open(lock_path, "r+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            frame = pd.DataFrame(rows)
            if path.exists():
                frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            frame.to_csv(tmp_path, index=False)
            os.replace(tmp_path, path)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def maybe_log_expert_usage(model):
    """Log expert usage statistics for MoE models."""
    if isinstance(model, MoWEUNet):
        label = type(model).__name__
        print(f"[expert_usage] {label} expert usage statistics:")
        print(f"  Experts: {model.experts}")
        usage = model.expert_usage_percent()
        usage_np = usage.detach().cpu().numpy()
        total = usage_np.sum()
        if total > 0:
            print("  Overall expert usage:")
            for idx, (name, val) in enumerate(zip(model.experts, usage_np)):
                print(f"    Expert {idx} ({name}): {val * 100:.2f}%")
        per_level = model.expert_usage_percent_per_level().detach().cpu().numpy()
        print("  Per-level expert usage:")
        for level, row in enumerate(per_level):
            level_str = " | ".join(
                [f"{model.experts[i]}: {row[i] * 100:.1f}%" for i in range(len(row))]
            )
            print(f"    Level {level}: {level_str}")
