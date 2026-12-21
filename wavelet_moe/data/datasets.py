from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def load_image(path: str, size: int) -> np.ndarray:
    image = cv2.imread(path)
    image = cv2.resize(image, (size, size))
    image = image[:, :, 0]
    image = image / 255.0
    return image[np.newaxis, ...].astype(np.float32)


def load_mask(
    paths: Sequence[str],
    size: int,
    classes: Sequence[str] | None = None,
    semantic: bool = False,
    num_classes: int = 3,
    match_labels: bool = True,
) -> np.ndarray:
    classes = (
        list(classes) if classes is not None else ["normal", "benign", "malignant"]
    )
    mask = np.zeros((size, size), dtype=int)

    for path in paths:
        if match_labels:
            matched = False
            for idx, label in enumerate(classes):
                if label in path:
                    cur_mask = cv2.imread(path)
                    cur_mask = np.mean(cur_mask, axis=-1)
                    cur_mask = cv2.resize(
                        cur_mask, (size, size), interpolation=cv2.INTER_NEAREST
                    )
                    mask[cur_mask != 0] = idx if semantic else 1
                    matched = True
                    break
            if not matched and len(classes) == 1:
                # Fallback: treat as binary mask even if label not in path
                cur_mask = cv2.imread(path)
                cur_mask = np.mean(cur_mask, axis=-1)
                cur_mask = cv2.resize(
                    cur_mask, (size, size), interpolation=cv2.INTER_NEAREST
                )
                mask[cur_mask != 0] = 1
        else:
            cur_mask = cv2.imread(path)
            cur_mask = np.mean(cur_mask, axis=-1)
            cur_mask = cv2.resize(
                cur_mask, (size, size), interpolation=cv2.INTER_NEAREST
            )
            mask[cur_mask != 0] = 1

    if semantic:
        mask = np.eye(num_classes)[mask]
        mask = mask.astype(np.float32)
        mask = np.transpose(mask, (2, 0, 1))
    else:
        mask = np.expand_dims(mask, 0)
    return mask.astype(np.float32)


def load_tensor(
    image_path: str, mask_paths: Sequence[str], size: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    image, mask = load_image(image_path, size=size), load_mask(mask_paths, size=size)
    image_tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
        device=device, dtype=torch.float32
    )
    mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).to(
        device=device, dtype=torch.float32
    )
    return image_tensor, mask_tensor


def _mask_has_content(mask_path: str) -> bool:
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return False
    return np.count_nonzero(mask) > 0


def load_dataset(root_path: str) -> Tuple[np.ndarray, np.ndarray]:
    all_images = glob.glob(os.path.join(root_path, "**/*.png"), recursive=True)
    image_paths: List[str] = []
    mask_paths: List[List[str]] = []

    for path in all_images:
        if "normal" in path or "mask" in path:
            continue

        cur_mask_path = [path.replace(".png", "_mask.png")]
        alternate = path.replace(".png", "_mask_1.png")
        if os.path.exists(alternate):
            cur_mask_path.append(alternate)
        # Filter out samples with missing or empty lesion masks.
        if any(not os.path.exists(p) for p in cur_mask_path):
            continue
        if not any(_mask_has_content(p) for p in cur_mask_path):
            continue

        image_paths.append(path)
        mask_paths.append(cur_mask_path)

    return np.array(image_paths), np.array(mask_paths, dtype=object)


class BUSIDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, size=256, device="cpu"):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.device = device
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image, mask = (
            load_image(img_path, size=self.size),
            load_mask(mask_path, size=self.size),
        )

        if self.transform is not None:
            image = image.transpose(1, 2, 0)
            mask = mask.transpose(1, 2, 0)

            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

            image = image.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return image_tensor, mask_tensor


def load_bus_uclm_dataset(
    root_path: str, filter_empty: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Pair BUS-UCLM images and masks by identical stem names; optionally drop empty masks."""
    images_dir = os.path.join(root_path, "images")
    masks_dir = os.path.join(root_path, "masks")
    image_paths: List[str] = sorted(glob.glob(os.path.join(images_dir, "*.png")))

    mask_lookup = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(os.path.join(masks_dir, "*.png"))
    }
    paired_images: List[str] = []
    paired_masks: List[str] = []
    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = mask_lookup.get(stem)
        if mask_path is None:
            continue
        if filter_empty and not _mask_has_content(mask_path):
            continue
        paired_images.append(img_path)
        paired_masks.append(mask_path)

    return np.array(paired_images), np.array(paired_masks)


def _tn3k_sort_key(path: str) -> tuple[int, int, str]:
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.isdigit():
        return (0, int(stem), stem)
    return (1, 0, stem)


def _mask_has_content_threshold(mask_path: str, threshold: int = 127) -> bool:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return False
    return np.count_nonzero(mask > threshold) > 0


def _tn3k_pair_folders(image_dir: str, mask_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    image_paths = glob.glob(os.path.join(image_dir, "*.jpg"))
    image_paths += glob.glob(os.path.join(image_dir, "*.jpeg"))
    image_paths += glob.glob(os.path.join(image_dir, "*.png"))
    image_paths = sorted(image_paths, key=_tn3k_sort_key)

    paired_images: List[str] = []
    paired_masks: List[str] = []
    for image_path in image_paths:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        mask_path = None
        image_ext = os.path.splitext(image_path)[1]
        for ext in (image_ext, ".jpg", ".jpeg", ".png"):
            candidate = os.path.join(mask_dir, f"{stem}{ext}")
            if os.path.exists(candidate):
                mask_path = candidate
                break
        if mask_path is None:
            continue
        paired_images.append(image_path)
        paired_masks.append(mask_path)
    return np.array(paired_images), np.array(paired_masks)


def _filter_nonempty_masks(
    image_paths: np.ndarray,
    mask_paths: np.ndarray,
    *,
    threshold: int,
) -> Tuple[np.ndarray, np.ndarray]:
    keep = [
        idx
        for idx, mask_path in enumerate(mask_paths)
        if _mask_has_content_threshold(str(mask_path), threshold=threshold)
    ]
    return image_paths[keep], mask_paths[keep]


def load_tn3k_predefined_split(
    root_path: str,
    fold: int = 0,
    filter_empty: bool = True,
    mask_threshold: int = 127,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path
]:
    """Load TN3K using official train/val folds plus fixed test split."""
    trainval_image_dir = os.path.join(root_path, "trainval-image")
    trainval_mask_dir = os.path.join(root_path, "trainval-mask")
    test_image_dir = os.path.join(root_path, "test-image")
    test_mask_dir = os.path.join(root_path, "test-mask")

    trainval_images, trainval_masks = _tn3k_pair_folders(
        trainval_image_dir, trainval_mask_dir
    )
    test_images, test_masks = _tn3k_pair_folders(test_image_dir, test_mask_dir)

    fold_path = Path(root_path) / f"tn3k-trainval-fold{int(fold)}.json"
    with open(fold_path, "r", encoding="utf-8") as handle:
        fold_data = json.load(handle)

    train_idx = [int(x) for x in fold_data["train"]]
    val_idx = [int(x) for x in fold_data["val"]]

    X_train = np.array([trainval_images[idx] for idx in train_idx])
    y_train = np.array([trainval_masks[idx] for idx in train_idx])
    X_val = np.array([trainval_images[idx] for idx in val_idx])
    y_val = np.array([trainval_masks[idx] for idx in val_idx])
    X_test = test_images
    y_test = test_masks

    if filter_empty:
        X_train, y_train = _filter_nonempty_masks(
            X_train,
            y_train,
            threshold=int(mask_threshold),
        )
        X_val, y_val = _filter_nonempty_masks(
            X_val,
            y_val,
            threshold=int(mask_threshold),
        )
        X_test, y_test = _filter_nonempty_masks(
            X_test,
            y_test,
            threshold=int(mask_threshold),
        )

    return X_train, y_train, X_val, y_val, X_test, y_test, fold_path


def load_tn3k_mask(mask_path: str, size: int, threshold: int = 127) -> np.ndarray:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    binary = (mask > threshold).astype(np.float32)
    return np.expand_dims(binary, axis=0)


class TN3KDataset(Dataset):
    """TN3K loader matching official train/val fold + fixed test protocol."""

    def __init__(
        self,
        image_paths,
        mask_paths,
        transform=None,
        size=256,
        device="cpu",
        mask_threshold: int = 127,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.device = device
        self.size = size
        self.mask_threshold = int(mask_threshold)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = load_image(img_path, size=self.size)
        mask = load_tn3k_mask(
            str(mask_path),
            size=self.size,
            threshold=self.mask_threshold,
        )

        if self.transform is not None:
            image = image.transpose(1, 2, 0)
            mask = mask.transpose(1, 2, 0)
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            image = image.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return image_tensor, mask_tensor


def load_uclm_tensor(
    image_path: str, mask_path: str, size: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    image, mask = (
        load_image(image_path, size=size),
        load_mask([mask_path], size=size, classes=["lesion"], match_labels=False),
    )
    image_tensor = torch.tensor(image, dtype=torch.float, device=device)
    mask_tensor = torch.tensor(mask, dtype=torch.float, device=device)
    return image_tensor, mask_tensor


class BUSUCLMDataset(Dataset):
    """BUS-UCLM loader mirroring BUSI behavior (binary lesion mask)."""

    def __init__(self, image_paths, mask_paths, transform=None, size=256, device="cpu"):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.device = device
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = load_image(img_path, size=self.size)
        mask = load_mask(
            [mask_path], size=self.size, classes=["lesion"], match_labels=False
        )

        if self.transform is not None:
            image = image.transpose(1, 2, 0)
            mask = mask.transpose(1, 2, 0)
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            image = image.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return image_tensor, mask_tensor


CAMUS_VIEW_PHASE_ORDER: tuple[tuple[str, str], ...] = (
    ("2CH", "ED"),
    ("2CH", "ES"),
    ("4CH", "ED"),
    ("4CH", "ES"),
)


def _read_camus_2d(path: str) -> np.ndarray:
    import SimpleITK as sitk

    arr = sitk.GetArrayFromImage(sitk.ReadImage(path))
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0]
    raise ValueError(f"Expected 2D CAMUS frame at {path}, got shape={arr.shape}")


def load_camus_image(image_path: str, size: int) -> np.ndarray:
    image = _read_camus_2d(image_path).astype(np.float32)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    min_val = float(np.min(image))
    max_val = float(np.max(image))
    if max_val > min_val:
        image = (image - min_val) / (max_val - min_val)
    else:
        image = np.zeros_like(image, dtype=np.float32)
    return image[np.newaxis, ...].astype(np.float32)


def load_camus_mask(mask_path: str, size: int, num_classes: int = 4) -> np.ndarray:
    mask = _read_camus_2d(mask_path).astype(np.int64)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST).astype(
        np.int64
    )
    if int(mask.min()) < 0 or int(mask.max()) >= int(num_classes):
        raise ValueError(
            f"CAMUS mask labels out of range [0,{num_classes - 1}] at {mask_path}."
        )
    mask = np.eye(int(num_classes), dtype=np.float32)[mask]
    return np.transpose(mask, (2, 0, 1)).astype(np.float32)


def _camus_mask_candidate(image_path: Path) -> Path:
    path_str = str(image_path)
    if path_str.endswith(".nii.gz"):
        return Path(path_str.replace(".nii.gz", "_gt.nii.gz"))
    if path_str.endswith(".mhd"):
        return Path(path_str.replace(".mhd", "_gt.mhd"))
    raise ValueError(f"Unsupported CAMUS image suffix for {image_path}")


def _camus_view_phase_key(path: Path) -> tuple[str, str] | None:
    name_upper = path.name.upper()
    if "_GT" in name_upper or "SEQUENCE" in name_upper:
        return None
    for view, phase in CAMUS_VIEW_PHASE_ORDER:
        token = f"_{view}_{phase}"
        if token in name_upper:
            return view, phase
    return None


def _camus_patient_id(path: Path) -> str:
    match = re.search(r"(patient\d+)", path.name, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()
    parent_name = path.parent.name
    if re.fullmatch(r"patient\d+", parent_name, flags=re.IGNORECASE):
        return parent_name.lower()
    raise ValueError(f"Unable to infer CAMUS patient id from {path}")


def _collect_camus_samples(
    root_path: str,
    *,
    require_complete_views: bool,
) -> Dict[str, Dict[tuple[str, str], tuple[str, str]]]:
    root = Path(root_path)
    image_paths = sorted(root.glob("**/*.nii.gz"))
    image_paths.extend(sorted(root.glob("**/*.mhd")))

    per_patient: Dict[str, Dict[tuple[str, str], tuple[str, str]]] = {}
    for image_path in image_paths:
        key = _camus_view_phase_key(image_path)
        if key is None:
            continue
        mask_path = _camus_mask_candidate(image_path)
        if not mask_path.exists():
            continue
        patient_id = _camus_patient_id(image_path)
        patient_entries = per_patient.setdefault(patient_id, {})
        patient_entries[key] = (str(image_path), str(mask_path))

    if require_complete_views:
        required = set(CAMUS_VIEW_PHASE_ORDER)
        per_patient = {
            patient_id: entries
            for patient_id, entries in per_patient.items()
            if required.issubset(entries.keys())
        }

    if not per_patient:
        raise ValueError(
            f"No CAMUS samples found in {root_path}. Expected ED/ES 2CH/4CH image/mask pairs."
        )
    return per_patient


def _split_patients(
    patient_ids: np.ndarray,
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and 0 < test_ratio < 1):
        raise ValueError("CAMUS split ratios must be in (0,1).")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("CAMUS split ratios must sum to 1.")
    if len(patient_ids) < 3:
        raise ValueError("CAMUS patient split requires at least 3 patients.")

    shuffled = np.array(patient_ids, copy=True)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_test = n_total - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Invalid CAMUS patient split sizes (train={n_train}, val={n_val}, test={n_test})."
        )

    train_patients = np.sort(shuffled[:n_train])
    val_patients = np.sort(shuffled[n_train : n_train + n_val])
    test_patients = np.sort(shuffled[n_train + n_val :])
    return train_patients, val_patients, test_patients


def _materialize_camus_samples(
    patient_ids: Sequence[str],
    patient_samples: Dict[str, Dict[tuple[str, str], tuple[str, str]]],
) -> tuple[np.ndarray, np.ndarray]:
    images: list[str] = []
    masks: list[str] = []
    for patient_id in sorted(patient_ids):
        entries = patient_samples[str(patient_id)]
        for key in CAMUS_VIEW_PHASE_ORDER:
            image_path, mask_path = entries[key]
            images.append(image_path)
            masks.append(mask_path)
    return np.array(images), np.array(masks)


def _all_paths_exist(paths: Sequence[str]) -> bool:
    return all(os.path.exists(str(path)) for path in paths)


def load_camus_predefined_split(
    root_path: str,
    seed: int = 42,
    split_dir: str | Path = "experiments/splits/shared",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    require_complete_views: bool = True,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path
]:
    """Load CAMUS as multiclass ED/ES frames from 2CH/4CH with patient-level split."""
    patient_samples = _collect_camus_samples(
        root_path,
        require_complete_views=bool(require_complete_views),
    )
    all_patients = np.array(sorted(patient_samples.keys()))

    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / (
        f"CAMUS_seed{int(seed)}_patientsplit"
        f"{int(train_ratio * 100)}_{int(val_ratio * 100)}_{int(test_ratio * 100)}"
        "_edes2ch4ch.npz"
    )

    if split_path.exists():
        loaded = np.load(split_path, allow_pickle=True)
        keys = {
            "X_train",
            "y_train",
            "X_val",
            "y_val",
            "X_test",
            "y_test",
            "patients_train",
            "patients_val",
            "patients_test",
        }
        if keys.issubset(set(loaded.files)):
            patients_train = loaded["patients_train"]
            patients_val = loaded["patients_val"]
            patients_test = loaded["patients_test"]
            union = np.sort(
                np.concatenate([patients_train, patients_val, patients_test])
            )
            if np.array_equal(union, all_patients):
                X_train = loaded["X_train"]
                y_train = loaded["y_train"]
                X_val = loaded["X_val"]
                y_val = loaded["y_val"]
                X_test = loaded["X_test"]
                y_test = loaded["y_test"]
                if (
                    _all_paths_exist(X_train)
                    and _all_paths_exist(y_train)
                    and _all_paths_exist(X_val)
                    and _all_paths_exist(y_val)
                    and _all_paths_exist(X_test)
                    and _all_paths_exist(y_test)
                ):
                    return X_train, y_train, X_val, y_val, X_test, y_test, split_path

    patients_train, patients_val, patients_test = _split_patients(
        all_patients,
        seed=int(seed),
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
    )
    X_train, y_train = _materialize_camus_samples(patients_train, patient_samples)
    X_val, y_val = _materialize_camus_samples(patients_val, patient_samples)
    X_test, y_test = _materialize_camus_samples(patients_test, patient_samples)

    np.savez(
        split_path,
        dataset="CAMUS",
        seed=int(seed),
        patients_train=patients_train,
        patients_val=patients_val,
        patients_test=patients_test,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, split_path


class CAMUSDataset(Dataset):
    """CAMUS multiclass loader: background + LV + myocardium + left atrium."""

    def __init__(
        self,
        image_paths,
        mask_paths,
        transform=None,
        size=256,
        device="cpu",
        num_classes: int = 4,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.device = device
        self.size = size
        self.num_classes = int(num_classes)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = load_camus_image(str(img_path), size=self.size)
        mask = load_camus_mask(
            str(mask_path), size=self.size, num_classes=self.num_classes
        )

        if self.transform is not None:
            image = image.transpose(1, 2, 0)
            mask = mask.transpose(1, 2, 0)
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            image = image.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return image_tensor, mask_tensor


def load_udiat_dataset(
    root_path: str, filter_empty: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Pair UDIAT images and masks by identical stem names; optionally drop empty masks."""
    images_dir = os.path.join(root_path, "original")
    masks_dir = os.path.join(root_path, "GT")
    image_paths: List[str] = sorted(glob.glob(os.path.join(images_dir, "*.png")))

    mask_lookup = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(os.path.join(masks_dir, "*.png"))
    }
    paired_images: List[str] = []
    paired_masks: List[str] = []
    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = mask_lookup.get(stem)
        if mask_path is None:
            continue
        if filter_empty and not _mask_has_content(mask_path):
            continue
        paired_images.append(img_path)
        paired_masks.append(mask_path)

    return np.array(paired_images), np.array(paired_masks)


class UDIATDataset(Dataset):
    """UDIAT loader with binary masks, dropping empty masks by default."""

    def __init__(self, image_paths, mask_paths, transform=None, size=256, device="cpu"):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.device = device
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = load_image(img_path, size=self.size)
        mask = load_mask(
            [mask_path], size=self.size, classes=["lesion"], match_labels=False
        )

        if self.transform is not None:
            image = image.transpose(1, 2, 0)
            mask = mask.transpose(1, 2, 0)
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            image = image.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        return image_tensor, mask_tensor
