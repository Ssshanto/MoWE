"""Derive split groups from image filenames."""

from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np

# BUS-UCLM uses the leading letters as the group ID (e.g. CHVI in CHVI_017).
DEFAULT_GROUP_REGEX: dict[str, str | None] = {
    "BUSI": None,
    "UDIAT": None,
    "BUS-UCLM": r"^([A-Za-z]+)",
    "TN3K": None,
    "CAMUS": None,
}

GROUPING_REQUIRED: frozenset[str] = frozenset({"BUS-UCLM"})


def normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip().upper().replace("_", "-")
    if name in {"BUS-UCLM", "BUSUCLM", "UCLM"}:
        return "BUS-UCLM"
    if name in {"TN3K", "TN-3K"}:
        return "TN3K"
    if name in {"UDIAT", "UDIAT-B", "UDIAT-DATASET-B"}:
        return "UDIAT"
    return name


def default_group_regex(dataset: str) -> str | None:
    return DEFAULT_GROUP_REGEX.get(normalize_dataset_name(dataset))


def extract_group_ids(image_paths, regex: str) -> np.ndarray:
    """Extract one group ID per filename. Every stem must match the pattern."""
    pattern = re.compile(regex)
    if pattern.groups != 1:
        raise ValueError(
            f"Group regex must contain exactly one capture group, got "
            f"{pattern.groups} in {regex!r}"
        )

    groups: list[str] = []
    unmatched: list[str] = []
    for path in image_paths:
        stem = os.path.splitext(os.path.basename(str(path)))[0]
        match = pattern.search(stem)
        if match is None:
            unmatched.append(stem)
            continue
        groups.append(match.group(1))

    if unmatched:
        preview = ", ".join(unmatched[:5])
        raise ValueError(
            f"Group regex {regex!r} failed to match {len(unmatched)} of "
            f"{len(image_paths)} filenames (e.g. {preview}). Check --group-regex."
        )

    return np.asarray(groups, dtype=object)


def summarize_groups(groups: np.ndarray) -> dict:
    counts = Counter(map(str, groups))
    sizes = np.asarray(sorted(counts.values(), reverse=True))
    total = int(sizes.sum())
    return {
        "n_groups": int(len(counts)),
        "n_images": total,
        "largest_group_size": int(sizes[0]) if len(sizes) else 0,
        "largest_group_fraction": float(sizes[0] / total) if total else 0.0,
        "median_group_size": float(np.median(sizes)) if len(sizes) else 0.0,
        "singleton_groups": int(np.count_nonzero(sizes == 1)),
    }


def validate_groups(
    groups: np.ndarray,
    *,
    dataset: str,
    min_groups: int = 5,
    max_largest_fraction: float = 0.5,
) -> dict:
    """Check the number of groups and the fraction in the largest group."""
    stats = summarize_groups(groups)
    if stats["n_groups"] < int(min_groups):
        raise ValueError(
            f"Derived only {stats['n_groups']} groups for {dataset} from "
            f"{stats['n_images']} images. Check that --group-regex captures patient IDs."
        )
    if stats["largest_group_fraction"] > float(max_largest_fraction):
        raise ValueError(
            f"Largest group holds {stats['largest_group_fraction']:.1%} of "
            f"{dataset}. Check that --group-regex captures patient IDs."
        )
    return stats
