"""Group (patient/case) identification for leakage-free dataset splitting.

Splitting a dataset at the image level puts different images of the *same*
patient into both train and test whenever a dataset contains more than one image
per patient. BUS-UCLM is the acute case: 683 images from 38 patients, so an
image-level split is near-guaranteed to leak.

This module derives a group id per image so the split can be made at the group
level. Because the grouping depends on a dataset's file-naming convention, the
default regexes here are *assumptions* and are enforced by
:func:`validate_groups`, which raises rather than letting an implausible
grouping through silently. Use ``scripts/inspect_groups.py`` to confirm the
grouping against the real filenames before launching runs.
"""

from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np

# Per-dataset default regex, applied to the file *stem* (basename without
# extension). Must contain exactly one capture group naming the patient/case.
#
# BUS-UCLM stems look like "CHVI_017" / "SIBA_002", i.e. an alphabetic case code
# followed by an index. VERIFY with scripts/inspect_groups.py before trusting.
DEFAULT_GROUP_REGEX: dict[str, str | None] = {
    "BUSI": None,  # one image per case; multi-mask images are already merged
    "UDIAT": None,  # Dataset B is one image per patient
    "BUS-UCLM": r"^([A-Za-z]+)",
    "TN3K": None,  # official predefined split; grouping not published
    "CAMUS": None,  # already split patient-wise by load_camus_predefined_split
}

# Datasets where an image-level split is known to be unsafe, so running without
# a grouping should be an explicit, recorded decision rather than a default.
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
    """Map each image path to a group id using ``regex`` over the file stem.

    The regex must have exactly one capture group. Any path that does not match
    raises, so a partially-applicable pattern cannot silently degrade into a
    per-image grouping for the unmatched remainder.
    """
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
            f"{len(image_paths)} filenames (e.g. {preview}). Fix the pattern; a "
            f"partial match would produce a split that is grouped for some "
            f"images and not others."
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
    """Raise if a derived grouping is too coarse to support a usable split.

    A regex that collapses the dataset into a handful of buckets (e.g. matching a
    scanner/centre code instead of a patient id) would make a group-level split
    impossible to balance. Failing here is the point: it forces the naming
    convention to be checked rather than assumed.
    """
    stats = summarize_groups(groups)
    if stats["n_groups"] < int(min_groups):
        raise ValueError(
            f"Derived only {stats['n_groups']} groups for {dataset} from "
            f"{stats['n_images']} images. This is too coarse to split on -- the "
            f"regex is probably matching a centre/scanner code rather than a "
            f"patient id. Pass an explicit --group-regex, or --group-split none "
            f"to record an image-level split deliberately."
        )
    if stats["largest_group_fraction"] > float(max_largest_fraction):
        raise ValueError(
            f"Largest group holds {stats['largest_group_fraction']:.1%} of "
            f"{dataset}; a group-level split cannot hit the requested ratios. "
            f"Check the --group-regex."
        )
    return stats
