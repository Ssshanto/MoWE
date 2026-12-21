#!/usr/bin/env python
"""Paired foreground-metric comparison of two nnU-Net summary.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def _per_case(path: Path, metric: str) -> dict[str, float]:
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    result = {}
    for case in summary["metric_per_case"]:
        values = [
            float(metrics[metric])
            for label, metrics in case["metrics"].items()
            if label not in {"0", "background"}
        ]
        finite = [value for value in values if np.isfinite(value)]
        key = Path(case["reference_file"]).name
        result[key] = float(np.mean(finite)) if finite else float("nan")
    return result


def main(args: argparse.Namespace) -> None:
    baseline = _per_case(args.baseline, args.metric)
    method = _per_case(args.method, args.metric)
    if set(baseline) != set(method):
        missing_baseline = sorted(set(method) - set(baseline))
        missing_method = sorted(set(baseline) - set(method))
        raise ValueError(
            f"Case mismatch: missing from baseline={missing_baseline[:5]}, "
            f"missing from method={missing_method[:5]}."
        )
    cases = sorted(baseline)
    base = np.asarray([baseline[case] for case in cases])
    meth = np.asarray([method[case] for case in cases])
    finite = np.isfinite(base) & np.isfinite(meth)
    base, meth = base[finite], meth[finite]
    difference = meth - base
    if not len(difference):
        raise ValueError("No finite paired metrics.")

    nonzero = difference[difference != 0]
    p_value = float(wilcoxon(nonzero).pvalue) if len(nonzero) else float("nan")
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(difference), size=(args.bootstrap, len(difference)))
    bootstrap = difference[indices].mean(axis=1)
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    print(f"paired cases: {len(difference)}")
    print(f"baseline {args.metric}: {base.mean():.6f}")
    print(f"method   {args.metric}: {meth.mean():.6f}")
    print(f"paired difference: {difference.mean():+.6f} [{low:+.6f}, {high:+.6f}]")
    print(f"Wilcoxon p: {p_value:.6g}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("--metric", choices=("Dice", "IoU"), default="Dice")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
