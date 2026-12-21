#!/usr/bin/env python
"""Summarize test metrics or compare two models on matched cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("experiments/results")
PER_CASE_DIR = RESULTS / "per_case"
SUMMARY_CSV = RESULTS / "test_metrics.csv"

METRICS = ["dice", "iou", "hd95", "assd"]
LOWER_IS_BETTER = {"hd95", "assd"}


def load_per_case(
    per_case_dir: Path,
    models: list[str] | None = None,
    dataset: str | None = None,
    run_id_contains: str | None = None,
) -> pd.DataFrame:
    files = sorted(per_case_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No per-case CSV files in {per_case_dir}.")
    frames = []
    for path in files:
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            print(f"[warn] skipping unreadable {path.name}: {exc}")
            continue
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if models:
        data = data[data["model"].isin(models)]
    if dataset:
        data = data[data["dataset"] == dataset]
    if run_id_contains:
        data = data[data["run_id"].astype(str).str.contains(run_id_contains)]
    return data


def paired_test(a: np.ndarray, b: np.ndarray, lower_is_better: bool = False) -> dict:
    """Run a paired Wilcoxon test and compute the rank-biserial correlation.

    Positive differences favor the method, including for distance metrics.
    """
    from scipy.stats import wilcoxon

    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if lower_is_better:
        diff = -diff
    finite = np.isfinite(diff)
    diff = diff[finite]
    n = int(diff.size)
    result = {
        "n_pairs": n,
        "mean_baseline": float(np.mean(np.asarray(a, dtype=float)[finite])),
        "mean_method": float(np.mean(np.asarray(b, dtype=float)[finite])),
        "mean_diff": float(np.mean(diff)) if n else float("nan"),
        "median_diff": float(np.median(diff)) if n else float("nan"),
        "n_improved": int(np.sum(diff > 0)),
        "n_worsened": int(np.sum(diff < 0)),
        "n_tied": int(np.sum(diff == 0)),
    }

    nonzero = diff[diff != 0]
    if nonzero.size < 1:
        result.update({"p_value": float("nan"), "effect_rank_biserial": 0.0})
        return result

    stat, p = wilcoxon(nonzero, alternative="two-sided")
    ranks = np.argsort(np.argsort(np.abs(nonzero))) + 1
    pos = float(ranks[nonzero > 0].sum())
    neg = float(ranks[nonzero < 0].sum())
    total = pos + neg
    result.update(
        {
            "wilcoxon_stat": float(stat),
            "p_value": float(p),
            "effect_rank_biserial": float((pos - neg) / total) if total else 0.0,
        }
    )
    return result


def clustered_paired_test(
    frame: pd.DataFrame,
    base_col: str,
    meth_col: str,
    cluster_col: str = "seed",
    lower_is_better: bool = False,
    n_boot: int = 5000,
) -> dict:
    """Run a paired t-test on cluster means and bootstrap whole clusters.

    By default, each seed contributes one pair of means because its test
    cases share a trained model.
    """
    from scipy.stats import ttest_rel

    sign = -1.0 if lower_is_better else 1.0
    per_cluster = frame.groupby(cluster_col)[[base_col, meth_col]].mean().dropna()
    n_clusters = int(len(per_cluster))
    base_means = per_cluster[base_col].to_numpy()
    meth_means = per_cluster[meth_col].to_numpy()
    diffs = sign * (meth_means - base_means)

    out = {
        "n_clusters": n_clusters,
        "cluster_mean_diff": float(np.mean(diffs)) if n_clusters else float("nan"),
        "clusters_improved": int(np.sum(diffs > 0)),
    }

    if n_clusters >= 2 and np.std(diffs) > 0:
        stat, p = ttest_rel(meth_means, base_means)
        out["cluster_p_value"] = float(p)
        out["cluster_t"] = float(sign * stat)
        out["cohens_dz"] = float(np.mean(diffs) / np.std(diffs, ddof=1))
    else:
        out["cluster_p_value"] = float("nan")
        out["cluster_t"] = float("nan")
        out["cohens_dz"] = float("nan")

    if n_clusters >= 2:
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        boot = diffs[idx].mean(axis=1)
        out["cluster_ci_low"] = float(np.percentile(boot, 2.5))
        out["cluster_ci_high"] = float(np.percentile(boot, 97.5))
    else:
        out["cluster_ci_low"] = float("nan")
        out["cluster_ci_high"] = float("nan")
    return out


def cmd_compare(args: argparse.Namespace) -> int:
    data = load_per_case(
        Path(args.per_case_dir),
        [args.baseline, args.method],
        args.dataset,
        run_id_contains=args.run_id_contains,
    )
    if data.empty:
        raise SystemExit("No matching per-case rows.")

    key = ["dataset", "seed", "image_stem"]
    base = data[data["model"] == args.baseline]
    meth = data[data["model"] == args.method]
    if base.empty or meth.empty:
        raise SystemExit(
            f"Both models need per-case results. Found "
            f"{len(base)} for {args.baseline} and {len(meth)} for {args.method}."
        )

    for name, frame in (("baseline", base), ("method", meth)):
        per_cell = frame.groupby(["dataset", "seed"])["run_id"].nunique()
        mixed = per_cell[per_cell > 1]
        if len(mixed):
            runs = sorted(frame["run_id"].unique())
            raise SystemExit(
                f"{name} model {frame['model'].iloc[0]!r} has multiple runs "
                f"for the same dataset and seed.\n"
                f"  {mixed.to_dict()}\n"
                f"  run_ids: {runs}\n"
                "Select one run per seed with --run-id-contains."
            )
        dupes = frame.duplicated(subset=key).sum()
        if dupes:
            print(
                f"[warn] {dupes} duplicate {name} rows on {key}. Keeping the last row per key."
            )
    base = base.drop_duplicates(subset=key, keep="last")
    meth = meth.drop_duplicates(subset=key, keep="last")

    merged = base.merge(meth, on=key, suffixes=("_base", "_meth"))
    if merged.empty:
        raise SystemExit(
            "No matching cases. Check the dataset, seeds and image filenames."
        )

    print(f"\nPaired comparison: {args.method} vs {args.baseline}")
    print(f"dataset={args.dataset or 'ALL'}  paired cases={len(merged)}")
    print(f"seeds={sorted(merged['seed'].unique().tolist())}\n")

    rows = []
    for metric in METRICS:
        cols = (f"{metric}_base", f"{metric}_meth")
        if cols[0] not in merged or cols[1] not in merged:
            continue
        lower = metric in LOWER_IS_BETTER
        stats = paired_test(
            merged[cols[0]].to_numpy(),
            merged[cols[1]].to_numpy(),
            lower_is_better=lower,
        )
        stats.update({"metric": metric, "improvement": stats["mean_diff"]})
        stats.update(
            clustered_paired_test(
                merged, cols[0], cols[1], cluster_col="seed", lower_is_better=lower
            )
        )
        rows.append(stats)

    if not rows:
        raise SystemExit("No shared metric columns between the two models.")

    table = pd.DataFrame(rows)

    primary = table[
        [
            "metric",
            "n_clusters",
            "mean_baseline",
            "mean_method",
            "cluster_mean_diff",
            "cluster_ci_low",
            "cluster_ci_high",
            "cluster_p_value",
            "cohens_dz",
            "clusters_improved",
        ]
    ]
    print("Paired t-test on per-seed means")
    print(primary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    secondary = table[
        [
            "metric",
            "n_pairs",
            "improvement",
            "p_value",
            "effect_rank_biserial",
            "n_improved",
            "n_worsened",
        ]
    ]
    print(
        "\nPer-case Wilcoxon test (descriptive only). "
        "Cases within a seed share a trained model."
    )
    print(secondary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    from scipy.stats import false_discovery_control

    valid = table["cluster_p_value"].notna()
    if valid.sum() > 1:
        table.loc[valid, "cluster_p_bh"] = false_discovery_control(
            table.loc[valid, "cluster_p_value"].to_numpy()
        )
        print("\nBenjamini-Hochberg correction across metrics in this comparison")
        print(
            table.loc[valid, ["metric", "cluster_p_value", "cluster_p_bh"]].to_string(
                index=False, float_format=lambda v: f"{v:.4g}"
            )
        )

    n_clusters = int(table["n_clusters"].max())
    if n_clusters < 5:
        print(f"\n[power] Only {n_clusters} seed(s). Statistical power may be low.")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.insert(0, "baseline", args.baseline)
        table.insert(1, "method", args.method)
        table.insert(2, "dataset", args.dataset or "ALL")
        table.to_csv(out, index=False)
        print(f"\nwrote -> {out}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    path = Path(args.summary)
    if not path.exists():
        raise SystemExit(f"{path} not found.")
    data = pd.read_csv(path)

    if "schema_version" not in data.columns:
        raise SystemExit(f"{path} lacks the required schema_version column.")
    total = len(data)
    data = data[data["schema_version"] >= args.min_schema]
    dropped = total - len(data)
    if dropped:
        print(
            f"[filter] dropped {dropped}/{total} rows below schema version {args.min_schema}."
        )
    if data.empty:
        raise SystemExit("No rows left after the schema filter.")

    group_cols = ["dataset", "model"]
    if "split_protocol" in data.columns:
        for (dataset, protocol), chunk in data.groupby(["dataset", "split_protocol"]):
            models = chunk["model"].nunique()
            print(f"[protocol] {dataset}: {protocol} ({models} model(s))")
        mixed = data.groupby("dataset")["split_protocol"].nunique()
        for dataset, count in mixed.items():
            if count > 1:
                print(
                    f"[WARNING] {dataset} includes {count} split protocols. "
                    "Filter the input by protocol before comparing means."
                )

    metric_cols = [
        c
        for c in [
            "test_dice",
            "test_iou",
            "test_hd95",
            "test_hd95_defined",
            "test_assd",
            "test_empty_pred_rate",
            "total_params",
        ]
        if c in data.columns
    ]
    agg = data.groupby(group_cols)[metric_cols].agg(["mean", "std", "count"])
    pd.set_option("display.width", 200)
    print()
    print(agg.to_string(float_format=lambda v: f"{v:.4f}"))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        agg.to_csv(out)
        print(f"\nwrote -> {out}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summarize", help="Summarize runs by dataset and model.")
    s.add_argument("--summary", default=str(SUMMARY_CSV))
    s.add_argument("--min-schema", type=int, default=2)
    s.add_argument("--output", default=None)
    s.set_defaults(func=cmd_summarize)

    c = sub.add_parser("compare", help="Compare two models on paired cases.")
    c.add_argument("--baseline", required=True)
    c.add_argument("--method", required=True)
    c.add_argument("--dataset", default=None)
    c.add_argument("--per-case-dir", default=str(PER_CASE_DIR))
    c.add_argument(
        "--run-id-contains",
        default=None,
        help="Regular expression to select run IDs.",
    )
    c.add_argument("--output", default=None)
    c.set_defaults(func=cmd_compare)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(args.func(args))
