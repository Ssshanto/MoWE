#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NNUNET_BIN="${NNUNET_BIN:-$(dirname "$(command -v nnUNetv2_train || echo .)")}"
DATASET_IDS="${DATASET_IDS:-501}"
FOLDS="${FOLDS:-0 1 2 3 4}"
TRAINERS="${TRAINERS:-nnUNetTrainer200 nnUNetTrainerMoWE200}"
PLAN="${PLAN:-nnUNetPlansMoWE}"
CONFIGURATION="${CONFIGURATION:-2d}"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

for variable in nnUNet_raw nnUNet_preprocessed nnUNet_results; do
    [[ -n "${!variable:-}" ]] || { echo "$variable must be set." >&2; exit 2; }
done
[[ -x "$NNUNET_BIN/nnUNetv2_train" ]] || {
    echo "nnUNetv2_train not found under $NNUNET_BIN." >&2
    exit 2
}

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export nnUNet_extTrainer="$PROJECT_ROOT/wavelet_moe/nnunetv2"
export nnUNet_compile=false
export MOE_XUNET_SEED="${MOE_XUNET_SEED:-11}"

run() {
    if (( DRY_RUN )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

for dataset_id in $DATASET_IDS; do
    plan_matches=("$nnUNet_preprocessed"/Dataset"$(printf '%03d' "$dataset_id")"_*/"$PLAN.json")
    [[ -f "${plan_matches[0]}" ]] || {
        echo "Missing shared plan for dataset $dataset_id: run make_nnunet_shared_plan.py." >&2
        exit 2
    }
    for trainer in $TRAINERS; do
        for fold in $FOLDS; do
            run "$NNUNET_BIN/nnUNetv2_train" \
                "$dataset_id" "$CONFIGURATION" "$fold" \
                -tr "$trainer" -p "$PLAN" --npz
        done
    done
done
