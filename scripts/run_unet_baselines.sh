#!/usr/bin/env bash
set -euo pipefail

PROJECT_PYTHON="${PYTHON_BIN:-python}"
DATASET_LIST="${DATASETS:-BUSI BUS-UCLM UDIAT TN3K CAMUS}"
WAVELET_LIST="${WAVELETS:-haar db2 db4}"
SEED_LIST="${SEEDS:-11 12 13 14 15}"
BUS_UCLM_GROUP_REGEX="${GROUP_REGEX:-^([A-Za-z]+)}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
elif [[ $# -gt 0 ]]; then
    echo "Usage: $0 [--dry-run]" >&2
    exit 2
fi

run_command() {
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

run_once() {
    local model="$1"
    local dataset="$2"
    local tag="$3"
    shift 3
    local dataset_args=()
    if [[ "$dataset" == "BUS-UCLM" ]]; then
        dataset_args=(--group-regex "$BUS_UCLM_GROUP_REGEX")
    fi
    run_command "$PROJECT_PYTHON" main.py \
        --model "$model" \
        --dataset "$dataset" \
        --image-size 256 \
        --batch-size 28 \
        --epochs 200 \
        --no-summary \
        --progress-mode milestone \
        --run-tag "$tag" \
        "${dataset_args[@]}" \
        "$@"
}

run_protocol() {
    local model="$1"
    local dataset="$2"
    local tag="$3"
    shift 3

    if [[ "$dataset" == "TN3K" ]]; then
        for fold in 0 1 2 3 4; do
            run_once "$model" "$dataset" "$tag" \
                --seed 42 --tn3k-fold "$fold" "$@"
        done
    elif [[ "$dataset" == "UDIAT" ]]; then
        for fold in 0 1 2 3 4; do
            run_once "$model" "$dataset" "$tag" \
                --seed 11 --cv-folds 5 --cv-fold "$fold" "$@"
        done
    else
        for seed in $SEED_LIST; do
            run_once "$model" "$dataset" "$tag" --seed "$seed" "$@"
        done
    fi
}

fixed_dwt() {
    run_protocol FixedDWTUNet "$2" "fixed_dwt_${1}_wacv" --wavelet "$1" --use-detail-adapter
}

# Main comparison, BUSI component ablation, BUSI fixed-wavelet controls.
for dataset in $DATASET_LIST; do
    run_protocol UNet "$dataset" "unet_wacv"
    run_protocol MoWEUNet "$dataset" "mowe_unet_wacv"
done
run_protocol MoWEUNet BUSI "mowe_noctx_wacv" --no-mowe-router-context-enabled
run_protocol MoWEUNet BUSI "mowe_nodet_wacv" --no-detail-adapter
run_protocol MoWEUNet BUSI "mowe_noctx_nodet_wacv" \
    --no-mowe-router-context-enabled --no-detail-adapter
for wavelet in $WAVELET_LIST; do
    fixed_dwt "$wavelet" BUSI
done
