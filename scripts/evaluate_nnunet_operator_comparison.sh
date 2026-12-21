#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NNUNET_BIN="${NNUNET_BIN:-$(dirname "$(command -v nnUNetv2_train || echo .)")}"
DATASET_IDS="${DATASET_IDS:-501}"
TRAINERS="${TRAINERS:-nnUNetTrainer200 nnUNetTrainerMoWE200}"
FOLDS="${FOLDS:-0 1 2 3 4}"
PLAN="${PLAN:-nnUNetPlansMoWE}"
CONFIGURATION="${CONFIGURATION:-2d}"
PREDICTION_ROOT="${PREDICTION_ROOT:-$PROJECT_ROOT/experiments/nnunet_predictions}"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

for variable in nnUNet_raw nnUNet_preprocessed nnUNet_results; do
    [[ -n "${!variable:-}" ]] || { echo "$variable must be set." >&2; exit 2; }
done
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export nnUNet_extTrainer="$PROJECT_ROOT/wavelet_moe/nnunetv2"
export nnUNet_compile=false

run() {
    if (( DRY_RUN )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

for dataset_id in $DATASET_IDS; do
    prefix="Dataset$(printf '%03d' "$dataset_id")_"
    raw_matches=("$nnUNet_raw"/"$prefix"*)
    preprocessed_matches=("$nnUNet_preprocessed"/"$prefix"*)
    [[ ${#raw_matches[@]} -eq 1 && -f "${raw_matches[0]}/dataset.json" ]] || {
        echo "Expected one converted raw dataset for $dataset_id." >&2; exit 2;
    }
    [[ ${#preprocessed_matches[@]} -eq 1 && -f "${preprocessed_matches[0]}/$PLAN.json" ]] || {
        echo "Expected one preprocessed shared plan for $dataset_id." >&2; exit 2;
    }
    raw_dataset="${raw_matches[0]}"
    plans_json="${preprocessed_matches[0]}/$PLAN.json"

    for trainer in $TRAINERS; do
        run "$NNUNET_BIN/nnUNetv2_find_best_configuration" "$dataset_id" \
            -p "$PLAN" -c "$CONFIGURATION" -tr "$trainer" -f $FOLDS \
            --disable_ensembling

        if [[ -d "$raw_dataset/imagesTs" ]]; then
            raw_prediction="$PREDICTION_ROOT/$(basename "$raw_dataset")/$trainer/raw"
            final_prediction="$PREDICTION_ROOT/$(basename "$raw_dataset")/$trainer/final"
            run "$NNUNET_BIN/nnUNetv2_predict" \
                -i "$raw_dataset/imagesTs" -o "$raw_prediction" -d "$dataset_id" \
                -p "$PLAN" -tr "$trainer" -c "$CONFIGURATION" -f $FOLDS

            result_dir="$nnUNet_results/$(basename "$raw_dataset")/${trainer}__${PLAN}__${CONFIGURATION}"
            pp_matches=("$result_dir"/crossval_results_folds_*/postprocessing.pkl)
            [[ $DRY_RUN -eq 1 || -f "${pp_matches[0]}" ]] || {
                echo "Missing learned postprocessing for $trainer dataset $dataset_id." >&2; exit 2;
            }
            run "$NNUNET_BIN/nnUNetv2_apply_postprocessing" \
                -i "$raw_prediction" -o "$final_prediction" \
                -pp_pkl_file "${pp_matches[0]}" \
                -plans_json "$plans_json" -dataset_json "$raw_dataset/dataset.json"
            run "$NNUNET_BIN/nnUNetv2_evaluate_folder" \
                "$raw_dataset/labelsTs" "$final_prediction" \
                -djfile "$raw_dataset/dataset.json" -pfile "$plans_json"
        fi
    done
done
