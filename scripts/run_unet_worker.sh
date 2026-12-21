#!/usr/bin/env bash
# Pulls unclaimed runs from run_unet_baselines.sh; start one worker per GPU.
# A crashed run keeps its claim: remove experiments/claims/<run_id> to retry it.
set -euo pipefail

mkdir -p experiments/claims
commands_file="$(mktemp)"
trap 'rm -f "$commands_file"' EXIT
bash scripts/run_unet_baselines.sh --dry-run > "$commands_file"

field() { sed -n "s/.*--$1 \([^ ]*\).*/\1/p" <<< "$2"; }

while IFS= read -r command; do
    tn3k_fold="$(field tn3k-fold "$command")"
    cv_fold="$(field cv-fold "$command")"
    fold=""
    [[ -n "$tn3k_fold" ]] && fold="_fold${tn3k_fold}"
    [[ -n "$cv_fold" ]] && fold="_cv${cv_fold}of5"
    run_id="$(field model "$command")_$(field dataset "$command")${fold}_seed$(field seed "$command")_ep200_$(field run-tag "$command")"

    if ! mkdir experiments/claims/"$run_id" 2>/dev/null; then
        continue
    fi
    echo "[run] $run_id on GPU ${CUDA_VISIBLE_DEVICES:-?}"
    eval "$command" || echo "[failed] $run_id"
done < "$commands_file"
