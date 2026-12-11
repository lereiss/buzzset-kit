#!/usr/bin/env bash
# Reproduce the Technical Validation numbers of the BuzzSet paper.
#
#   bash scripts/reproduce_technical_validation.sh /path/to/BuzzSet [stage]
#
# stage: all (default) | agreement | stats | predict | tables | data | train
#   all      = agreement, stats, predict, tables (released weights, no training)
#   data     = tile + convert the keyframes
#              640 px tiles, used by both models
#   train    = train 3 seeds of RF-DETR L and YOLO26x  (not part of `all`, GPU, hours)
#              one run after another; each run trains with DDP on all GPUs in CUDA_VISIBLE_DEVICES,
#              batch 24 per GPU, no accumulation (effective batch 24 x number of GPUs)
#              CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 bash $0 /path/to/BuzzSet train
#
# predict runs every model and seed sequentially on one GPU. To run it in parallel, start the
# stage once per model and seed, each on its own GPU, e.g.
#   MODELS=rfdetr_large SEEDS=0 CUDA_VISIBLE_DEVICES=2 bash $0 /path/to/BuzzSet predict
#
# Results: results/tables/benchmark.md  (mAP@.5, mAP@[.5:.95], mean ± std over 3 seeds)
# Requires: uv sync --extra train
# Set NO_COLOR=1 for plain output (colours are off automatically when output is not a terminal).

set -euo pipefail

BUZZSET=${1:?usage: $0 /path/to/BuzzSet [stage]}
STAGE=${2:-all}

RESULTS=results
WORK=${WORK:-work}                         # tiled data + training runs (not committed)
DEVICE=${DEVICE:-cuda}
SEEDS=(${SEEDS:-0 42 66})                  # seeds to train / predict
SPLITS=${SPLITS:-test}                     # the paper reports test only
MODELS=${MODELS:-"rfdetr_large yolo26x"}   # models to train / predict

# ---------------------------------------------------------------------------------------------
# Terminal output: one banner per stage, a sub-header per model/seed, a closing line per stage
# ---------------------------------------------------------------------------------------------
if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  B=$'\e[1m'; DIM=$'\e[2m'; CYAN=$'\e[36m'; GREEN=$'\e[32m'; RED=$'\e[31m'; YEL=$'\e[33m'; R=$'\e[0m'
else
  B=; DIM=; CYAN=; GREEN=; RED=; YEL=; R=
fi
LINE=$(printf '═%.0s' {1..78}); THIN=$(printf '─%.0s' {1..78})

case $STAGE in
  all)                                         PLAN=(agreement stats predict tables) ;;
  agreement|stats|predict|tables|data|train)   PLAN=("$STAGE") ;;
  *) echo "unknown stage '$STAGE' (all | agreement | stats | predict | tables | data | train)" >&2; exit 1 ;;
esac
NSTEPS=${#PLAN[@]}; STEP=0; CURRENT=; T_ALL=$SECONDS; T_STAGE=$SECONDS
declare -a SUMMARY=()

dur() { local s=$1; printf '%dh %02dm %02ds' $((s/3600)) $((s%3600/60)) $((s%60)); }

stage_start() {   # stage_start <title> <output>
  STEP=$((STEP + 1)); CURRENT=$1; T_STAGE=$SECONDS
  printf '\n%s%s%s\n' "$CYAN" "$LINE" "$R"
  printf '%s%s  [%d/%d]  %s%s\n' "$CYAN" "$B" "$STEP" "$NSTEPS" "$1" "$R"
  printf '%s         output: %s%s\n' "$DIM" "$2" "$R"
  printf '%s%s%s\n' "$CYAN" "$LINE" "$R"
}

stage_end() {     # stage_end <output>
  local t=$((SECONDS - T_STAGE))
  printf '\n%s✔ [%d/%d] %s finished in %s%s  →  %s\n' "$GREEN$B" "$STEP" "$NSTEPS" "$CURRENT" "$(dur $t)" "$R" "$1"
  SUMMARY+=("$(printf '  ✔ %-48s %12s   %s' "$CURRENT" "$(dur $t)" "$1")")
}

task() {          # task <text>   (sub-step inside a stage, e.g. one model/seed)
  local pad=$((74 - ${#1})); (( pad < 3 )) && pad=3
  printf '\n%s── %s %s%s\n' "$YEL$B" "$1" "${THIN:0:pad}" "$R"
}

on_error() {
  printf '\n%s%s%s\n' "$RED" "$LINE" "$R"
  printf '%s✘ FAILED in stage [%d/%d] %s (after %s)%s\n' "$RED$B" "$STEP" "$NSTEPS" "${CURRENT:-setup}" "$(dur $((SECONDS - T_STAGE)))" "$R"
  printf '%s%s%s\n' "$RED" "$LINE" "$R"
}
trap on_error ERR

printf '%s%s%s\n' "$B" "$LINE" "$R"
printf '%s BuzzSet technical validation%s\n' "$B" "$R"
printf '   data:    %s\n   stage:   %s  (%s)\n' "$BUZZSET" "$STAGE" "${PLAN[*]}"
if [[ " ${PLAN[*]} " == *" predict "* || " ${PLAN[*]} " == *" train "* ]]; then
  printf '   models:  %s   seeds: %s   splits: %s\n' "$MODELS" "${SEEDS[*]}" "$SPLITS"
  printf '   GPUs:    CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<all>}"
fi
printf '%s%s%s\n' "$B" "$LINE" "$R"

want() { [[ " ${PLAN[*]} " == *" $1 "* ]]; }

# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------

# Double-annotation agreement on the validation set (confusion matrix + IoU histogram)
if want agreement; then
  stage_start "Annotation agreement (valid, double annotation)" "$RESULTS/annotation_agreement"
  buzzset-agreement "$BUZZSET/annotations/valid.json" -o "$RESULTS/annotation_agreement"
  stage_end "$RESULTS/annotation_agreement"
fi

# Dataset statistics
if want stats; then
  stage_start "Dataset statistics" "$RESULTS/dataset_stats"
  buzzset-stats "$BUZZSET" -o "$RESULTS/dataset_stats"
  stage_end "$RESULTS/dataset_stats"
fi

# Training data: 640 px tiles, 50 px overlap, min 20 % box area, no empty tiles
if want data; then
  stage_start "Training data: 640 px tiles + conversion" "$WORK/tiled_640{,_rfdetr,_yolo}"
  task "tile keyframes (640 px)"
  buzzset-tile "$BUZZSET" "$WORK/tiled_640" --tile 640
  task "convert to RF-DETR format"
  buzzset-convert_to "$WORK/tiled_640" "$WORK/tiled_640_rfdetr" --format rfdetr
  task "convert to YOLO format"
  buzzset-convert_to "$WORK/tiled_640" "$WORK/tiled_640_yolo"   --format yolo
  stage_end "$WORK/tiled_640{,_rfdetr,_yolo}"
fi

# Training, one config per model and seed, one run after another; each run uses DDP on all GPUs
# in CUDA_VISIBLE_DEVICES (batch 24 per GPU)
if want train; then
  stage_start "Training (one run after another, DDP)" "$WORK/runs"
  n=0; total=$(( $(wc -w <<< "$MODELS") * ${#SEEDS[@]} ))
  for m in $MODELS; do
    case $m in
      rfdetr_large) cfg=rfdetr data="$WORK/tiled_640_rfdetr" ;;
      yolo26x)      cfg=yolo   data="$WORK/tiled_640_yolo" ;;
      *) echo "unknown model $m" >&2; exit 1 ;;
    esac
    for seed in "${SEEDS[@]}"; do
      n=$((n + 1)); t0=$SECONDS
      # The log goes outside the run folder: Ultralytics DDP deletes its run folder before training.
      out="$WORK/runs/${m}_seed$seed"; log="$WORK/runs/logs/${m}_seed$seed.log"
      mkdir -p "$out" "$WORK/runs/logs"
      task "train $n/$total: $m seed $seed"
      echo "   run: $out"
      echo "   log: $log   (follow with: tail -f $log)"
      buzzset-train --config "configs/training/$cfg/seed$seed.yaml" \
        --data "$data" --output "$out" > "$log" 2>&1
      printf '   %s✔ done in %s%s\n' "$GREEN" "$(dur $((SECONDS - t0)))" "$R"
    done
  done
  stage_end "$WORK/runs"
  echo "To evaluate these runs, point 'weights:' in configs/eval/*.yaml to"
  echo "  $WORK/runs/rfdetr_large_seed*/checkpoint_best_total.pth and $WORK/runs/yolo26x_seed*/weights/best.pt"
fi

# SAHI inference, every seed of every model
if want predict; then
  stage_start "SAHI inference (splits: $SPLITS)" "$RESULTS/predictions"
  n=0; total=$(( $(wc -w <<< "$MODELS") * ${#SEEDS[@]} ))
  for m in $MODELS; do
    for seed in "${SEEDS[@]}"; do
      n=$((n + 1)); t0=$SECONDS
      task "predict $n/$total: $m seed $seed"
      buzzset-predict --data "$BUZZSET" --config "configs/eval/$m.yaml" --splits $SPLITS --seeds "$seed" \
        --device "$DEVICE" --out-dir "$RESULTS/predictions"
      printf '   %s✔ done in %s%s\n' "$GREEN" "$(dur $((SECONDS - t0)))" "$R"
    done
  done
  stage_end "$RESULTS/predictions"
fi

# Evaluation + mean ± std table
if want tables; then
  stage_start "Evaluation + benchmark table" "$RESULTS/tables"
  buzzset-tables "$RESULTS" --data "$BUZZSET"
  stage_end "$RESULTS/tables"
fi

# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------
trap - ERR
printf '\n%s%s%s\n' "$GREEN" "$LINE" "$R"
printf '%s%s DONE  ·  %d stage(s) in %s%s\n' "$GREEN" "$B" "$NSTEPS" "$(dur $((SECONDS - T_ALL)))" "$R"
printf '%s%s%s\n' "$GREEN" "$LINE" "$R"
printf '%s\n' "${SUMMARY[@]}"
if want tables && [[ -f "$RESULTS/tables/benchmark.md" ]]; then
  printf '\n%s RESULTS  (%s)%s\n%s\n' "$B" "$RESULTS/tables/benchmark.md" "$R" "$THIN"
  cat "$RESULTS/tables/benchmark.md"
  printf '%s\n' "$THIN"
fi
