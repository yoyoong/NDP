#!/usr/bin/env bash
# Train and evaluate each benchmark model on 13 prepared BH OOD splits.
set -euo pipefail

NDP_ROOT="${NDP_ROOT:-/home/hongyuyang_cluster/project/NDP}"
MODELS="$NDP_ROOT/benchmark/models"
DATA="$NDP_ROOT/data/buchwald_hartwig_ahneman"
OUTPUT="$NDP_ROOT/outputs/benchmark/yield_prediction"
GPU="${GPU:-0}"
RUN="${RUN:-ood_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# The five reactant splits live in a subdirectory; the eight official BH
# additive/plate splits live directly under the dataset directory.
SPLITS=(
#  "$DATA/OOD_split_reactants/Halide_Br/split.json"
#  "$DATA/OOD_split_reactants/Halide_Cl/split.json"
#  "$DATA/OOD_split_reactants/Halide_I/split.json"
#  "$DATA/OOD_split_reactants/Pyridyl/split.json"
#  "$DATA/OOD_split_reactants/Nonpyridyl/split.json"
  "$DATA/Test1/split.json"
  "$DATA/Test2/split.json"
  "$DATA/Test3/split.json"
  "$DATA/Test4/split.json"
  "$DATA/Plate1/split.json"
  "$DATA/Plate2/split.json"
  "$DATA/Plate3/split.json"
  "$DATA/Plate2_new/split.json"
)

for split in "${SPLITS[@]}"; do
  if [[ ! -f "$split" || ! -f "${split%/*}/train.csv" || ! -f "${split%/*}/test.csv" ]]; then
    printf 'Missing prepared OOD split, train.csv or test.csv: %s\n' "$split" >&2
    exit 1
  fi
done

cd "$NDP_ROOT"
printf 'Run: %s; GPU: %s; splits: %s\n' "$RUN" "$GPU" "${#SPLITS[@]}"

run_model() {
  local model="$1" checkpoint="$2"
  printf '\nRunning %s on %s OOD splits\n' "$model" "${#SPLITS[@]}"
  "$PYTHON_BIN" -m benchmark.yield_prediction_benchmark \
    --model "$model" --mode train-eval \
    --checkpoint "$checkpoint" \
    --split-json "${SPLITS[@]}" \
    --checkpoint-dir "$MODELS/$model/checkpoints/$RUN" \
    --output-dir "$OUTPUT/$model/$RUN" \
    --gpu "$GPU"
}

# Each split trains independently using the model's default recipe.
run_model yieldbert "$MODELS/yieldbert/pretrained/bert_pretrained"
run_model ua_gnn "$MODELS/ua_gnn"
run_model t5chem "$MODELS/t5chem/pretrained/simple"
run_model metarf "$MODELS/metarf"
run_model reamvp "$MODELS/reamvp/pretrained/rnn_geo"
run_model hiclr "$MODELS/hiclr/pretrained/hiclr"
run_model alignreact "$MODELS/alignreact/pretrained/condition_gin"
