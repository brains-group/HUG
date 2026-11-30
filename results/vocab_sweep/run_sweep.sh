#!/usr/bin/env bash
# MIND baseline vocabulary sweep (validation only; never touches the test split).
# Holds every tuned hyperparameter at the tuner's best.yaml and varies ONLY
# min_categr_count over {2,5,10,20}, so the vocabulary threshold is isolated.
# Records val AUC overall + auc_cold / auc_warm, which is what the protocol claim needs.
set -u
REPO=/home/dasgua3/HUG-heavy
PY=/home/dasgua3/miniconda3/envs/hkg-env/bin/python
OUT=runs/vocab_sweep
GPU="${GPU:-0}"
SEED=42

cd "$REPO" || exit 1
mkdir -p "$OUT"
LOG="$OUT/sweep.log"
echo "=== sweep start $(date -Is) gpu=$GPU seed=$SEED ===" | tee -a "$LOG"

for MODEL in DCNv2 FiGNN TransAct; do
  BEST="runs/heavy/tune_baseline_${MODEL}_mind/best.yaml"
  if [ ! -f "$BEST" ]; then echo "MISSING $BEST, skipping $MODEL" | tee -a "$LOG"; continue; fi
  for M in 2 5 10 20; do
    NAME="${MODEL}_m${M}_s${SEED}"
    RD="$OUT/$NAME"
    if [ -f "$RD/final_metrics.json" ]; then
      echo "$(date -Is) $NAME skip (already done)" | tee -a "$LOG"; continue
    fi
    mkdir -p "$RD"
    # best.yaml with min_categr_count forced to M
    grep -v '^min_categr_count' "$BEST" > "$RD/params.yaml"
    echo "min_categr_count: $M" >> "$RD/params.yaml"
    echo "$(date -Is) $NAME start" | tee -a "$LOG"
    T0=$SECONDS
    "$PY" Baselines/train.py \
      --run-dir "$RD" --seed "$SEED" --model "$MODEL" \
      --params "$RD/params.yaml" --dataset mind --gpu "$GPU" --quiet \
      >"$RD/stdout.log" 2>"$RD/stderr.log"
    RC=$?
    echo "$(date -Is) $NAME end rc=$RC $(( (SECONDS-T0)/60 ))min" | tee -a "$LOG"
  done
done
echo "=== sweep done $(date -Is) ===" | tee -a "$LOG"
