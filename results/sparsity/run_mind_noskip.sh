#!/usr/bin/env bash
# Sparsity probe: MIND N4 without skip edges.
#
# skipped + rev_skipped are 37.4M of MIND's 45.4M master-index edges (82.4%) and carry the
# two lowest mean learned relation weights in hug_N4_s42_mind (~0.037 vs 0.0769 uniform).
# This run drops them. Everything else -- params, seed, arm, code -- matches
# runs/heavy/hug_N4_s42_mind exactly, so that run is the paired control:
#   control (with skip edges): val AUC 0.7381, test 0.7622
# GPU 0 (the N4 seed reruns hold GPU 1). MIND N4 is light: ~8 GB, ~30 min.
set -euo pipefail
cd /home/dasgua3/HUG-heavy
PY=/home/dasgua3/miniconda3/envs/hkg-env/bin/python
mkdir -p runs/sparsity
$PY Framework/main.py \
    --model-type hug \
    --run-dir runs/sparsity/mind_N4_noskip_s42 \
    --seed 42 \
    --params runs/heavy/tune_hug_N4_mind/best.yaml \
    --dataset mind \
    --no-skip-edges \
    --device cuda:0 \
    --quiet
