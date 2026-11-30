# results/

Small, durable result artifacts. Checkpoints (`*.pt`) and prediction dumps (`*.npz`) stay
out of git and live only in `~/HUG-heavy/runs/`.

- **`atlas/`** — the 2026-11-04 data atlas: `build_atlas.py` plus the CSVs it produced.
  `final/` is the curated set (splits, ladder, graph relation weights, cold/history buckets,
  popularity, bridges); `out/` is the raw builder output. Previously existed only in a `/tmp`
  scratchpad. Rebuild: `python build_atlas.py` (needs both datasets present).
- **`vocab_sweep/`** — 2026-11-27 MIND vocabulary-threshold sweep: 3 baselines ×
  `min_categr_count ∈ {2,5,10,20}`, seed 42, validation only, every tuned hyperparameter held
  at the tuner's `best.yaml`. `summary.csv` is the table; one `*.final_metrics.json` per cell.
  Shows the HUG/baseline vocabulary mismatch does not explain HUG's MIND margin.
- **`sparsity/`** — 2026-11-03 MIND N4 probe with `skipped`/`rev_skipped` edges removed
  (82.4% of edges). Paired control is `~/HUG-heavy/runs/heavy/hug_N4_s42_mind`.

Interpretation and the poster tables are in `docs/POSTER.md`.
