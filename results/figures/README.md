# Deck / poster figures

Built against the **current** protocol. The PDFs in the repo-root `figures/` and
`Plots/` predate it and must not be reused (docs/POSTER.md §8).

Rebuild:

    python results/figures/make_poster_figures.py

Outputs land in `results/figures/out/` as 300 dpi PNG (drop straight into the
.pptx) and vector PDF (for the paper or a large-format poster).

| File | Deck slide | Claim it carries |
|---|---|---|
| `f1_conditional_headline` | Main results | The conditional claim: N0→N4 is +0.0330 on MIND and +0.0013 on KuaiRand, on one shared axis. **The figure that carries the whole argument.** |
| `f2_superadditivity_mind` | Why it works | Graph +0.0139 and sequence +0.0120 separately, +0.0330 together — more than the 0.0259 their sum predicts. |
| `f3_logreg_floor_mind` | Honesty panel | All four tuned deep baselines fall below a 13-feature logistic regression. HUG N4 clears that floor by +0.0224. |
| `f4_vocab_robustness` | Robustness | The `min_categr_count` confound: non-monotonic, reversed for FiGNN, and too small to close the gap. |
| `f5_efficiency_tradeoff` | Efficiency | −82.4% of edges, 3.3× faster, −0.0014 val AUC. No memory claim — none was recorded. |
| `f6_relation_weights` | What the model ignores | Edge count does not buy relevance: the biggest relation in each graph is among the lowest-weighted. |

## Reading rules these figures follow

- **No truncated bar baselines.** AUC bars start at 0.50 (chance) so length is
  proportional to AUC above chance. Where the differences are too small for that
  (F1), the form is a dot plot — position encodes, length is not implied.
- **`k=1` arms are marked** and never bolded. MIND N0 and N2 are single-seed.
- **Every figure names its source file** in the footnote, so any number on a
  slide can be traced back without opening the run directories.
- Palette and contrast were validated with the data-viz skill's
  `validate_palette.py` (categorical trio passes all-pairs; the blue ramp passes
  the ordinal gate). Every mark carries a visible direct label, which is the
  required relief for the sub-3:1 light-mode slots.

## Two discrepancies found while building these

1. `docs/POSTER.md` §4 lists KuaiRand **N1** as val 0.7800 / test 0.7744 / sd 0.0006.
   `results/atlas/final/ladder.csv` and `results/atlas/out/models.csv` both say
   **0.7805 / 0.7749 / 0.0009**. The figures use the CSVs, which POSTER.md itself
   names as its source. POSTER.md's table needs correcting.
2. `docs/POSTER.md` §3 lists KuaiRand graph edges as **45.5M (15 relations)**.
   Summing `results/atlas/final/graph.csv` gives **39.96M** over 15 relations.
   MIND's 45.4M checks out exactly. Do not put 45.5M on a slide until this is resolved.
