# Deck / poster figures

Built against the **current** protocol. Rebuild:

    python results/figures/make_poster_figures.py

Outputs land in `results/figures/out/` as 300 dpi PNG (drop straight into the
.pptx) and vector PDF (for the paper or a large-format poster).

## Why the pre-existing figures cannot be reused

Not a style judgement — they are measurably wrong:

- **`figures/*.pdf` were committed 2026-10-06** (`cabf8c9`). The baseline
  **label-leak fix landed 2026-10-09** (`1a2ffc3`): FuxiCTR's `merge_vocab` was
  pulling history tokens into the `video_id` vocabulary, so "target in-vocab"
  meant "target has been clicked". On the real KuaiRand train CSV that was 28.1%
  of train rows with an OOV target at click rate 0.000 against 0.527 in-vocab.
  Every baseline curve in those figures is drawn from leaked runs. The affected
  tuning runs were themselves quarantined in
  `runs/heavy/archive_leaky_vocab_20261009/`.
- They are also **KuaiRand-only** — MIND did not exist in the pipeline until the
  spec 06 adapter work, so they cannot carry the conditional claim at all.
- **`Plots/*.pdf` are from 2026-04** (`f129ae9`), the RecSys-submission era:
  older still, and before the dataset adapter, the leak fix and the fusion work.

Nothing in either directory is salvageable for this deck. They are left in place
as history; do not put them on a slide.

## The figures

| File | Deck slide | Claim it carries |
|---|---|---|
| `f1_conditional_headline` | Main results | N0→N4 is +0.0330 on MIND and +0.0013 on KuaiRand, on one shared axis. **The figure that carries the whole argument.** |
| `f2_superadditivity_mind` | Why it works | Graph +0.0139 and sequence +0.0120 separately, +0.0330 together — more than the 0.0259 their sum predicts. |
| `f3_logreg_floor_mind` | Honesty panel | All four tuned deep baselines fall below a 13-feature logistic regression. HUG N4 clears that floor by +0.0224. |
| `f4_vocab_robustness` | Robustness | The `min_categr_count` confound: non-monotonic, reversed for FiGNN, too small to close the gap. |
| `f5_efficiency_tradeoff` | Efficiency | −82.4% of edges, 3.3× faster, −0.0014 val AUC. No memory claim — none was recorded. |
| `f6_relation_weights` | What the model ignores | Edge count does not buy relevance: the biggest relation in each graph is among the lowest-weighted. |
| `f7_dataset_contrast` | **Motivation / progression** | Why KuaiRand alone could not answer the question: 994 users vs 3.1M videos, 99.9% of rows already at a full 50-step history, and cold-item share *matched* at 77%/76%. |
| `f8_graph_gain_two_ways` | **Progression / result** | The graph measured two ways. On MIND +0.0139 and +0.0210; on KuaiRand +0.0008 and **−0.0018** — adding the graph to the sequence model makes it slightly worse. |
| `f9_method_fusion_heads` | **Method panel** | Every HUG variant built. Plain concatenation beats all three designed fusion heads on MIND; the whole family spans 0.0044 AUC on KuaiRand. |

### Suggested order for the deck

f7 (why we needed a second dataset) → f9 (what was built) → f1 (the headline) →
f8 (the gain, measured two ways) → f2 (why it works) → f3 (honesty) →
f4 (robustness) → f5 (efficiency) → f6 (mechanism).

f7 and f8 exist so the deck tells the *progression* — started on KuaiRand, found
nothing, suspected the dataset rather than the method, added MIND, and the
contrast became the contribution. f9 keeps the method work visible: four fusion
designs were built and the simplest won, which is a finding, not a gap.

**ZhihuRec is not in any figure.** The adapter and tests exist and a CPU smoke
ran (spec 06), but there are no ZhihuRec results — it appears in no results CSV.
Do not put it on a results slide; "built, not yet run" is the accurate line.

## Reading rules these figures follow

- **No truncated bar baselines.** AUC bars start at 0.50 (chance) so length is
  proportional to AUC above chance. Where the differences are too small for that
  (f1), the form is a dot plot — position encodes, length is not implied.
- **`k=1` arms are marked** and never bolded. MIND N0 and N2 are single-seed.
- **Differences carry their own noise caveat.** In f8, where both arms are
  single-seed the label says "no noise estimate" outright; where seeds exist the
  largest arm sd is shown as a *scale*, never as a confidence interval on the
  difference.
- **Every figure names its source file**, so any number on a slide can be traced
  back without opening the run directories.
- Palette and contrast were validated with the data-viz skill's
  `validate_palette.py` (categorical trio passes all-pairs; both the 4-step and
  3-step blue ramps pass the ordinal gate).

## Discrepancies found against POSTER.md while building these

The figures follow the source CSVs in all three cases.

1. **KuaiRand N1.** §4 lists val 0.7800 / test 0.7744 / sd 0.0006.
   `results/atlas/final/ladder.csv` and `results/atlas/out/models.csv` both say
   **0.7805 / 0.7749 / 0.0009**.
2. **KuaiRand graph edges.** §3 lists **45.5M** over 15 relations. Summing
   `results/atlas/final/graph.csv` gives **39.96M**. MIND's 45.4M checks out
   exactly, so this looks like MIND's figure copied across.
3. **The KuaiRand "0.003 band".** §4 says the HUG family sits in a 0.003 band.
   Excluding the frozen-graph arm the actual test-AUC span is **0.0044**
   (N1 0.7749 down to sparse fusion 0.7705). f9 computes this from the CSV
   rather than quoting the claim.

A fourth, smaller point: §1 describes the +0.0330 and +0.0013 as "adding the
graph to the same backbone", but N0→N4 adds **both** the graph and the sequence
view. The graph-only contrasts are the ones in f8.
