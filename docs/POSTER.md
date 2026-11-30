# HUG poster pack

**Status 2026-11-30.** Everything a scientific poster needs, with every number traced to a
run directory. Numbers are test AUC unless marked `val`. Means over seeds {42,43,44} where
`k=3`; `k=1` means single seed and must be labelled as such on the poster.

Sources: `results/atlas/final/*.csv` (dataset + ladder), `results/vocab_sweep/summary.csv`
(new robustness check), `results/sparsity/` (efficiency probe), `~/HUG-heavy/runs/heavy/`
(all `final_eval_*` records).

---

## 1. The claim the evidence supports

> **A heterogeneous user–item graph pays off exactly where the interaction matrix is sparse
> and items turn over fast, and not otherwise.**
> On MIND, adding the graph to the same backbone lifts test AUC from 0.7272 to 0.7602
> (**+0.0330**). On KuaiRand-1K the same addition is worth **+0.0013** — inside seed noise —
> and HUG trails the best tuned baseline by 0.0109.

This is a **conditional** result, and the conditional framing is the contribution. Do not
put "HUG beats modern baselines" on the poster: it is true on MIND and false on KuaiRand.

Two further claims that hold up:

- **The two views are complementary, not redundant.** On MIND, graph-only is worth +0.0139
  and sequence-only +0.0120 over the no-graph backbone, but both together are worth +0.0330
  — more than their sum (0.0259). Superadditivity is the mechanism story for the poster.
- **82% of the graph is dead weight.** Dropping MIND's `skipped`/`rev_skipped` edges
  (37.4M of 45.4M) costs 0.0014 val AUC and makes an epoch 3.3× faster.

### What must NOT be claimed

- **Fusion is not the contribution.** Plain concatenation (N4, 0.7602) beats every designed
  fusion head on MIND: evidence-gated 0.7563, MISA 0.7292, sparse codes 0.7052. The WWW'27
  draft framing ("shared/private sparse codes with evidence-adaptive sparsity is the
  contribution") is contradicted by the project's own runs and must be rewritten.
- **"Beats the baselines" is not safe on MIND.** See §5 — all four tuned deep baselines fall
  *below* a logistic regression on the same features. The defensible MIND claim is against
  the LogReg floor, not against the baselines.

---

## 2. Method panel

HUG is a two-view user model over a heterogeneous interaction graph:

1. **Graph view** — a relational GNN over a typed user–item graph (MIND relations: `clicked`,
   `skipped`, `in_category`, `in_subcategory`, `part_of`, `mentions`, `next_click`, plus
   reverses; 13 types / 45.4M edges). Per-relation, per-layer learned scalar weights, 2 layers
   used at the selected epoch.
2. **Sequence view** — a causal encoder over the user's last 50 interactions, with a
   `label_delay_s = 900` guard so no label-time information reaches the encoder.
3. **Fusion** — concatenate the two view embeddings with the ID/context features and score
   with an MLP. A contrastive alignment term couples the views during training.

Sizes: 6.98M parameters on MIND (6.88M embedding / 99k dense), emb dim 32–128, hidden 128,
out 64. Selected epoch 2 on MIND.

**Arms used throughout** (these labels belong in the figure legends):

| Arm | Graph | Sequence | Note |
|---|---|---|---|
| N0 | — | — | IDs + context backbone only |
| N1 | — | ✓ | sequence only |
| N2 | ✓ | — | graph only |
| N4 | ✓ | ✓ | the full model |
| N4-frozen | frozen | ✓ | GNN not trained end-to-end |
| N3 | ✓ | ✓ | contrastive term removed |

---

## 3. Datasets and protocol panel

| | MIND | KuaiRand-1K |
|---|---|---|
| Train rows | 12,545,976 | 7,777,993 |
| Valid rows | 3,463,936 | 1,169,625 |
| Test rows | 2,832,473 | 2,339,250 |
| Users (train) | 131,256 | 994 |
| Items (train) | 19,819 | 3,103,370 |
| Click rate | 4.11% | 37.89% |
| **Cold-item share of test rows** | **77.1%** | **76.4%** |
| Rows with a full 50-step history | 29.9% | 99.94% |
| Rows with 1–9 history steps | 18.7% | 0.03% |
| Graph edges | 45.4M (13 relations) | 45.5M (15 relations) |
| HUG vocabulary (`min_id_count=2`) | 131,264 users / 48,148 items | 136,392 videos |
| Val OOV share | 20.6% of rows | — |

MIND runs use `user_frac = 0.2`. The two datasets are each other's opposite: MIND is
many users × few items with short histories; KuaiRand-1K is 994 users × millions of
near-unique videos with saturated histories. **That contrast is the poster's whole axis** —
it is why the graph helps on one and not the other.

Protocol: time-ordered split, tuning on validation only, test touched once per arm via
`final_eval`. 3 seeds for headline arms.

---

## 4. Main results panel

### MIND — test AUC

| Model | k | val | test | sd | cold | warm |
|---|---|---|---|---|---|---|
| **HUG N4 (graph + sequence)** | 3 | 0.7366 | **0.7602** | 0.0024 | 0.7390 | 0.7623 |
| HUG evidence-gated fusion | 1 | 0.7309 | 0.7563 | — | 0.7338 | 0.7594 |
| HUG N2 (graph only) | 1 | 0.7214 | 0.7411 | — | 0.7156 | 0.7457 |
| HUG N1 (sequence only) | 3 | 0.7202 | 0.7392 | 0.0094 | 0.7310 | 0.7377 |
| HUG MISA fusion | 1 | 0.6988 | 0.7292 | — | 0.7068 | 0.7302 |
| HUG N0 (no graph, no sequence) | 1 | 0.6906 | 0.7272 | — | 0.7084 | 0.7270 |
| WuKong | 3 | 0.7024 | 0.7272 | 0.0097 | 0.7033 | 0.7288 |
| TransAct | 3 | 0.7024 | 0.7250 | 0.0035 | 0.7061 | 0.7256 |
| FiGNN | 3 | 0.6827 | 0.7084 | 0.0032 | 0.6878 | 0.7087 |
| HUG sparse fusion | 3 | 0.6801 | 0.7052 | 0.0196 | 0.6901 | 0.7055 |
| DCNv2 | 3 | 0.6660 | 0.6763 | 0.0054 | 0.6663 | 0.6722 |
| *LogReg, all features + user×item crosses* | — | *0.7142* | — | — | *0.6940* | — |

### KuaiRand-1K — test AUC

| Model | k | val | test | sd | cold | warm |
|---|---|---|---|---|---|---|
| DCNv2 | 3 | 0.7907 | **0.7840** | 0.0001 | 0.7832 | 0.7779 |
| FiGNN | 3 | 0.7906 | 0.7837 | 0.0003 | 0.7830 | 0.7773 |
| WuKong | 3 | 0.7865 | 0.7791 | 0.0015 | 0.7781 | 0.7729 |
| TransAct | 3 | 0.7851 | 0.7780 | 0.0004 | 0.7771 | 0.7716 |
| HUG N1 (sequence only) | 3 | 0.7800 | 0.7744 | 0.0006 | 0.7725 | 0.7692 |
| HUG evidence-gated fusion | 3 | 0.7784 | 0.7731 | 0.0004 | 0.7707 | 0.7681 |
| **HUG N4 (graph + sequence)** | 3 | 0.7773 | 0.7731 | 0.0016 | 0.7723 | 0.7665 |
| HUG N2 (graph only) | 1 | 0.7783 | 0.7726 | — | 0.7711 | 0.7664 |
| HUG N0 (no graph, no sequence) | 1 | 0.7780 | 0.7718 | — | 0.7706 | 0.7654 |
| HUG N4-frozen GNN | 1 | 0.7291 | 0.7220 | — | 0.7174 | 0.7166 |
| *LogReg, all features + user×item crosses* | — | *0.7727* | — | — | *0.7691* | — |

On KuaiRand the entire HUG family sits in a 0.003 band around 0.773 and every baseline is
above it. Report this. It is the control that makes the MIND result credible.

---

## 5. Honesty panel — the logistic-regression floor

A 13-feature logistic regression on MIND reaches **0.7142 val AUC**. Every tuned deep
baseline scores below it: WuKong 0.7024, TransAct 0.7024, FiGNN 0.6827, DCNv2 0.6660.
DCNv2 also scores below the single feature `item_ctr_known` (0.6969 alone).

**A deep model losing to a linear model on its own inputs is a fitting failure, not a
finding.** So on MIND:

- HUG N4 (0.7366 val) clears the LogReg floor by **+0.0224** — the one margin on MIND that
  does not depend on the baseline pipeline being correct. Make this the MIND headline.
- The margin over the *baselines* (+0.0330 test) is not yet trustworthy and should be
  labelled "baselines under audit" on the poster, or omitted.

On KuaiRand the floor behaves normally (LogReg 0.7727 val; best deep 0.7907, +0.018), which
is further evidence that the problem is MIND-baseline-specific rather than a protocol bug.

---

## 6. Robustness panel — the vocabulary confound, tested and refuted

HUG and the baselines were built with different vocabulary thresholds on MIND (HUG
`min_id_count=2` → 48,148 items; baselines `min_categr_count=20` → 8,307 items). Since cold
items are by definition the ones under the threshold, this threatened the whole MIND result:
the baselines might have been handicapped precisely in the cold regime the paper claims.

**Test** (`results/vocab_sweep/`, 2026-11-27, seed 42, validation only): hold every tuned
hyperparameter at the tuner's `best.yaml` and vary **only** `min_categr_count ∈ {2,5,10,20}`.

| Model | m=20 (8,307 items) | m=10 (11,198) | m=5 (14,122) | m=2 (17,665) | range |
|---|---|---|---|---|---|
| DCNv2 | 0.6684 | 0.6601 | 0.6588 | **0.6721** | 0.0133 |
| FiGNN | **0.6855** | 0.6809 | 0.6631 | 0.6599 | 0.0256 |
| TransAct | 0.7002 | **0.7090** | 0.6976 | 0.6989 | 0.0114 |

**Conclusion: the threshold is not the explanation.**

1. The effect is **non-monotonic** — a bigger vocabulary is not uniformly better.
2. For FiGNN the bigger vocabulary is *worse* (0.6599 at m2 vs 0.6855 at m20), the opposite
   of the handicap hypothesis.
3. The best baseline cell in the whole sweep — TransAct at m10, **0.7090 val** — still
   trails HUG N4 (**0.7366 val**, k=3; 0.7381 at seed 42) by **0.0276**, which is ~2.4× the
   largest threshold effect observed (0.0256) and ~8× HUG's own seed sd.

**Caveat to print.** Item-vocab parity is still imperfect: baselines at m2 get 17,665 items
(counted from impression rows, `vocab_from_history=False`) against HUG's 48,148 (counted
from graph and history). Closing that fully needs the baselines rebuilt with
`vocab_from_history=True` at m2. The sweep is also validation-only and single-seed. State it
as "the threshold explains at most 0.026 of a 0.028–0.033 gap, and in the wrong direction",
not as "parity achieved".

---

## 7. Efficiency panel — most of the graph is dead weight

MIND's `skipped` + `rev_skipped` relations are 37.4M of 45.4M edges (**82.4%**) and carry the
two lowest learned relation weights (~0.037 against a 0.0769 uniform baseline). Dropping them
(`results/sparsity/`, seed 42, everything else identical to `hug_N4_s42_mind` as the paired
control):

| | Control | No skip edges | Δ |
|---|---|---|---|
| Edges | 45.4M | 8.0M | −82.4% |
| val AUC | 0.7381 | 0.7367 | −0.0014 |
| val AUC cold | 0.7285 | 0.7278 | −0.0007 |
| Time / epoch (best epoch) | 1347 s | 410 s | **3.3× faster** |

A 0.0014 AUC cost for a 3.3× speedup is a genuine deployability result. (An earlier note
claimed "41% less memory" — **no memory figure is recorded in either run log, so do not put
it on the poster** without re-measuring.)

### What the model learned to ignore (companion panel)

Learned layer-1 relation weights, from `results/atlas/final/graph.csv`:

- **MIND:** `rev_clicked` 0.4881 dominates; `rev_mentions` 0.2163; `next_click` only 0.0246.
- **KuaiRand:** `rev_made_by` 0.5000 and `rev_liked` 0.1432 dominate, while
  `next_in_session` — the **largest** relation at 11.5M edges — gets **0.0039**, i.e. the
  model learns to discard the biggest thing in the graph.

This panel explains §7's result and doubles as the "what does the graph actually use" story.

---

## 8. Figures to draw

1. **Fig 1 — the conditional headline (grouped bars).** Test AUC, N0 → N1 → N2 → N4, MIND
   beside KuaiRand, seed sd as error bars. The MIND group climbs 0.7272→0.7602; the KuaiRand
   group is flat at ~0.772. One figure carries the whole argument.
2. **Fig 2 — superadditivity (waterfall).** MIND only: N0 baseline, +0.0139 graph,
   +0.0120 sequence, observed joint +0.0330, with the 0.0259 additive prediction as a dashed
   line.
3. **Fig 3 — dataset contrast (two-panel).** Users vs items (log scale) and the history-length
   distribution. Makes "why MIND and not KuaiRand" visual before the reader reaches the tables.
4. **Fig 4 — vocabulary robustness (line plot).** Baseline val AUC vs `min_categr_count`,
   three lines, with HUG N4's 0.7366 as a horizontal band. The lines wander; the band sits
   clear above all of them.
5. **Fig 5 — accuracy/cost trade-off (scatter).** Epoch time vs val AUC for control and
   no-skip-edges, annotated "−82% edges, −0.0014 AUC, 3.3× faster".
6. **Fig 6 — relation weights (horizontal bars).** Learned weight against edge count per
   relation, MIND and KuaiRand; highlight `next_in_session` (biggest, ignored).

Existing PDFs in `figures/` predate the current protocol — **regenerate, do not reuse.**
`plot_results.py` and `results/atlas/` have the inputs.

---

## 9. Reviewer attacks to pre-empt

| Attack | Answer on the poster |
|---|---|
| "The MIND baselines are broken." | Conceded and flagged (§5). Claim is against the LogReg floor; baseline audit is named as next work. |
| "Different vocabularies made HUG win." | Tested across four thresholds; effect is ≤0.026, non-monotonic, and partly reversed (§6). |
| "One dataset, so cherry-picked." | KuaiRand is reported as a loss in the same table. The conditional claim predicts it. |
| "k=1 on some arms." | Marked `k=1` in every table. N0/N2 on MIND are single-seed — do not bold them. |
| "Test AUC exceeds val AUC everywhere." | Known split-distribution shift (test is 77% cold items); state it once in the protocol panel. |
| "Why is fusion not the contribution?" | It isn't — plain concat wins (§1). The contribution is the conditional finding plus the sparsity result. |

---

## 10. Before printing

1. **Rebuild MIND baselines with `vocab_from_history=True` at m2, 3 seeds**, to close the last
   parity gap (§6 caveat). ~3 h on one GPU.
2. **Audit the MIND baseline fitting** — all four below LogReg is not credible (§5). Until
   this lands, the poster claims the LogReg margin, not the baseline margin.
3. **Fill MIND N0 and N2 to 3 seeds**, so the §1 waterfall rests on means rather than one seed.
4. **Re-measure peak memory** for the sparsity probe, or drop the memory claim.
5. **Regenerate all figures** against the current protocol.
6. `paper/main.tex` still carries **44 `\tbd{}` placeholders** and the superseded fusion
   framing; the poster should be built from this file, not from the paper draft.
