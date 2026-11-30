# Architect state: where the WWW'27 work stands

Read this first when resuming. Update it at the end of each session.

## As of 2026-11-30 (supersedes every section below where they differ)

- **No code or method work since 2026-11-03.** The WWW'27 deadline (10-25) passed; `paper/main.tex`
  still carries 44 `\tbd{}` and a fusion framing the runs contradict. The 152-job heavy queue
  finished 10-12 (done=144 skipped=4 failed=2 blocked=2); a 5-job N4 seed top-up finished 11-03.
  No jobs running.
- **The MIND vocabulary confound is settled — it is NOT the explanation.** The 11-27 sweep
  (`results/vocab_sweep/`, seed 42, val only) varies `min_categr_count ∈ {2,5,10,20}` with every
  tuned hyperparameter fixed. The threshold moves baseline val AUC by ≤0.0256, **non-monotonically**,
  and for FiGNN the larger vocabulary is *worse* (0.6599 at m2 vs 0.6855 at m20). The best cell in
  the sweep (TransAct m10, 0.7090) still trails HUG N4 (0.7366, k=3) by 0.0276. Residual gap:
  baselines at m2 get 17,665 items vs HUG's 48,148, so full parity still needs
  `vocab_from_history=True` at m2.
- **The real problem on MIND is baseline fitting, not vocabulary.** All four tuned deep baselines
  score *below* a 13-feature logistic regression on the same features (LogReg 0.7142 val vs WuKong
  0.7024, TransAct 0.7024, FiGNN 0.6827, DCNv2 0.6660; DCNv2 is also below `item_ctr_known` alone at
  0.6969). HUG N4 clears the LogReg floor by +0.0224 — that is the only MIND margin that does not
  depend on the baseline pipeline. **My call: claim the LogReg margin, audit the baselines before
  claiming anything over them.**
- **Fusion is not the contribution.** On MIND plain concat (N4, 0.7602 test) beats evidence-gated
  (0.7563), MISA (0.7292) and sparse codes (0.7052). The paper's framing must be rewritten around
  the conditional graph finding plus the sparsity result.
- **Defensible headline:** the graph pays off where the matrix is sparse and items turn over
  (MIND N0→N4 +0.0330 test, superadditive over graph-only +0.0139 and sequence-only +0.0120) and not
  otherwise (KuaiRand N0→N4 +0.0013, whole HUG family inside a 0.003 band below every baseline).
- **Deployability result:** dropping MIND's `skipped`/`rev_skipped` edges (82.4% of 45.4M) costs
  0.0014 val AUC and is 3.3× faster per epoch (1347s → 410s). The old "41% less memory" claim is
  **unverified** — no memory figure is in either run log.
- **At-risk artifacts rescued into the repo** (`results/`): the 11-04 data atlas (builder + 19 CSVs,
  was only in a `/tmp` scratchpad), the vocab sweep, and the sparsity probe. `~/HUG-heavy/runs/`
  remains untracked and is still the only home for checkpoints and prediction dumps.
- **Next, in order:** (1) MIND baselines at m2 with `vocab_from_history=True`, 3 seeds; (2) audit
  MIND baseline fitting; (3) MIND N0/N2 to 3 seeds; (4) regenerate figures; (5) rewrite the paper
  framing. See `docs/POSTER.md` §10.

## As of 2026-10-09 13:00 EDT (supersedes the 10-06 section below where they differ)

- **Stage 1a (KuaiRand tuning) done 10-07**, best val AUC: DCNv2 0.7912, FiGNN 0.7912, N1 0.7812,
  N4 0.7777. TransAct (0.7745) and WuKong (0.6677) were invalid: label leak through history ids
  in the shared item vocabulary. Fixed in `1a2ffc3` (`--vocab-from-history 0`, only their 42 job
  hashes change); leaky tunings archived in `~/HUG-heavy/runs/heavy/archive_leaky_vocab_20261009/`.
- **D1 (history used?)**: yes. Cross-row history shuffle costs 0.012 (N1) / 0.022 (N4) val AUC;
  zeroing N4's graph output costs 0.056. Not a sequence-encoder bug. `~/HUG/runs/dev/d1/`.
- **05b probe passed**: P2 (sparse + dense skip) within 0.003 of max(concat, evgate) at epoch 3
  and at epoch 1; dense skip on for sparse/misa (`79f355f`). See `specs/05b-fusion-fixes-results.md`.
  KuaiRand Stage 1b drops `gate` and `moe` (compute).
- **Running (brains, tmux `heavy`)**: `~/HUG-heavy` at `6cfc0d3`,
  `runs/heavy/launch_stage1_close.sh` over `runs/heavy/stage1_close.jobs`: 152 jobs = every
  KuaiRand + MIND job (Stage 1, fusion, final_eval) except gate/moe. Light jobs pack first. After a
  reboot, rerun the launcher in tmux; finished jobs are skipped by hash.
- **idea A100**: port check green (N4 1-epoch 0.7725 vs 0.7720). Told to pull, finish the ZhihuRec
  smoke (N0/N1/N4, baseline smokes, dry run) and launch the ZhihuRec queue if green.
- **Still open**: N4 < N1 on KuaiRand after tuning; MIND/ZhihuRec decide whether the graph view
  helps under cold start. Then aggregate and fill `paper/` `\tbd{}`.

## As of 2026-10-06 22:15 EDT

**Deadlines:** abstract 2026-10-18, paper 2026-10-25 (WWW'27, User Modeling track; draft in
`paper/`).

### Sessions and machines
| Who | Where | Role |
|---|---|---|
| Architect (Claude) | brains | specs, review, decisions. Doesn't write method code |
| Coding agent (Claude) | brains, `~/HUG` + `~/HUG-spec06` | implements specs; dev runs on cuda:1 only |
| Idea agent (Claude) | idea cluster, A100 80GB | ZhihuRec site + Spec 05b probe. Prompt: `docs/idea-agent-prompt.md` |

Repo: `git@github.com:brains-group/HUG.git` (formerly GCIC), branch
`docs/technical-report-and-revision-plan`, HEAD `49f3502` + this file.

### Running
- **KuaiRand Stage 1a**: tmux `heavy` on brains, pinned worktree `~/HUG-heavy` (commit
  `3d6142b`), started 19:47. Status: `~/HUG-heavy/runs/heavy/status.json`, `queue.log`,
  `launcher.log`. If the machine reboots: `tmux new -s heavy -c ~/HUG-heavy
  'scripts/launch_stage1a.sh; exec bash'` (finished jobs and trials are skipped).
  - `tune_hug_N1` done: best val AUC **0.7812** (trial 03: emb 32, min_id_count 10, seq_layers 2,
    dropout 0.1).
  - `tune_hug_N4`: 12 trials at ~1.5 h each (30 min/epoch, best epoch is always 1, patience 2);
    ETA about **2026-10-07 15:00**. Trial 00: 0.7735.
  - Baseline tunings (TransAct, WuKong, FiGNN, DCNv2) are running on GPU1 (packed).
- **Spec 05b probe**: idea A100, 4 runs × 3 epochs (P1 sparse, P2 sparse + dense skip,
  P0 concat, P3 evgate), ~6–8 h. Output: `runs/probe05b/summary.txt` on idea. The decision
  rule is in `docs/specs/05b-fusion-fixes.md`.
- **Coding agent**: MIND dry run (Spec 06 item 5), then D1 (does `--eval-history-shuffle` hurt
  tuned N1 on KuaiRand?) and D2 (MIND 1-epoch N0/N1; N4 is done: 0.7262, 23 min/epoch,
  7.9 GB). Results go into `docs/specs/06-datasets-results.md`.
- **Idea agent, after the probe**: ZhihuRec smoke, including 1-epoch N0/N1/N4 with cold/warm
  buckets.

### The open problem (top priority)
On KuaiRand-1K (1-epoch dev arms, `~/HUG/runs/dev/arms`): N0 (IDs + context) 0.7781 = N1
(+ sequence) 0.7780 > N2 (graph only) 0.7735 > N3 0.7723 ≈ N4 (dual view) 0.7720 ≫ N4-frozen
0.7261. The graph costs about 0.006 everywhere, **including cold items**. Every model peaks at
epoch 1. Spec 03's pre-registered rules fire: "N4 ≈ N1 → stop and rethink" and
"N0 ≥ N1 → debug the sequence encoder/history". Spec 05's fusion smoke: sparse 0.742 vs
concat 0.7725 (fixed in 05b; the probe is pending).

**Stage 1b (fusion tuning, ~100 GPU-h) is on hold** until the dual-view premise is checked.

### Decision due ~2026-10-07 afternoon
Inputs:
- tuned N4 vs tuned N1 on KuaiRand;
- D1 (is the history used at all?);
- MIND and ZhihuRec N0/N1/N4 at 1 epoch (does the graph help where cold start is severe:
  MIND 77% unseen test items, ZhihuRec 67% unseen test users?);
- the 05b probe.

Possible outcomes to weigh then:
1. The graph helps on MIND/ZhihuRec but not KuaiRand. Keep the dual view and say where it
   helps; fusion has to guarantee ≥ the best single view.
2. The graph helps nowhere. The dual-view + fusion framing fails; pick a new framing before
   Oct 18 (e.g. the causal protocol / evidence-adaptive fusion as an analysis contribution).
3. D1 shows the history is unused. That's a bug, so fix it before reading anything else.

Then set the Stage 1b budgets (KuaiRand) and decide where MIND runs (it's light: 7.9 GB, so it
can share a GPU).

### Budgets and compute notes
- Each KuaiRand N4-sized job ≈ 30 min/epoch on a shared H100, 38.4 GB peak. Since every model
  peaks at epoch 1, patience 2 spends 2 of every 3 epochs confirming the stop. Consider
  patience 1 for Stage 1b, for all models.
- MIND N4: 23 min/epoch, 7.9 GB. ZhihuRec: unknown (idea).
- Stage 1a dropped emb_dim 128 (OOM) and uses 12 trials per model (`0155b4d`).

### Specs
01–04 done. 05 done, plus 05b (fixes) implemented with the probe pending. 06 implemented; its
GPU smoke is partly done. Results docs: `docs/specs/*-results.md`.
