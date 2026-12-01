#!/usr/bin/env python
"""Poster/deck figures for HUG, built against the current protocol.

Every number is read from a committed source, or carried in SPARSITY below with
its source named. The PDFs in top-level figures/ and Plots/ predate this
protocol -- see docs/POSTER.md §8 -- and these replace them.

Sources
  results/atlas/final/ladder.csv     arms, baselines, LogReg ladder  (F1 F2 F3)
  results/atlas/final/graph.csv      per-relation edges + learned weights (F6)
  results/atlas/final/features.csv   single-feature AUCs (F3 annotation)
  results/vocab_sweep/summary.csv    min_categr_count sweep (F4)
  results/sparsity/hug.log           no-skip-edges probe (F5)
  ~/HUG-heavy/runs/heavy/hug_N4_s42_mind/hug.log   paired control (F5)

Run:  python results/figures/make_poster_figures.py
Out:  results/figures/out/*.png (300 dpi, for slides) and *.pdf (vector)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- design tokens
# Palette slots and the ordinal ramp are from the data-viz reference palette and
# were run through scripts/validate_palette.py: the categorical trio passes
# all-pairs (worst CVD dE 12.6, normal-vision 23.0) and the blue ramp passes the
# ordinal gate. Four light-mode slots sit under 3:1 on white, so the relief rule
# applies -- every mark in these figures carries a visible direct label.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LT = "#84b9f3"
INK, INK2, INK3 = "#191919", "#666666", "#9c9c9c"
MUTE = "#c3c3c3"          # de-emphasis fill
GRID = "#ececec"
SURF = "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#d4d4d4", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "grid.linestyle": "-",           # solid: dashed gridlines read as data
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9,
    "figure.dpi": 110,
})

def save(fig, stem):
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.18, **kw)
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf")

def note(fig, text):
    fig.text(0.0, -0.035, text, ha="left", va="top", fontsize=7.6, color=INK2, wrap=True)

# ---------------------------------------------------------------------- the data
ladder = pd.read_csv(RESULTS / "atlas/final/ladder.csv")
graph  = pd.read_csv(RESULTS / "atlas/final/graph.csv")
feats  = pd.read_csv(RESULTS / "atlas/final/features.csv")
sweep  = pd.read_csv(RESULTS / "vocab_sweep/summary.csv")

def arm(ds, key, col):
    return ladder.loc[(ladder.dataset == ds) & (ladder.key == key), col].iloc[0]

# Paired sparsity probe. Both runs select epoch 2; seed 42; MIND; identical
# config apart from dropping skipped/rev_skipped. Times are that epoch's wall
# clock from each hug.log. No memory figure was recorded in either log, so no
# memory claim appears in this figure.
SPARSITY = {
    "control": {"edges_m": 45.44, "sec": 1347, "val_auc": 0.7381, "val_cold": 0.7285},
    "noskip":  {"edges_m":  8.02, "sec":  410, "val_auc": 0.7367, "val_cold": 0.7278},
}

ARMS = [("n0", "N0\nIDs + ctx"), ("n1", "N1\n+ sequence"),
        ("n2", "N2\n+ graph"), ("n4", "N4\nboth views")]

# =============================================================== F1 — headline
# The conditional claim. Dot plot, not bars: the differences are ~0.003-0.03 AUC
# and a truncated bar baseline would overstate them. Position encodes, length
# does not. Both panels share one y axis -- that shared scale IS the argument.
def f1():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), sharey=True)
    for ax, ds in zip(axes, ["MIND", "KuaiRand-1K"]):
        ys  = [arm(ds, k, "test_auc") for k, _ in ARMS]
        sds = [arm(ds, k, "test_auc_sd") for k, _ in ARMS]
        ns  = [arm(ds, k, "seeds") for k, _ in ARMS]
        xs  = np.arange(len(ARMS))
        for x, y, sd, n in zip(xs, ys, sds, ns):
            is_full = x == 3
            c = BLUE if is_full else MUTE
            if not np.isnan(sd):
                ax.errorbar(x, y, yerr=sd, color=c, elinewidth=2,
                            capsize=5, capthick=2, zorder=2)
            ax.plot([x], [y], "o", ms=11, color=c, mec=SURF, mew=2, zorder=3)
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                        xytext=(0, 15 if not np.isnan(sd) else 13),
                        ha="center", fontsize=9.5, color=INK,
                        fontweight="bold" if is_full else "normal")
            if n == 1:
                ax.annotate("k=1", (x, y), textcoords="offset points",
                            xytext=(0, -20), ha="center", fontsize=8, color=INK3)
        # N0 level, carried across the panel: the climb is read against it
        ax.axhline(ys[0], color=INK3, lw=1.1, ls=(0, (2, 3)), zorder=1)
        ax.annotate("N0 level", (-0.45, ys[0]), textcoords="offset points",
                    xytext=(0, -5), ha="left", va="top", fontsize=8, color=INK3)
        delta = ys[3] - ys[0]
        tag = ("adding the graph is worth nothing here\n(inside seed noise)"
               if abs(delta) < 0.005 else "adding both views to the same backbone")
        ax.annotate(f"N0 → N4   {delta:+.4f}\n{tag}", (0.98, 0.04),
                    xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=9.5, color=BLUE if abs(delta) >= 0.005 else INK2,
                    fontweight="bold" if abs(delta) >= 0.005 else "normal")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in ARMS], fontsize=8.6)
        ax.set_xlim(-0.55, 3.55)
        ax.set_title(ds, fontsize=12, fontweight="bold", pad=10, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test AUC")
    axes[0].set_ylim(0.7175, 0.7855)
    fig.suptitle("The graph pays off where the matrix is sparse — and not otherwise",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.045)
    note(fig, "Dot = mean test AUC over seeds {42,43,44}; whiskers = ±1 sd. Arms marked k=1 are single-seed and carry no sd. "
              "Shared truncated y axis (0.5 = chance); position encodes value, so no bar length is implied. "
              "Source: results/atlas/final/ladder.csv")
    save(fig, "f1_conditional_headline")

# ========================================================= F2 — superadditivity
def f2():
    ds = "MIND"
    n0, n1, n2, n4 = (arm(ds, k, "test_auc") for k in ("n0", "n1", "n2", "n4"))
    d_graph, d_seq = n2 - n0, n1 - n0
    additive = n0 + d_graph + d_seq
    excess = n4 - additive
    floor = 0.7225

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bars = [
        ("N0\nIDs + context", floor, n0 - floor, MUTE, f"{n0:.4f}", False),
        ("+ graph\n(N2 − N0)", n0, d_graph, BLUE, f"{d_graph:+.4f}", True),
        ("+ sequence\n(N1 − N0)", n0 + d_graph, d_seq, BLUE, f"{d_seq:+.4f}", True),
        ("superadditive\nexcess", additive, excess, AQUA, f"{excess:+.4f}", True),
        ("N4 observed\ngraph + sequence", floor, n4 - floor, BLUE, f"{n4:.4f}", False),
    ]
    for i, (lbl, base, h, c, txt, is_delta) in enumerate(bars):
        ax.bar(i, h, bottom=base, width=0.56, color=c,
               edgecolor=SURF, linewidth=2, zorder=3)
        ax.annotate(txt, (i, base + h), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=10, color=INK,
                    fontweight="bold" if not is_delta else "normal")
    # connectors
    for i, (_, base, h, *_r) in enumerate(bars[:-1]):
        ax.plot([i + 0.28, i + 1 - 0.28], [base + h, base + h],
                color=INK3, lw=1, zorder=2)
    ax.axhline(additive, color=INK2, lw=1.4, ls=(0, (5, 3)), zorder=4)
    ax.annotate(f"additive prediction  {additive:.4f}\nif the views were independent",
                (-0.44, additive + 0.0012), ha="left", va="bottom", fontsize=8.8, color=INK2)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylim(floor, 0.7685)
    ax.set_ylabel("Test AUC")
    ax.set_xlim(-0.55, 4.6)
    ax.grid(axis="x", visible=False)
    fig.suptitle("The two views are complementary, not redundant (MIND)",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    ax.set_title(f"together they are worth {n4-n0:+.4f}, more than the {d_graph+d_seq:+.4f} "
                 f"their separate gains predict",
                 fontsize=10, color=INK2, loc="left", pad=8)
    note(fig, "First and last bars are levels (N0 and N4); the three middle bars float, so each one's HEIGHT is its increment. Axis truncated at 0.7225. "
              "N0 and N2 are single-seed (k=1), so the two component gains rest on one seed each — filling them to 3 seeds is open work (POSTER.md §10). "
              "Source: results/atlas/final/ladder.csv")
    save(fig, "f2_superadditivity_mind")

# ============================================================ F3 — LogReg floor
def f3():
    ds = "MIND"
    rows = ladder[(ladder.dataset == ds) & (ladder.family.isin(["HUG", "Baseline"]))]
    rows = rows.sort_values("val_auc")
    lr = arm(ds, "lr_all_cross", "val_auc")
    ctr = feats.loc[(feats.dataset == ds) & (feats.key == "item_ctr_known"), "auc"].iloc[0]
    n4 = arm(ds, "n4", "val_auc")

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    x0 = 0.50
    for i, r in enumerate(rows.itertuples()):
        c = BLUE if r.family == "HUG" else ORANGE
        ax.barh(i, r.val_auc - x0, left=x0, height=0.62, color=c,
                edgecolor=SURF, linewidth=2, zorder=3)
        ax.annotate(f"{r.val_auc:.4f}", (r.val_auc, i), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=9.5, color=INK,
                    fontweight="bold" if r.key == "n4" else "normal")
    top = len(rows) - 0.5
    ax.axvline(lr, color=INK, lw=1.6, ls=(0, (5, 3)), zorder=5)
    ax.annotate(f"logistic regression floor  {lr:.4f}\n13 features + user×item crosses",
                (lr - 0.003, top + 1.05), ha="right", va="center",
                fontsize=9, color=INK, fontweight="bold")
    ax.axvline(ctr, color=INK3, lw=1.2, zorder=4)
    ax.annotate(f"one feature,\nitem CTR  {ctr:.4f}", (ctr - 0.003, top + 0.3),
                ha="right", va="center", fontsize=8.4, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows.model, fontsize=9.5)
    ax.set_xlim(x0, 0.7595)
    ax.set_ylim(-2.85, top + 1.55)
    ax.set_xlabel("Validation AUC")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["HUG arms", "Tuned deep baselines"],
              loc="lower left", bbox_to_anchor=(0.0, 0.008), ncol=2)
    ax.annotate(f"HUG N4 clears the floor by {n4-lr:+.4f}\nthe one MIND margin that does not\ndepend on the baseline pipeline",
                (0.7585, -1.45), ha="right", va="center",
                fontsize=9, color=BLUE, fontweight="bold")
    fig.suptitle("Honesty panel: all four tuned baselines fall below a linear model",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    ax.set_title("a deep model losing to logistic regression on its own inputs is a fitting failure, not a finding",
                 fontsize=10, color=INK2, loc="left", pad=8)
    note(fig, "Validation AUC, MIND. Bars start at 0.50 (chance), so bar length is proportional to AUC above chance. "
              "Until the baseline fitting is audited, the defensible MIND claim is the margin over this floor — not the margin over the baselines. "
              "Source: results/atlas/final/ladder.csv, results/atlas/final/features.csv")
    save(fig, "f3_logreg_floor_mind")

# ======================================================== F4 — vocab robustness
def f4():
    order = [20, 10, 5, 2]                       # increasing vocabulary →
    models = ["DCNv2", "FiGNN", "TransAct"]
    colors = {"DCNv2": BLUE, "FiGNN": ORANGE, "TransAct": AQUA}
    n4 = arm("MIND", "n4", "val_auc")

    fig, ax = plt.subplots(figsize=(9.0, 5.1))
    xs = np.arange(len(order))
    for m in models:
        sub = sweep[sweep.model == m].set_index("min_categr_count").loc[order]
        ax.plot(xs, sub.val_auc.values, "-o", color=colors[m], lw=2,
                ms=8, mec=SURF, mew=2, zorder=3, label=m)
        ax.annotate(m, (xs[-1] + 0.08, sub.val_auc.values[-1]), va="center",
                    fontsize=10, color=colors[m], fontweight="bold")
    ax.axhline(n4, color=INK, lw=1.8, ls=(0, (5, 3)), zorder=4)
    ax.annotate(f"HUG N4   {n4:.4f}  (k=3)", (-0.42, n4), textcoords="offset points",
                xytext=(0, 6), va="bottom", ha="left",
                fontsize=10, color=INK, fontweight="bold")
    best = sweep[sweep.model.isin(models)].val_auc.max()
    bx = order.index(int(sweep.loc[sweep.val_auc == best, "min_categr_count"].iloc[0]))
    ax.annotate("", xy=(bx, n4), xytext=(bx, best),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.3))
    ax.annotate(f"{n4-best:+.4f}\nstill unexplained", (bx - 0.08, (n4 + best) / 2),
                ha="right", va="center", fontsize=9, color=INK2)
    ax.annotate(f"best baseline cell in the whole sweep: TransAct m=10, {best:.4f}",
                (bx, best), textcoords="offset points", xytext=(14, 12),
                ha="left", fontsize=8.6, color=AQUA)
    items = sweep.drop_duplicates("min_categr_count").set_index("min_categr_count").loc[order, "items"]
    ax.set_xticks(xs)
    ax.set_xticklabels([f"m={m}\n{int(it):,} items" for m, it in zip(order, items)], fontsize=9)
    ax.set_xlim(-0.45, len(order) - 0.45)
    ax.set_xlabel("min_categr_count  →  larger item vocabulary", labelpad=8)
    ax.set_ylabel("Validation AUC")
    ax.set_ylim(0.650, 0.7465)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3)
    fig.suptitle("The vocabulary confound, tested and refuted",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    ax.set_title("the effect is non-monotonic, and for FiGNN it runs the wrong way — a bigger vocabulary is worse",
                 fontsize=10, color=INK2, loc="left", pad=8)
    note(fig, "Every tuned hyperparameter held at the tuner's best.yaml; only min_categr_count varies. Seed 42, validation only. "
              "Item-vocab parity is still imperfect: baselines at m=2 get 17,665 items against HUG's 48,148, so read this as "
              "\"the threshold explains at most 0.026 of the gap, and in the wrong direction\", not as parity achieved. "
              "Source: results/vocab_sweep/summary.csv")
    save(fig, "f4_vocab_robustness")

# =========================================================== F5 — efficiency
def f5():
    c, nk = SPARSITY["control"], SPARSITY["noskip"]
    panels = [
        ("Graph edges", "millions of edges", c["edges_m"], nk["edges_m"], 0,
         lambda v: f"{v:.1f}M", "−82.4%\nof the graph"),
        ("Time per epoch", "seconds", c["sec"], nk["sec"], 0,
         lambda v: f"{v:,.0f} s", f"{c['sec']/nk['sec']:.1f}× faster"),
        ("Validation AUC", "AUC", c["val_auc"], nk["val_auc"], 0.50,
         lambda v: f"{v:.4f}", f"{nk['val_auc']-c['val_auc']:+.4f}".replace("-", "−") + "\n(seed sd ≈ 0.0024)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.7))
    for ax, (title, ylab, v_ctl, v_nk, base, fmt, tag) in zip(axes, panels):
        for i, (v, col, lbl) in enumerate([(v_ctl, BLUE_LT, "all edges"),
                                           (v_nk, BLUE, "skip edges dropped")]):
            ax.bar(i, v - base, bottom=base, width=0.56, color=col,
                   edgecolor=SURF, linewidth=2, zorder=3, label=lbl)
            ax.annotate(fmt(v), (i, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=10.5, color=INK, fontweight="bold")
        top = base + (max(v_ctl, v_nk) - base) * 1.30
        ax.set_ylim(base, top)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["all\nedges", "skip edges\ndropped"], fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.grid(axis="x", visible=False)
        ax.annotate(tag, (0.5, base + (max(v_ctl, v_nk) - base) * 1.13),
                    ha="center", va="center", fontsize=9.5, color=INK2)
    axes[2].set_xlabel("bars start at 0.50 = chance, so this really is unchanged",
                       fontsize=8.4, color=INK2, labelpad=8)
    fig.suptitle("82% of MIND's graph is dead weight — dropping it costs 0.0014 AUC and runs 3.3× faster",
                 x=0.0, ha="left", fontsize=13, fontweight="bold", y=1.035)
    note(fig, "Paired runs, seed 42, MIND, epoch 2 selected in both; identical config apart from dropping the skipped/rev_skipped relations "
              "(37.4M of 45.4M edges), which carry the two lowest learned relation weights. "
              "No peak-memory figure was recorded in either run log, so no memory saving is claimed here. "
              "Source: results/sparsity/hug.log and runs/heavy/hug_N4_s42_mind/hug.log")
    save(fig, "f5_efficiency_tradeoff")

# ======================================================= F6 — relation weights
def f6():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
    import matplotlib.transforms as mtransforms
    label_sets = {
        "MIND": {"rev_clicked": (11, 6), "rev_mentions": (11, 5), "clicked": (11, 6),
                 "rev_in_subcategory": (-11, 5), "next_click": (11, -4)},
        "KuaiRand-1K": {"rev_made_by": (-12, 5), "rev_liked": (11, 5), "clicked": (11, 5)},
    }
    # the hero is what the model threw away: both skip relations on MIND,
    # the single biggest relation on KuaiRand
    hero = {"MIND": {"skipped", "rev_skipped"}, "KuaiRand-1K": {"next_in_session"}}
    callout = {
        "MIND": ("skipped + rev_skipped\n37.4M edges = 82% of the graph,\nand the two lowest weights in the model", 2.2e3, 0.40),
        "KuaiRand-1K": ("next_in_session\nthe single biggest relation in the graph\n(11.5M edges) gets 0.0039", 1.4e4, 0.40),
    }
    for ax, ds in zip(axes, ["MIND", "KuaiRand-1K"]):
        sub = graph[graph.dataset == ds]
        uniform = 1.0 / len(sub)
        for r in sub.itertuples():
            big = r.relation in hero[ds]
            named = r.relation in label_sets[ds]
            col = ORANGE if big else (BLUE if named else MUTE)
            ax.plot(r.edges, r.w_layer1, "o", ms=12 if big else 9, color=col,
                    mec=SURF, mew=2, zorder=4 if big else 3)
        for rel, (dx, dy) in label_sets[ds].items():
            r = sub[sub.relation == rel].iloc[0]
            ax.annotate(rel, (r.edges, r.w_layer1), textcoords="offset points",
                        xytext=(dx, dy), ha="left" if dx > 0 else "right",
                        fontsize=8.6, color=INK)
        hr = sub[sub.relation.isin(hero[ds])]
        txt, tx, ty = callout[ds]
        ax.annotate(txt, xy=(hr.edges.max(), hr.w_layer1.max()), xytext=(tx, ty),
                    ha="left", va="bottom", fontsize=8.8, color=ORANGE,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3,
                                    connectionstyle="arc3,rad=-0.15"))
        ax.set_xscale("log")
        ax.set_xlim(sub.edges.min() * 0.3, 2.2e8)
        ax.axhline(uniform, color=INK3, lw=1.2, ls=(0, (5, 3)), zorder=2)
        ax.annotate(f"uniform {uniform:.4f}", (0.015, uniform),
                    xycoords=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
                    va="bottom", ha="left", fontsize=8.2, color=INK2)
        ax.set_xlabel("Edges in the relation (log scale)")
        ax.set_ylim(-0.04, 0.60)
        ax.set_title(f"{ds} — {len(sub)} relations", fontsize=11.5,
                     fontweight="bold", loc="left", pad=8)
        ax.grid(axis="x", visible=True)
    axes[0].set_ylabel("Learned layer-1 relation weight")
    fig.suptitle("What the model learned to ignore: edge count does not buy relevance",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.035)
    note(fig, "Learned per-relation scalar weights at layer 1, at each dataset's selected epoch (epoch 2). Orange marks the\n"
              "largest relation in each graph; the dashed line is the weight every relation would carry if the model treated\n"
              "them all alike. Source: results/atlas/final/graph.csv")
    save(fig, "f6_relation_weights")


# ===================================== F7 — why KuaiRand alone could not answer it
def f7():
    hist = pd.read_csv(RESULTS / "atlas/out/history_buckets.csv")
    cold = pd.read_csv(RESULTS / "atlas/out/cold_buckets.csv")
    splits = pd.read_csv(RESULTS / "atlas/final/splits.csv")
    tr = splits[splits.split == "train"].set_index("dataset")
    ds_order = ["MIND", "KuaiRand-1K"]
    cols = {"MIND": BLUE, "KuaiRand-1K": ORANGE}

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6),
                             gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.28})

    # (a) scale: the two datasets sit on opposite sides of both axes
    ax = axes[0]
    for row, field in [(1, "users"), (0, "items")]:
        vals = [tr.loc[d, field] for d in ds_order]
        ax.plot(vals, [row + 0.16, row - 0.16], color=MUTE, lw=1.5, zorder=1)
        for j, ds in enumerate(ds_order):
            y = row + (0.16 if j == 0 else -0.16)
            ax.plot([vals[j]], [y], "o", ms=11, color=cols[ds], mec=SURF, mew=2, zorder=3)
            ax.annotate(f"{int(vals[j]):,}", (vals[j], y), textcoords="offset points",
                        xytext=(12, 0), va="center", fontsize=9.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(300, 2.5e7)
    ax.set_ylim(-0.75, 1.75)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Items", "Users"], fontsize=10.5)
    ax.set_xlabel("count in the training split (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Scale: opposite on both axes", fontsize=11,
                 fontweight="bold", loc="left", pad=8)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=cols[d]) for d in ds_order]
    ax.legend(handles, ds_order, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2)

    # (b) history saturation: the axis that actually separates them
    ax = axes[1]
    # the 0-step bucket is a 0.3% sliver on MIND and invisible on a stacked bar,
    # so it is folded into "under 10 steps" rather than drawn as a phantom segment
    buckets = [("under 10 steps", ["0", "1-9"]), ("10-49 steps", ["10-49"]),
               ("50 steps", ["50"])]
    ramp = ["#84b9f3", "#257de0", "#1757ac"]
    ht = hist[hist.split == "test"].set_index(["dataset", "bucket"])
    for i, ds in enumerate(ds_order):
        left = 0.0
        for (bname, keys), c in zip(buckets, ramp):
            w = sum(ht.loc[(ds, k), "share_of_rows"] for k in keys) * 100
            ax.barh(i, w, left=left, height=0.46, color=c,
                    edgecolor=SURF, linewidth=2, zorder=3)
            if w > 7:
                ax.annotate(f"{w:.0f}%", (left + w / 2, i), ha="center", va="center",
                            fontsize=10.5, color=SURF, fontweight="bold")
            left += w
    ax.set_yticks(range(len(ds_order)))
    ax.set_yticklabels(ds_order, fontsize=10.5)
    ax.set_xlim(0, 100); ax.set_ylim(-0.75, 1.75)
    ax.set_xlabel("share of test rows (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("History length: KuaiRand is saturated, MIND is not",
                 fontsize=11, fontweight="bold", loc="left", pad=8)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ramp]
    ax.legend(hs, [b for b, _ in buckets], loc="center left",
              bbox_to_anchor=(0.0, 0.5), ncol=3, fontsize=9)

    ct = cold[(cold.split == "test") & (cold.bucket == "0")].set_index("dataset")
    fig.suptitle("Why one dataset could not answer the question",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.11)
    fig.text(0.0, 1.025, "cold-item share of test rows is MATCHED — "
             f"MIND {ct.loc['MIND','share_of_rows']*100:.1f}%, KuaiRand {ct.loc['KuaiRand-1K','share_of_rows']*100:.1f}% — "
             "so item coldness cannot be what separates them",
             ha="left", va="top", fontsize=10, color=INK2)
    note(fig, "KuaiRand-1K is 994 users against 3.1M near-unique videos, and 99.9% of its test rows already carry a full 50-step\n"
              "history — the sequence model sees everything there is to see, leaving the graph nothing to add. MIND is the opposite.\n"
              "On KuaiRand alone, \"the method does not work\" and \"this dataset has no room for it\" are indistinguishable.\n"
              "Source: results/atlas/final/splits.csv, results/atlas/out/history_buckets.csv, results/atlas/out/cold_buckets.csv")
    save(fig, "f7_dataset_contrast")

# ===================================== F8 — what the graph is actually worth, two ways
def f8():
    groups = [("graph added to the ID + context backbone\n(N2 − N0)", "n2", "n0"),
              ("graph added to the sequence model\n(N4 − N1)", "n4", "n1")]
    ds_order = ["MIND", "KuaiRand-1K"]
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    width, xs = 0.30, []
    for i, (_, hi, lo) in enumerate(groups):
        for j, ds in enumerate(ds_order):
            d = arm(ds, hi, "test_auc") - arm(ds, lo, "test_auc")
            x = i + (j - 0.5) * width
            xs.append((x, ds, hi, lo, d))
            ax.bar(x, d, width=width * 0.88, color=BLUE if d > 0 else "#ec4647",
                   edgecolor=SURF, linewidth=2, zorder=3)
            ax.annotate(f"{d:+.4f}".replace("-", "−"), (x, d),
                        textcoords="offset points", xytext=(0, 7 if d > 0 else -17),
                        ha="center", fontsize=10.5, color=INK, fontweight="bold")
    # one uniform label band under the axis for every bar
    for x, ds, hi, lo, d in xs:
        sds = [arm(ds, k, "test_auc_sd") for k in (hi, lo)]
        tag = "both arms k=1\nno noise estimate" if all(np.isnan(v) for v in sds) \
              else f"seed sd up to\n{np.nanmax(sds):.4f}"
        ax.annotate(ds, (x, -0.055), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=9.5, color=INK, clip_on=False)
        ax.annotate(tag, (x, -0.105), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=8, color=INK2, clip_on=False)
    for i, (lbl, _, _) in enumerate(groups):
        ax.annotate(lbl, (i, 0.995), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=10, color=INK, fontweight="bold")
    ax.axhline(0, color=INK, lw=1.3, zorder=4)
    ax.set_xticks([])
    ax.set_ylim(-0.0075, 0.030)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("Change in test AUC from adding the graph")
    ax.grid(axis="x", visible=False)
    ax.annotate("KuaiRand: the graph adds nothing on top\nof the sequence model",
                (0.985, 0.33), xycoords="axes fraction", ha="right", va="center",
                fontsize=9, color="#ec4647", fontweight="bold")
    fig.suptitle("What the graph is worth, measured two ways",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    ax.set_title("the same component and the same code, opposite verdicts on the two datasets",
                 fontsize=10, color=INK2, loc="left", pad=22)
    note(fig, "Differences of arm means on test AUC. Where both arms are single-seed there is no noise estimate at all, and those "
              "bars must not be read as significant. Where seeds exist, the largest arm sd is shown as the scale of seed noise — "
              "it is not a confidence interval on the difference. Source: results/atlas/final/ladder.csv")
    save(fig, "f8_graph_gain_two_ways")

# ===================================== F9 — the method work, and what actually won
def f9():
    models = pd.read_csv(RESULTS / "atlas/out/models.csv")
    designed = ["HUG evidence-gated fusion", "HUG sparse fusion", "HUG MISA fusion"]
    winner = "HUG N4 (graph + sequence)"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0),
                             gridspec_kw={"wspace": 0.62})
    for ax, ds, xmax in zip(axes, ["MIND", "KuaiRand-1K"], [0.787, 0.800]):
        sub = models[(models.dataset == ds) &
                     (models.model.str.startswith("HUG"))].sort_values("test_auc")
        for i, r in enumerate(sub.itertuples()):
            c = BLUE if r.model == winner else (ORANGE if r.model in designed else MUTE)
            ax.barh(i, r.test_auc - 0.50, left=0.50, height=0.6, color=c,
                    edgecolor=SURF, linewidth=2, zorder=3)
            k1 = "  k=1" if r.seeds == 1 else ""
            ax.annotate(f"{r.test_auc:.4f}{k1}", (r.test_auc, i),
                        textcoords="offset points", xytext=(6, 0), va="center",
                        fontsize=9, color=INK,
                        fontweight="bold" if r.model == winner else "normal")
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([m.replace("HUG ", "") for m in sub.model], fontsize=9)
        ax.set_xlim(0.50, xmax)
        ax.set_ylim(-1.05, len(sub) - 0.25)
        ax.set_xlabel("Test AUC")
        ax.grid(axis="y", visible=False)
        ax.set_title(ds, fontsize=12, fontweight="bold", loc="left", pad=8)
    axes[0].annotate("plain concat beats every\ndesigned fusion head",
                     (0.985, 0.012), xycoords="axes fraction", ha="right", va="bottom",
                     fontsize=9, color=BLUE, fontweight="bold")
    kr = models[(models.dataset == "KuaiRand-1K") &
                (models.model.str.startswith("HUG")) &
                (models.model != "HUG N4, frozen graph")]
    span = kr.test_auc.max() - kr.test_auc.min()
    axes[1].annotate(f"the whole family spans just {span:.4f} AUC\n(frozen graph aside)",
                     (0.985, 0.012), xycoords="axes fraction", ha="right", va="bottom",
                     fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, MUTE)]
    fig.legend(handles, ["plain concatenation (N4)", "designed fusion heads", "ablations"],
               loc="upper left", bbox_to_anchor=(0.0, 1.015), ncol=3, fontsize=9.5)
    fig.suptitle("The method panel: four fusion designs were built, and the simplest one won",
                 x=0.0, ha="left", fontsize=13.5, fontweight="bold", y=1.08)
    note(fig, "Every HUG variant that was run, both datasets, bars from 0.50 = chance. On MIND plain concatenation beats all three "
              "designed fusion heads; on KuaiRand the family spans 0.0044 AUC end to end. This is why fusion is NOT presented as the "
              "contribution — the project's own runs contradict that framing. Arms marked k=1 are single-seed. "
              "Source: results/atlas/out/models.csv")
    save(fig, "f9_method_fusion_heads")

if __name__ == "__main__":
    print("building figures →", OUT)
    for fn in (f1, f2, f3, f4, f5, f6, f7, f8, f9):
        fn()
    print("done")
