"""Data atlas for HUG: KuaiRand-1K and MIND.

Label-based statistics are fit on train.csv and scored on valid.csv only.
Test is used for label-free counts (cold-item shares) and nothing else.
Writes small CSVs to OUT for the report.
"""
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
PROC = Path("/home/dasgua3/HUG/Baselines/data/processed")
HEAVY = Path("/home/dasgua3/HUG-heavy")
RUNS = HEAVY / "runs/heavy"
sys.path.insert(0, str(HEAVY / "Framework"))
M_SMOOTH = 20
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def te_fit(tr, cols, y="is_click"):
    g = tr.groupby(cols, observed=True)[y].agg(["sum", "count"])
    return g


def te_apply(g, df, cols, prior):
    key = df[cols] if isinstance(cols, list) else df[[cols]]
    j = key.merge(g, left_on=cols, right_index=True, how="left")
    s, c = j["sum"].fillna(0).to_numpy(), j["count"].fillna(0).to_numpy()
    return (s + M_SMOOTH * prior) / (c + M_SMOOTH), c


def auc(y, s):
    if len(np.unique(y)) < 2 or len(np.unique(s)) < 2:
        return 0.5
    return roc_auc_score(y, s)


def gauc(user, y, s):
    """Row-weighted mean of per-user AUC over users with both classes."""
    d = pd.DataFrame({"u": user, "y": y, "s": s})
    d["r"] = d.groupby("u")["s"].rank(method="average")
    g = d.groupby("u").agg(n=("y", "size"), p=("y", "sum"))
    rp = d[d.y == 1].groupby("u")["r"].sum()
    g = g.join(rp.rename("rp")).fillna({"rp": 0})
    g = g[(g.p > 0) & (g.p < g.n)]
    a = (g.rp - g.p * (g.p + 1) / 2) / (g.p * (g.n - g.p))
    return float(np.average(a, weights=g.n))


def oriented(y, s):
    """AUC of a raw numeric feature, flipped so the reported value is >= 0.5."""
    a = auc(y, s)
    return (a, 1) if a >= 0.5 else (1 - a, -1)


def lorenz(counts, name, ds, rows):
    c = np.sort(counts)[::-1]
    cum = np.cumsum(c) / c.sum()
    for p in [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100]:
        k = max(1, int(round(len(c) * p / 100)))
        rows.append({"dataset": ds, "entity": name, "top_pct": p, "share_of_rows": float(cum[k - 1])})


def best_epoch_weights(run):
    fm = json.load(open(RUNS / run / "final_metrics.json"))
    hist = fm["history"]
    be = fm.get("best_epoch")
    rec = next((h for h in hist if h.get("epoch") == be), None) or max(
        hist, key=lambda h: h.get("val", {}).get("auc", h.get("val_auc", 0)))
    return np.asarray(rec["relation_weights"]), be


# ─────────────────────────────────────────────────────────────────────────────
DATASETS = {
    "KuaiRand-1K": dict(
        dir="kuairand_1k_csv",
        user_cat=["user_id", "user_active_degree", "is_lowactive_period", "is_live_streamer",
                  "is_video_author", "follow_user_num_range", "fans_user_num_range",
                  "friend_user_num_range", "register_days_range"] + [f"onehot_feat{i}" for i in range(18)],
        item_cat=["video_id", "author_id", "music_id", "music_type", "upload_type", "primary_tag"],
        ctx_cat=["tab", "hour"],
        item_num=["duration_s", "global_cvr", "show_cnt_log", "play_cnt_log", "like_cnt_log",
                  "follow_cnt_log", "share_cnt_log", "comment_cnt_log"],
        cross=[["user_id", "author_id"], ["user_id", "primary_tag"], ["user_id", "music_type"]],
        bridge="author_id",
        hist_attr="author_id",
        suffix="",
    ),
    "MIND": dict(
        dir="mind_csv",
        user_cat=["user_id"],
        item_cat=["video_id", "category", "subcategory"],
        ctx_cat=["hour", "dow"],
        item_num=["item_shows_log", "item_clicks_log", "item_ctr_known"],
        cross=[["user_id", "category"], ["user_id", "subcategory"]],
        bridge="entity",
        hist_attr="subcategory",
        suffix="_mind",
    ),
}

FEATURE_LABELS = {
    "user_id": "User ID", "video_id": "Item ID", "author_id": "Author", "music_id": "Music track",
    "music_type": "Music type", "upload_type": "Upload type", "primary_tag": "Primary tag",
    "tab": "App tab", "hour": "Hour of day", "dow": "Day of week",
    "user_active_degree": "User activity level", "is_lowactive_period": "Low-activity period",
    "is_live_streamer": "Is live streamer", "is_video_author": "Is video author",
    "follow_user_num_range": "Follows (range)", "fans_user_num_range": "Fans (range)",
    "friend_user_num_range": "Friends (range)", "register_days_range": "Account age (range)",
    "duration_s": "Video duration", "global_cvr": "Item CVR so far", "show_cnt_log": "Item shows so far",
    "play_cnt_log": "Item plays so far", "like_cnt_log": "Item likes so far",
    "follow_cnt_log": "Item follows so far", "share_cnt_log": "Item shares so far",
    "comment_cnt_log": "Item comments so far", "category": "Category", "subcategory": "Subcategory",
    "item_shows_log": "Item shows so far", "item_clicks_log": "Item clicks so far",
    "item_ctr_known": "Item CTR so far", "entity": "Entities (mean)",
    "bucket_history_len": "History length",
}
for i in range(18):
    FEATURE_LABELS[f"onehot_feat{i}"] = f"User attr {i}"

split_rows, pop_rows, cold_rows, hist_rows, hour_rows = [], [], [], [], []
feat_rows, lr_rows, bridge_rows = [], [], []

for ds, cfg in DATASETS.items():
    d = PROC / cfg["dir"]
    stats = json.load(open(d / "split_stats.json"))
    for sp, v in stats["splits"].items():
        split_rows.append({"dataset": ds, "split": sp, "rows": v["rows"], "users": v["users"],
                           "items": v["videos"],
                           "click_rate": v["pos_rate"] if sp != "test" else None})

    cat_cols = cfg["user_cat"] + cfg["item_cat"] + cfg["ctx_cat"]
    keep = ["row_id", "is_click", "bucket_video_train_count", "bucket_coldwarm",
            "bucket_history_len"] + cat_cols + cfg["item_num"]
    log(ds, "reading train/valid/holdout")
    rd = lambda f, extra=(): pd.read_csv(d / f, usecols=keep + list(extra), engine="pyarrow")
    tr = rd("train.csv")
    va = rd("valid.csv", ["hist_video_ids"])
    ho = rd("holdout.csv")
    te = pd.read_csv(d / "test.csv", usecols=["bucket_video_train_count", "bucket_history_len"],
                     engine="pyarrow")
    for df in (tr, va, ho):
        for c in cat_cols:
            df[c] = df[c].astype(str)
    prior = tr.is_click.mean()
    log(ds, f"train {len(tr):,} valid {len(va):,} holdout {len(ho):,} test {len(te):,}")

    # popularity
    lorenz(tr.video_id.value_counts().to_numpy(), "items", ds, pop_rows)
    lorenz(tr.user_id.value_counts().to_numpy(), "users", ds, pop_rows)

    # cold buckets (label-free on test; click rate on valid only)
    for sp, df in (("valid", va), ("test", te)):
        for col, name in (("bucket_video_train_count", "item_train_count"),
                          ("bucket_history_len", "history_len")):
            vc = df[col].astype(str).value_counts(normalize=True)
            for b, share in vc.items():
                r = {"dataset": ds, "split": sp, "bucket": b, "share_of_rows": float(share)}
                if sp == "valid":
                    r["click_rate"] = float(df.loc[df[col].astype(str) == b, "is_click"].mean())
                (cold_rows if name == "item_train_count" else hist_rows).append(r)

    # hour of day (train)
    h = tr.groupby("hour").is_click.agg(["mean", "size"])
    for hr, row in h.iterrows():
        hour_rows.append({"dataset": ds, "hour": int(float(hr)), "click_rate": float(row["mean"]),
                          "share_of_rows": float(row["size"] / len(tr))})

    y = va.is_click.to_numpy()
    cold = (va.bucket_video_train_count.astype(str) == "0").to_numpy()
    warm = (va.bucket_video_train_count.astype(str) == ">=5").to_numpy()
    uv = va.user_id.to_numpy()

    def record(feat, group, kind, score, card=None, coverage=None):
        feat_rows.append({
            "dataset": ds, "feature": FEATURE_LABELS.get(feat, feat), "column": feat, "group": group,
            "kind": kind, "cardinality": card,
            "auc": round(auc(y, score), 4),
            "auc_cold": round(auc(y[cold], score[cold]), 4) if cold.sum() > 1000 else None,
            "auc_warm": round(auc(y[warm], score[warm]), 4) if warm.sum() > 1000 else None,
            "auc_within_user": round(gauc(uv, y, score), 4),
            "valid_coverage": coverage,
        })

    X_ho, X_va, groups = {}, {}, {}
    for grp, cols in (("user", cfg["user_cat"]), ("item", cfg["item_cat"]), ("context", cfg["ctx_cat"])):
        for c in cols:
            g = te_fit(tr, c)
            s_va, n_va = te_apply(g, va, c, prior)
            s_ho, _ = te_apply(g, ho, c, prior)
            record(c, grp, "categorical", s_va, card=int(tr[c].nunique()),
                   coverage=round(float((n_va > 0).mean()), 4))
            X_va[c], X_ho[c], groups[c] = s_va, s_ho, grp
    log(ds, "categoricals done")
    for c in cfg["item_num"]:
        a, sign = oriented(y, va[c].to_numpy())
        s = va[c].to_numpy() * sign
        record(c, "item", "numeric", s)
        X_va[c], X_ho[c], groups[c] = va[c].to_numpy(), ho[c].to_numpy(), "item"
    for c in ["bucket_history_len"]:
        g = te_fit(tr, c)
        s_va, _ = te_apply(g, va, c, prior)
        s_ho, _ = te_apply(g, ho, c, prior)
        record(c, "user", "categorical", s_va, card=int(tr[c].nunique()))
        X_va[c], X_ho[c], groups[c] = s_va, s_ho, "user"
    for cols in cfg["cross"]:
        name = " × ".join(FEATURE_LABELS[c] for c in cols)
        g = te_fit(tr, cols)
        s_va, n_va = te_apply(g, va, cols, prior)
        s_ho, _ = te_apply(g, ho, cols, prior)
        feat_rows_len = len(feat_rows)
        record("+".join(cols), "user × item", "categorical", s_va, card=int(len(g)),
               coverage=round(float((n_va > 0).mean()), 4))
        feat_rows[feat_rows_len]["feature"] = name
        X_va[name], X_ho[name], groups[name] = s_va, s_ho, "user × item"
    log(ds, "crosses done")

    # history affinity: share of the user's recent history sharing the candidate's attribute
    attr = cfg["hist_attr"]
    if ds == "KuaiRand-1K":
        vmap = pd.concat([tr[["video_id", attr]], va[["video_id", attr]]]).drop_duplicates("video_id") \
            .set_index("video_id")[attr]
    else:
        b = pickle.load(open(HEAVY / "cache/1k/datasets/mind_237c59db993aede0.pkl", "rb"))
        vmap = pd.Series(b.item_cat[attr].astype(str).to_numpy(),
                         index=np.arange(len(b.item_cat)).astype(str))
    hist = va.hist_video_ids.fillna("").astype(str).str.split()
    lens = hist.str.len().to_numpy()
    flat = pd.Series(np.concatenate(hist.to_numpy()) if lens.sum() else [], dtype=str)
    hattr = vmap.reindex(flat.to_numpy()).to_numpy()
    owner = np.repeat(np.arange(len(va)), lens)
    match = (hattr == va[attr].to_numpy()[owner]).astype(float)
    cnt = np.bincount(owner, weights=match, minlength=len(va))
    share = np.where(lens > 0, cnt / np.maximum(lens, 1), 0.0)
    hname = f"History share with same {FEATURE_LABELS[attr].lower()}"
    i0 = len(feat_rows)
    record("hist_affinity", "user × item", "numeric", share)
    feat_rows[i0]["feature"] = hname
    log(ds, "history affinity done")

    # bridges: entities (MIND) or author (KuaiRand) for cold items
    if ds == "MIND":
        ent_types = list(b.metadata_evidence_types)
        links = dict(zip(ent_types, b.metadata_links))
        it, en = links["entity"]
        ie = pd.DataFrame({"video_id": it.astype(str), "entity": en})
        # sanity: csv video ids are bundle item indices
        lab = b.inter.label[va.row_id.to_numpy()[:200000]]
        vid = b.inter.video[va.row_id.to_numpy()[:200000]]
        ok = bool((lab == y[:200000]).all() and (vid.astype(str) == va.video_id.to_numpy()[:200000]).all())
        log(ds, "csv↔bundle alignment ok:", ok)
        if ok:
            et = tr[["video_id", "is_click"]].merge(ie, on="video_id")
            ge = et.groupby("entity").is_click.agg(["sum", "count"])
            ge["te"] = (ge["sum"] + M_SMOOTH * prior) / (ge["count"] + M_SMOOTH)
            ie2 = ie.merge(ge[["te", "count"]], left_on="entity", right_index=True, how="left")
            per_item = ie2.groupby("video_id").agg(te=("te", "mean"), seen=("count", lambda s: s.notna().any()))
            j = va[["video_id"]].merge(per_item, left_on="video_id", right_index=True, how="left")
            s_va = j.te.fillna(prior).to_numpy()
            jh = ho[["video_id"]].merge(per_item, left_on="video_id", right_index=True, how="left")
            record("entity", "item", "categorical (multi-valued)", s_va, card=int(len(ge)),
                   coverage=round(float(j.seen.fillna(False).astype(bool).mean()), 4))
            X_va["entity"], X_ho["entity"], groups["entity"] = s_va, jh.te.fillna(prior).to_numpy(), "item"
            seen_bridge = j.seen.fillna(False).astype(bool).to_numpy()
            n_ent = ie.groupby("video_id").size()
            has_any = va.video_id.map(n_ent).fillna(0).to_numpy() > 0
            for lab_, m in (("all valid rows", np.ones(len(va), bool)), ("cold-item rows", cold)):
                bridge_rows.append({"dataset": ds, "bridge": "Entity", "rows": lab_,
                                    "has_bridge": float(has_any[m].mean()),
                                    "bridge_seen_in_train": float(seen_bridge[m].mean())})
        sub_seen = va.subcategory.isin(set(tr.subcategory)).to_numpy()
        bridge_rows.append({"dataset": ds, "bridge": "Subcategory", "rows": "cold-item rows",
                            "has_bridge": 1.0, "bridge_seen_in_train": float(sub_seen[cold].mean())})
        rel_names = list(b.graph.relation_names)
        rel_edges = {}
        for r, s, _, _ in b.graph.parts:
            rel_edges[rel_names[r]] = rel_edges.get(rel_names[r], 0) + len(s)
        del b
    else:
        a_seen = va.author_id.isin(set(tr.author_id)).to_numpy()
        for lab_, m in (("all valid rows", np.ones(len(va), bool)), ("cold-item rows", cold)):
            bridge_rows.append({"dataset": ds, "bridge": "Author", "rows": lab_, "has_bridge": 1.0,
                                "bridge_seen_in_train": float(a_seen[m].mean())})
        t_seen = va.primary_tag.isin(set(tr.primary_tag)).to_numpy()
        bridge_rows.append({"dataset": ds, "bridge": "Primary tag", "rows": "cold-item rows",
                            "has_bridge": 1.0, "bridge_seen_in_train": float(t_seen[cold].mean())})

    # logistic regression over the encoded features: fit on holdout, score on valid
    def fit_lr(cols, label):
        A = np.column_stack([X_ho[c] for c in cols])
        B = np.column_stack([X_va[c] for c in cols])
        sc = StandardScaler().fit(A)
        m = LogisticRegression(max_iter=500).fit(sc.transform(A), ho.is_click.to_numpy())
        p = m.predict_proba(sc.transform(B))[:, 1]
        lr_rows.append({"dataset": ds, "model": label, "n_features": len(cols),
                        "auc": round(auc(y, p), 4), "auc_cold": round(auc(y[cold], p[cold]), 4),
                        "auc_within_user": round(gauc(uv, y, p), 4)})
    base = [c for c in X_va if groups[c] != "user × item"]
    fit_lr([c for c in base if groups[c] == "user"], "User features only")
    fit_lr([c for c in base if groups[c] == "item"], "Item features only")
    fit_lr([c for c in base if groups[c] in ("item", "context")] + ["user_id"], "User ID + item + context")
    fit_lr(base, "All single features")
    fit_lr(list(X_va), "All features + user × item crosses")
    log(ds, "logistic regression done")

    # graph relations: edges and learned weight at the best epoch of N4 seed 42
    W, be = best_epoch_weights("hug_N4_s42" + cfg["suffix"])
    if ds == "KuaiRand-1K":
        from datasets.kuairand import hug_relations
        _, _, _, rel_names = hug_relations()
        hk = pickle.load(open(HEAVY / "cache/1k/hkg_bundle_timed.pkl", "rb"))
        g = hk.full_graph
        rel_edges = {}
        for et in g.edge_types:
            rel_edges[et[1]] = g[et].edge_index.shape[1]
        del hk, g
    graph_rows = []
    for r, name in enumerate(rel_names):
        base_name = name[4:] if name.startswith("rev_") else name
        e = rel_edges.get(name, rel_edges.get(base_name))
        graph_rows.append({"dataset": ds, "relation": name, "edges": e,
                           "w_layer1": float(W[0][r]), "w_layer2": float(W[1][r]),
                           "w_layer3": float(W[2][r]) if len(W) > 2 else None,
                           "best_epoch": be})
    pd.DataFrame(graph_rows).to_csv(OUT / f"graph_{'kuairand' if ds != 'MIND' else 'mind'}.csv", index=False)
    log(ds, "graph done", rel_edges)
    del tr, va, ho, te

pd.DataFrame(split_rows).to_csv(OUT / "splits.csv", index=False)
pd.DataFrame(pop_rows).to_csv(OUT / "popularity.csv", index=False)
pd.DataFrame(cold_rows).to_csv(OUT / "cold_buckets.csv", index=False)
pd.DataFrame(hist_rows).to_csv(OUT / "history_buckets.csv", index=False)
pd.DataFrame(hour_rows).to_csv(OUT / "hours.csv", index=False)
pd.DataFrame(feat_rows).to_csv(OUT / "features.csv", index=False)
pd.DataFrame(lr_rows).to_csv(OUT / "simple_models.csv", index=False)
pd.DataFrame(bridge_rows).to_csv(OUT / "bridges.csv", index=False)

# trained models: mean over seeds of final_eval results
MODELS = {"hug_N4": "HUG N4 (graph + sequence)", "hug_N1own": "HUG N1 (sequence only)",
          "hug_N2": "HUG N2 (graph only)", "hug_N0": "HUG N0 (IDs + context)",
          "hug_N3": "HUG N3 (no contrastive loss)", "hug_N4frozen": "HUG N4, frozen graph",
          "hug_evgate": "HUG evidence-gated fusion", "hug_sparse": "HUG sparse fusion",
          "hug_misa": "HUG MISA fusion", "baseline_DCNv2": "DCNv2", "baseline_FiGNN": "FiGNN",
          "baseline_TransAct": "TransAct", "baseline_WuKong": "WuKong"}
mrows = []
for ds, suf in (("KuaiRand-1K", ""), ("MIND", "_mind")):
    for key, label in MODELS.items():
        vals = []
        for s in (42, 43, 44):
            f = RUNS / f"final_eval_{key}_s{s}{suf}" / "final_metrics.json"
            if f.exists():
                j = json.load(open(f))
                t, v = j.get("test", {}), j.get("val", {})
                if "auc" in t:
                    vals.append((v.get("auc"), t.get("auc"), t.get("auc_cold")))
        if vals:
            a = np.array(vals, float)
            mrows.append({"dataset": ds, "model": label, "seeds": len(vals),
                          "val_auc": round(np.nanmean(a[:, 0]), 4), "test_auc": round(np.nanmean(a[:, 1]), 4),
                          "test_auc_sd": round(np.nanstd(a[:, 1], ddof=1), 4) if len(vals) > 1 else None,
                          "test_auc_cold": round(np.nanmean(a[:, 2]), 4)})
pd.DataFrame(mrows).to_csv(OUT / "models.csv", index=False)
log("all done")
