"""Обучение ранкера (LightGBM LambdaRank) и оценка на валидационных окнах."""
import argparse
import json
import time

import numpy as np
import lightgbm as lgb

from i2i_lib import DAY, ndcg_at_k, ndcg_cond, recall_at_k
from pipeline import FEATURES, log

CACHE = r"X:\project_non\bootcamp_w1_2027\cache"


def load_window(tag):
    d = np.load(f"{CACHE}/win_{tag}.npz")
    X = d["X"]
    groups = d["groups"]
    cand_flat, cand_off = d["cand_flat"], d["cand_off"]
    labels_flat, labels_off = d["labels_flat"], d["labels_off"]
    n_req = int(d["n_req"])
    y = np.zeros(len(X), dtype=np.int8)
    for i in range(n_req):
        lo, hi = labels_off[i], labels_off[i + 1]
        if hi <= lo:
            continue
        c0, c1 = cand_off[i], cand_off[i + 1]
        cand = cand_flat[c0:c1]
        rel = set(labels_flat[lo:hi].tolist())
        y[c0:c1] = np.fromiter((1 if int(c) in rel else 0 for c in cand), np.int8, c1 - c0)
    return {"tag": tag, "X": X, "groups": groups, "y": y, "cand_flat": cand_flat,
            "cand_off": cand_off, "labels_flat": labels_flat, "labels_off": labels_off,
            "n_req": n_req}


def rank_and_eval(w, scores, k=10):
    """Сортировка кандидатов по score и расчёт метрик."""
    groups = w["groups"]
    cand_flat, cand_off = w["cand_flat"], w["cand_off"]
    labels_flat, labels_off = w["labels_flat"], w["labels_off"]
    ranked = {}
    off = 0
    for i, g in enumerate(groups):
        s = scores[off:off + g]
        off += g
        c0, c1 = cand_off[i], cand_off[i + 1]
        cand = cand_flat[c0:c1]
        lo, hi = labels_off[i], labels_off[i + 1]
        rel = set(labels_flat[lo:hi].tolist())
        if g == 0:
            ranked[i] = []
            continue
        kk = min(g, 100)
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        ranked[i] = cand[top]
    rel_sets = {}
    for i in range(w["n_req"]):
        lo, hi = labels_off[i], labels_off[i + 1]
        rel_sets[i] = set(labels_flat[lo:hi].tolist())
    ndcg = ndcg_at_k(ranked, rel_sets, k)
    ndcg_c, n_lab = ndcg_cond(ranked, rel_sets, k)
    rec = recall_at_k(ranked, rel_sets, 100)
    return {"ndcg10": round(ndcg, 5), "ndcg10_labeled": round(ndcg_c, 5),
            "recall100": round(rec, 5), "n_labeled": n_lab, "n_req": w["n_req"]}, ranked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, nargs="+", required=True)
    ap.add_argument("--eval", type=str, nargs="*", default=[])
    ap.add_argument("--out", type=str, default="ranker.txt")
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--drop", type=str, nargs="*", default=None,
                    help="фичи, которые надо исключить (эксперименты)")
    args = ap.parse_args()

    t = time.time()
    wins = {tag: load_window(tag) for tag in set(args.train + args.eval)}
    log("windows loaded", t)

    feats = list(FEATURES)
    if args.drop:
        for f in args.drop:
            if f in feats:
                feats.remove(f)
    fidx = [FEATURES.index(f) for f in feats]

    Xs, ys, gs = [], [], []

    for tag in args.train:
        w = wins[tag]

        X = w["X"][:, fidx]
        y = w["y"]
        g = w["groups"]

        offsets = np.concatenate([[0], np.cumsum(g)])
        pos_groups = np.array([
            y[offsets[i]:offsets[i + 1]].sum() > 0
            for i in range(len(g))
        ])

        selected = np.flatnonzero(pos_groups)

        idx = np.concatenate([
            np.arange(offsets[i], offsets[i + 1])
            for i in selected
        ]) if len(selected) else np.zeros(0, dtype=np.int64)

        Xs.append(X[idx])
        ys.append(y[idx])
        gs.append(g[selected])

    Xtr = np.vstack(Xs)
    ytr = np.concatenate(ys)
    gtr = np.concatenate(gs)

    assert gtr.sum() == len(Xtr)
    assert len(Xtr) == len(ytr)
    assert np.all(gtr > 0)

    log(f"train rows={len(Xtr)} groups={len(gtr)} positives={ytr.sum()}", t)
    t = time.time()
    ds = lgb.Dataset(Xtr, label=ytr, group=gtr, feature_name=feats, free_raw_data=False)
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
              "learning_rate": args.lr, "num_leaves": args.leaves, "min_data_in_leaf": 100,
              "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambdarank_truncation_level": 30, "num_threads": 20, "verbose": -1,
              "lambdarank_norm": False}
    model = lgb.train(params, ds, num_boost_round=args.trees)
    log(f"model trained in {time.time() - t:.0f}s", t)
    model.save_model(f"{CACHE}/{args.out}")

    imp = sorted(zip(feats, model.feature_importance("gain")), key=lambda x: -x[1])
    log("feature gain: " + ", ".join(f"{n}={v:.0f}" for n, v in imp[:18]))

    res = {}
    for tag in (args.eval or args.train):
        w = wins[tag]
        sc = model.predict(w["X"][:, fidx], num_iteration=model.best_iteration)
        m, _ = rank_and_eval(w, sc)
        res[tag] = m
        log(f"[{tag}] {m}")
    with open(f"{CACHE}/metrics_{args.out}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
