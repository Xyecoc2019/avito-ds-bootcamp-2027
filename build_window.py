"""Сборка обучающего/валидационного окна: запросы, метки, кандидаты, признаки -> .npz."""
import argparse
import os
import time

import numpy as np

from i2i_lib import DAY, load_base, ndcg_at_k, ndcg_cond, recall_at_k
from make_requests import build_labels, build_window_requests
from pipeline import (FEATURES, Static, build_features, heuristic_score, log, make_candidates,
                       rank_from_scores, user_context)

CACHE = r"X:\project_non\bootcamp_w1_2027\cache"


def cell_ids(base, ctx, req_anchor, geo_level="loc"):
    cell_mc = base["mc_code"][req_anchor].copy()

    if geo_level == "loc":
        cell_geo = base["loc_code"][req_anchor].copy()
    elif geo_level == "reg":
        cell_geo = base["reg_code"][req_anchor].copy()
    else:
        cell_geo = base["loc_code"][req_anchor].copy()

    return cell_mc, cell_geo


def save_window(tag, X, groups, cands, labels, base):
    """Сохраняем признаки, группы, кандидатов и метки (в исходных item_id)."""
    flat, off = [], [0]
    for i in range(len(groups)):
        flat.extend(sorted(int(base["item_ids"][x]) for x in labels.get(i, set())))
        off.append(len(flat))
    cand_flat = np.concatenate(cands) if len(cands) else np.zeros(0, dtype=np.int32)
    cand_flat = base["item_ids"][cand_flat].astype(np.int32)  # в исходные item_id
    cand_off = np.concatenate([[0], np.cumsum([len(c) for c in cands])]).astype(np.int64)
    np.savez(f"{CACHE}/win_{tag}.npz", X=X, groups=groups, cand_flat=cand_flat,
             cand_off=cand_off, labels_flat=np.array(flat, dtype=np.int32),
             labels_off=np.array(off, dtype=np.int64), n_req=len(groups))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=float, required=True, help="смещение окна (дней назад)")
    ap.add_argument("--max-req", type=int, default=40000)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--geo", type=str, default="loc")
    args = ap.parse_args()

    base = load_base()
    base["mc_code"] = np.unique(base["mc"], return_inverse=True)[1].astype(np.int32)
    base["reg_code"] = np.unique(base["reg"], return_inverse=True)[1].astype(np.int32)
    base["loc_code"] = np.unique(base["loc"], return_inverse=True)[1].astype(np.int32)

    t0 = -int(args.day * DAY)
    t1 = t0 + 6 * 3600 * 1_000_000
    tag = args.tag or f"w{args.day:g}"
    t = time.time()
    reqs = build_window_requests(base, t0, t1, max_requests=args.max_req)
    log(f"[{tag}] requests: {len(reqs['user'])}", t)

    t = time.time()
    labels = build_labels(
        base,
        reqs["user"],
        reqs["anchor"],
        cutoff=t0,
    )
    log(f"[{tag}] labeled: {len(labels)}", t)

    t = time.time()
    static = Static(base, cutoff=t0, tag=tag, load=not args.rebuild)
    log(f"[{tag}] static ready", t)

    t = time.time()
    ctx = user_context(base, reqs["user"], reqs["time"], reqs["anchor"])
    log(f"[{tag}] ctx ready", t)
    # Оставляем только допустимые релевантные объявления
    mc_code = base["mc_code"]
    reg_code = base["reg_code"]

    labels = {
        i: {
            int(x) for x in rel
            if int(x) != int(reqs["anchor"][i])
               and mc_code[int(x)] == mc_code[int(reqs["anchor"][i])]
               and reg_code[int(x)] == reg_code[int(reqs["anchor"][i])]
               and int(x) not in ctx["messaged"][i]
        }
        for i, rel in labels.items()
    }

    labels = {i: rel for i, rel in labels.items() if rel}

    log(f"[{tag}] eligible labeled requests: {len(labels)}")
    cell_mc, cell_geo = cell_ids(base, ctx, reqs["anchor"], geo_level=args.geo)
    t = time.time()
    cands = make_candidates(base, static, ctx, reqs["user"], reqs["anchor"], reqs["time"],
                            cell_mc, cell_geo, geo_level=args.geo)
    log(f"[{tag}] candidates mean={np.mean([len(c) for c in cands]):.0f}", t)

    t = time.time()
    X, groups = build_features(base, static, ctx, reqs["anchor"], reqs["time"], cands,
                               cell_mc, cell_geo, geo_level=args.geo)
    log(f"[{tag}] features {X.shape}", t)

    save_window(tag, X, groups, cands, labels, base)
    log(f"[{tag}] saved win_{tag}.npz")

    # быстрая проверка базовыми правилами
    labels_raw = {i: {int(base["item_ids"][x]) for x in v} for i, v in labels.items()}
    for name, w in [
        ("popular", {"j_log_attract": 1.0, "j_mc_eq_cell": 0.5, "j_geo_eq_cell": 0.5}),
        ("i2i", {"j_log_i2i": 3.0, "j_log_msgcooc": 1.0}),
        ("mix", {"j_log_attract": 1.0, "j_log_i2i": 2.0, "j_log_msgcooc": 1.0,
                 "j_mc_eq_anchor": 1.0, "j_geo_eq_cell": 1.0, "j_contact_rate": 1.0}),
    ]:
        sc = heuristic_score(X, w)
        ranked = rank_from_scores(cands, sc, groups)
        ranked = {i: [int(base["item_ids"][x]) for x in ids] for i, ids in ranked.items()}
        log(f"[{tag}] {name}: NDCG@10={ndcg_at_k(ranked, labels_raw, 10):.4f} "
            f"labeled={ndcg_cond(ranked, labels_raw, 10)[0]:.4f} "
            f"R@100={recall_at_k(ranked, labels_raw, 100):.4f}")


if __name__ == "__main__":
    main()
