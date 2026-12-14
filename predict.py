"""Предсказание для тестовых запросов -> answer.csv / answer_extra.csv.

Статика обучается на данных строго раньше начала тестового окна (6 часов),
персональные фичи — только по событиям до момента якоря. Ликов нет.
"""
import argparse
import csv
import time

import numpy as np
import lightgbm as lgb

from i2i_lib import DAY, load_base, item_index, user_index
from make_requests import D
from pipeline import (FEATURES, Static, build_features, log, make_candidates, user_context)

CACHE = r"X:\project_non\bootcamp_w1_2027\cache"
TEST_CUTOFF = -21600000000  # начало тестового окна (последние 6 часов лога)


def load_requests(base, name):
    import polars as pl
    df = pl.read_parquet(D + rf"\{name}.parquet")
    return {"request_id": df["request_id"].to_list(),
            "user": user_index(base, df["user_id"].to_numpy()),
            "anchor": item_index(base, df["anchor_item_id"].to_numpy()),
            "time": df["anchor_view_offset_us"].to_numpy().astype(np.int64),
            "raw_anchor": df["anchor_item_id"].to_numpy().astype(np.int32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="ranker.txt")
    ap.add_argument("--static-tag", type=str, default="test")
    ap.add_argument("--out", type=str, default=r"X:\project_non\bootcamp_w1_2027\out")
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--datasets", type=str, nargs="+", default=["requests", "requests_extra"])
    args = ap.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)
    base = load_base()
    base["mc_code"] = np.unique(base["mc"], return_inverse=True)[1].astype(np.int32)
    base["reg_code"] = np.unique(base["reg"], return_inverse=True)[1].astype(np.int32)
    base["loc_code"] = np.unique(base["loc"], return_inverse=True)[1].astype(np.int32)

    t = time.time()
    have = os.path.exists(f"{CACHE}/i2i_{args.static_tag}.npz") and \
        os.path.exists(f"{CACHE}/stats_{args.static_tag}.npz")
    static = Static(base, cutoff=TEST_CUTOFF, tag=args.static_tag, load=have)
    log(f"static ready (load={have})", t)
    model = lgb.Booster(model_file=f"{CACHE}/{args.model}")
    fidx = [FEATURES.index(f) for f in model.feature_name()]

    # Все объявления, по которым пользователь когда-либо отправлял сообщение.
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])

    msg_mask = ev_type == 2
    contacted_by_user = {}

    for uu, ii in zip(ev_user[msg_mask], ev_item[msg_mask]):
        contacted_by_user.setdefault(int(uu), set()).add(int(ii))

    log(f"Загружены контакты пользователей: {len(contacted_by_user)}")

    for name in args.datasets:
        reqs = load_requests(base, name)
        n = len(reqs["request_id"])
        log(f"{name}: {n} запросов")
        t = time.time()
        out_rows = []
        for st in range(0, n, args.chunk):
            en = min(st + args.chunk, n)
            u = reqs["user"][st:en]
            a = reqs["anchor"][st:en]
            tm = reqs["time"][st:en]
            ctx = user_context(base, u, tm, a)
            cell_mc = base["mc_code"][a]
            cell_geo = base["loc_code"][a]
            cands = make_candidates(base, static, ctx, u, a, tm, cell_mc, cell_geo)

            # Исключаем все ранее контактированные объявления.
            for i, user_idx in enumerate(u):
                contacted = contacted_by_user.get(int(user_idx))
                if contacted:
                    cands[i] = np.asarray(
                        [int(it) for it in cands[i] if int(it) not in contacted],
                        dtype=np.int32
                    )

            X, groups = build_features(base, static, ctx, a, tm, cands, cell_mc, cell_geo)
            sc = model.predict(X[:, fidx])
            off = 0
            for i, g in enumerate(groups):
                if g == 0:
                    out_rows.append((reqs["request_id"][st + i], []))
                    continue
                s = sc[off:off + g]
                ids = cands[i]
                off += g
                k = min(10, g)
                top = np.argpartition(-s, k - 1)[:k]
                top = top[np.argsort(-s[top])]
                picked = [int(base["item_ids"][x]) for x in ids[top]]
                out_rows.append((reqs["request_id"][st + i], picked))
            log(f"{name}: {en}/{n}", t)
        fname = "answer.csv" if name == "requests" else "answer_extra.csv"
        path = f"{args.out}/{fname}"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["request_id", "item_ids"])
            for rid, items in out_rows:
                w.writerow([rid, " ".join(str(x) for x in items)])
        log(f"{name}: записано {path} ({len(out_rows)} строк)")


if __name__ == "__main__":
    main()
