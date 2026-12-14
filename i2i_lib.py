"""Общие функции i2i-системы: кэш, ко-occurrence, статистики айтемов, метрики.

Все глобальные величины строятся с cutoff-временем (данные строго раньше cutoff),
чтобы фичи можно было посчитать до инференса и не за leak'ать будущие события.
"""
import os

import numpy as np
import scipy.sparse as sp

CACHE = r"X:\project_non\bootcamp_w1_2027\cache"
DAY = 24 * 3600 * 1_000_000

W_TYPE = np.array([1.0, 3.0, 8.0], dtype=np.float32)  # view, favorite, first_text_message
HALF_LIFE_DAYS = 7.0


# ----------------------------------------------------------------------------- base
def load_base():
    d = {}
    d["item_ids"] = np.load(f"{CACHE}/item_ids.npy")
    d["mc"] = np.load(f"{CACHE}/item_mc.npy")
    d["reg"] = np.load(f"{CACHE}/item_reg.npy")
    d["loc"] = np.load(f"{CACHE}/item_loc.npy")
    d["users"] = np.load(f"{CACHE}/users.npy")
    d["ev_user"] = np.load(f"{CACHE}/ev_user.npy", mmap_mode="r")
    d["ev_item"] = np.load(f"{CACHE}/ev_item.npy", mmap_mode="r")
    d["ev_type"] = np.load(f"{CACHE}/ev_type.npy", mmap_mode="r")
    d["ev_time"] = np.load(f"{CACHE}/ev_time.npy", mmap_mode="r")
    d["n_items"] = len(d["item_ids"])
    d["n_users"] = len(d["users"])
    return d

def item_index(base, item_ids_raw):
    """Плотные индексы item_id -> индекс в каталоге."""
    ids = np.asarray(item_ids_raw, dtype=np.int32)
    idx = np.searchsorted(base["item_ids"], ids)

    valid = idx < len(base["item_ids"])
    matched = np.zeros(len(ids), dtype=bool)
    matched[valid] = base["item_ids"][idx[valid]] == ids[valid]

    if not np.all(matched):
        raise ValueError(
            f"В запросах найдены неизвестные item_id: "
            f"{ids[~matched][:10].tolist()}"
        )

    return idx


def user_index(base, user_ids_raw):
    """Плотные индексы user_id -> индекс пользователя."""
    ids = np.asarray(user_ids_raw, dtype=np.int32)
    idx = np.searchsorted(base["users"], ids)

    valid = idx < len(base["users"])
    matched = np.zeros(len(ids), dtype=bool)
    matched[valid] = base["users"][idx[valid]] == ids[valid]

    if not np.all(matched):
        raise ValueError(
            f"В запросах найдены неизвестные user_id: "
            f"{ids[~matched][:10].tolist()}"
        )

    return idx

def recency_weight(ev_time, origin=0.0, half_life_days=HALF_LIFE_DAYS):
    """Экспоненциальное затухание по возрасту события (origin = конец лога)."""
    age_days = (origin - ev_time.astype(np.float64)) / DAY
    return np.exp2(-np.maximum(age_days, 0.0) / half_life_days).astype(np.float32)


# ------------------------------------------------------------------- сессии
def session_ids(ev_user, ev_time, gap_us=30 * 60 * 1_000_000):
    """Номер сессии: новый пользователь либо пауза больше gap_us."""
    if len(ev_user) == 0:
        return np.zeros(0, dtype=np.int64)

    new = np.empty(len(ev_user), dtype=bool)
    new[0] = True
    new[1:] = (
        (ev_user[1:] != ev_user[:-1])
        | ((ev_time[1:] - ev_time[:-1]) > gap_us)
    )
    return np.cumsum(new) - 1


# ------------------------------------------------------------------- пары
def iter_pairs(ev_user, ev_item, ev_type, ev_time, mc_of_item, cutoff, gap_us, window, chunk=8_000_000):
    """Пары (i, j) внутри одной сессии и одной микрокатегории, j позже i.

    Возвращает генератор чанков (src, dst, weight).
    Вес = w(type_i) * w(type_j) * recency(j).
    """
    n = len(ev_user)
    w_all = W_TYPE[ev_type]
    rec_all = recency_weight(ev_time)
    for st in range(0, n, chunk):
        en = min(st + chunk + window, n)
        u = ev_user[st:en]
        it = ev_item[st:en]
        tt = ev_time[st:en]
        ww = w_all[st:en]
        rr = rec_all[st:en]
        # локальные сессии
        if len(u) == 0:
            continue
        new = np.empty(len(u), dtype=bool)
        new[0] = True
        new[1:] = (u[1:] != u[:-1]) | ((tt[1:] - tt[:-1]) > gap_us)
        loc_sess = np.cumsum(new) - 1
        mcs = mc_of_item[it]
        for k in range(1, window + 1):
            a = slice(0, len(u) - k)
            b = slice(k, len(u))
            if len(u) <= k:
                break
            same = (loc_sess[a] == loc_sess[b]) & (mcs[a] == mcs[b]) & (tt[b] < cutoff)
            if not same.any():
                continue
            idx = np.nonzero(same)[0]
            src = it[idx]
            dst = it[idx + k]
            w = ww[idx] * ww[idx + k] * rr[idx + k]
            yield src.astype(np.int32), dst.astype(np.int32), w.astype(np.float32)


def build_i2i(base, cutoff, gap_us=30 * 60 * 1_000_000, window=6, topk=40, chunk=8_000_000,
              same_location=False):
    """i2i-матрица: для каждого item — top-K соседей по ковыполнению в сессии."""
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    n_items = base["n_items"]
    mc = base["mc"]
    loc = base["loc"]

    rows, cols, vals = [], [], []
    for src, dst, w in iter_pairs(ev_user, ev_item, ev_type, ev_time, mc, cutoff,
                                 gap_us, window, chunk):
        if same_location:
            keep = loc[src] == loc[dst]
            src, dst, w = src[keep], dst[keep], w[keep]
        rows.append(src)
        cols.append(dst)
        vals.append(w)
    if not rows:
        return sp.csr_matrix((n_items, n_items), dtype=np.float32)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    print(f"    pairs: {len(rows)/1e6:.1f}M", flush=True)
    m = sp.coo_matrix((vals, (rows, cols)), shape=(n_items, n_items)).tocsr()
    del rows, cols, vals
    m.sum_duplicates()
    print(f"    nnz: {m.nnz/1e6:.1f}M", flush=True)
    # симметризация: пара (i,j) значит "i и j встречаются вместе" независимо от порядка
    m = m.maximum(m.T)
    return prune_topk(m, topk)


def build_msg_cooc(base, cutoff, gap_us=24 * 3600 * 1_000_000, topk=40):
    """Ко-occurrence по фактам переписки: кто кому писал (сильный сигнал)."""
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    n_items = base["n_items"]
    mc = base["mc"]
    keep = (ev_type == 2) & (ev_time < cutoff)
    u, it, tt = ev_user[keep], ev_item[keep], ev_time[keep]
    rec = recency_weight(tt)
    sess = session_ids(u, tt, gap_us)
    rows, cols, vals = [], [], []
    for st in range(0, len(u), 5_000_000):
        en = min(st + 5_000_000, len(u))
        s_local = sess[st:en]
        it_l, mc_l, rec_l = it[st:en], mc[it[st:en]], rec[st:en]
        for k in range(1, 4):
            if en - st <= k:
                break
            a = slice(0, en - st - k)
            b = slice(k, en - st)
            same = (s_local[a] == s_local[b]) & (mc_l[a] == mc_l[b])
            if not same.any():
                continue
            idx = np.nonzero(same)[0]
            rows.append(it_l[idx])
            cols.append(it_l[idx + k])
            vals.append((rec_l[idx] * rec_l[idx + k]).astype(np.float32))
    if not rows:
        return sp.csr_matrix((n_items, n_items), dtype=np.float32)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    m = sp.coo_matrix((vals, (rows, cols)), shape=(n_items, n_items)).tocsr()
    del rows, cols, vals
    m.sum_duplicates()
    print(f"    msg nnz: {m.nnz/1e6:.2f}M", flush=True)
    return prune_topk(m, topk)


def prune_topk(m, topk):
    """Оставить top-k по значению в каждой строке."""
    m = m.tocsr()
    n_rows = m.shape[0]
    counts = np.diff(m.indptr)
    row_of = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
    # сортировка: по строке, внутри строки по убыванию значения
    order = np.lexsort((-m.data, row_of))
    pos_in_row = np.arange(m.nnz, dtype=np.int64) - np.repeat(m.indptr[:-1], counts)
    keep = pos_in_row[order] < topk
    order = order[keep]
    kept_rows = row_of[order]
    new_counts = np.bincount(kept_rows, minlength=n_rows)
    new_indptr = np.concatenate([[0], np.cumsum(new_counts)])
    return sp.csr_matrix((m.data[order], m.indices[order], new_indptr), shape=m.shape)


# --------------------------------------------------------------- статистики айтемов
def item_stats(base, cutoff):
    """Глобальные счётчики по item (рекуррентно взвешенные) + активность."""
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    n_items = base["n_items"]
    keep = ev_time < cutoff
    it = ev_item[keep]
    ty = ev_type[keep]
    w = recency_weight(ev_time[keep])
    views = np.zeros(n_items, dtype=np.float32)
    favs = np.zeros(n_items, dtype=np.float32)
    msgs = np.zeros(n_items, dtype=np.float32)
    np.add.at(views, it[ty == 0], w[ty == 0])
    np.add.at(favs, it[ty == 1], w[ty == 1])
    np.add.at(msgs, it[ty == 2], w[ty == 2])
    last_t = np.full(n_items, -10 ** 12, dtype=np.int64)
    np.maximum.at(last_t, it, ev_time[keep])
    n_raw = np.zeros(n_items, dtype=np.float32)
    np.add.at(n_raw, it, 1.0)
    return {"views": views, "favs": favs, "msgs": msgs, "last_t": last_t, "n_raw": n_raw}


# --------------------------------------------------------------------- метрики
def ndcg_at_k(ranked_lists, rel_sets, k=10):
    """NDCG@k по определению из условия: DCG / IDCG, IDCG по |R_q|."""
    tot, n = 0.0, 0
    for rid, ranked in ranked_lists.items():
        rel = rel_sets.get(rid, set())
        kk = min(k, len(rel))
        if kk == 0:
            n += 1
            continue
        idcg = sum(1.0 / np.log2(i + 2) for i in range(kk))
        dcg = 0.0
        for i, it in enumerate(ranked[:k]):
            if it in rel:
                dcg += 1.0 / np.log2(i + 2)
        tot += dcg / idcg
        n += 1
    return tot / max(n, 1)


def recall_at_k(ranked_lists, rel_sets, k=100):
    tot, n = 0.0, 0
    for rid, ranked in ranked_lists.items():
        rel = rel_sets.get(rid, set())
        if not rel:
            continue
        hit = len(rel & set(ranked[:k]))
        tot += hit / len(rel)
        n += 1
    return tot / max(n, 1)


def ndcg_cond(ranked_lists, rel_sets, k=10):
    """NDCG@k только по запросам с непустым R_q (для диагностики)."""
    tot, n = 0.0, 0
    for rid, ranked in ranked_lists.items():
        rel = rel_sets.get(rid, set())
        if not rel:
            continue
        kk = min(k, len(rel))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(kk))
        dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(ranked[:k]) if it in rel)
        tot += dcg / idcg
        n += 1
    return tot / max(n, 1), n
