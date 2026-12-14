"""Кандидатогенерация и признаки для i2i-ранжировщика.

Логика:
  * таргетная ячейка (микрокатегория, гео) — по профилю покупателя до момента якоря;
  * кандидаты: i2i-соседи якоря + популярные объявления ячейки + история покупателя;
  * признаки считаются только по событиям ДО момента якоря (без ликов).
"""
import numpy as np
import scipy.sparse as sp

from i2i_lib import DAY, recency_weight

EPS = 1e-9


# ------------------------------------------------------------------ статика по cutoff
def build_static(base, cutoff, topk=40, cell_topn=200, gap_us=30 * 60 * 1_000_000,
                 window=6, verbose=True):
    """Всё, что зависит только от времени обучения (cutoff)."""
    from i2i_lib import build_i2i, build_msg_cooc, item_stats

    stats = item_stats(base, cutoff)
    i2i = build_i2i(base, cutoff, gap_us=gap_us, window=window, topk=topk)
    msgc = build_msg_cooc(base, cutoff, topk=topk)

    mc, reg, loc = base["mc"], base["reg"], base["loc"]
    mc_uniq, mc_codes = np.unique(mc, return_inverse=True)
    reg_uniq, reg_codes = np.unique(reg, return_inverse=True)
    loc_uniq, loc_codes = np.unique(loc, return_inverse=True)

    base["mc_code"] = mc_codes.astype(np.int32)
    base["reg_code"] = reg_codes.astype(np.int32)
    base["loc_code"] = loc_codes.astype(np.int32)
    # привлекательность объявления для контакта
    views, favs, msgs = stats["views"], stats["favs"], stats["msgs"]
    contact_rate = msgs / np.maximum(views, 1.0)
    attract = msgs + 0.3 * favs + 0.5 * views * contact_rate
    base["attract"] = attract

    cell_top = _cell_top_lists(base, attract, "mc_code", "loc_code", cell_topn)
    cell_top_reg = _cell_top_lists(base, attract, "mc_code", "reg_code", cell_topn)
    if verbose:
        print("    static ready", flush=True)
    return {"stats": stats, "i2i": i2i, "msgc": msgc, "cell_top": cell_top,
            "cell_top_reg": cell_top_reg, "attract": attract, "cutoff": cutoff}


def _cell_top_lists(base, score, key1, key2, topn):
    """Для каждой ячейки (key1,key2) — top-n объявлений по score."""
    k1 = base[key1]
    k2 = base[key2]
    cell = k1.astype(np.int64) * (int(k2.max()) + 1) + k2
    order = np.lexsort((-score, cell))
    cell_sorted = cell[order]
    sc_sorted = score[order]
    idx_sorted = order.astype(np.int32)
    # границы ячеек
    starts = np.flatnonzero(np.r_[True, cell_sorted[1:] != cell_sorted[:-1]])
    ends = np.r_[starts[1:], len(cell_sorted)]
    keep_mask = (ends - starts) > 0
    out = {}
    for s, e in zip(starts[keep_mask], ends[keep_mask]):
        c = int(cell_sorted[s])
        out[c] = idx_sorted[s:min(s + topn, e)]
    return out


# ------------------------------------------------------------------ профиль покупателя
def user_context(base, req_users, req_anchor, req_time, max_hist_items=60):
    """Профиль покупателя по событиям СТРОГО раньше момента якоря.

    Возвращает списки (per request): home_mc, home_reg, home_loc, счётчики,
    множество ранее просмотренных item'ов, ранее избранных, ранее написанных.
    """
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    u_start = np.searchsorted(ev_user, np.arange(base["n_users"]), side="left")
    u_end = np.searchsorted(ev_user, np.arange(base["n_users"]), side="right")

    mc_code = base["mc_code"]
    reg_code = base["reg_code"]
    loc_code = base["loc_code"]

    n = len(req_users)
    out = {
        "home_mc": np.zeros(n, dtype=np.int32), "home_reg": np.zeros(n, dtype=np.int32),
        "home_loc": np.zeros(n, dtype=np.int32),
        "n_ev": np.zeros(n, dtype=np.float32), "n_view": np.zeros(n, dtype=np.float32),
        "n_fav": np.zeros(n, dtype=np.float32), "n_msg": np.zeros(n, dtype=np.float32),
        "n_dist": np.zeros(n, dtype=np.float32),
        "last_age": np.full(n, 30.0, dtype=np.float32),
        "share_anchor_mc": np.zeros(n, dtype=np.float32),
        "share_home_reg": np.zeros(n, dtype=np.float32),
        "recent_msg": np.zeros(n, dtype=np.float32),
        "seen": [None] * n, "faved": [None] * n, "messaged": [None] * n,
        "hist_items": [None] * n,
    }
    for i in range(n):
        u = req_users[i]
        t0 = req_time[i]
        s, e = u_start[u], u_end[u]
        if e <= s:
            continue
        sl = slice(s, e)
        t = ev_time[sl]
        k = np.searchsorted(t, t0, side="left")  # события строго раньше якоря
        if k <= 0:
            continue
        it = ev_item[sl][:k]
        ty = ev_type[sl][:k]
        tt = t[:k]
        w = recency_weight(tt)
        out["n_ev"][i] = k
        out["n_view"][i] = (ty == 0).sum()
        out["n_fav"][i] = (ty == 1).sum()
        out["n_msg"][i] = (ty == 2).sum()
        out["last_age"][i] = (t0 - tt[-1]) / DAY
        out["recent_msg"][i] = ((ty == 2) & (tt > t0 - DAY)).sum()
        out["n_dist"][i] = len(np.unique(it))
        # взвешенные моды по микрокатегории / региону / локации
        for src, key in (("home_mc", mc_code), ("home_reg", reg_code), ("home_loc", loc_code)):
            vals = key[it]
            sw = w
            if src == "home_mc":
                sw = sw  # микрокатегория с весом по типу события
            order = np.argsort(vals)
            vs = vals[order]
            sws = sw[order]
            uniq, start = np.unique(vs, return_index=True)
            sums = np.add.reduceat(sws, start)
            out[src][i] = uniq[int(np.argmax(sums))]
        # доля активности в микрокатегории якоря
        anchor = req_anchor[i]
        a_mc = mc_code[anchor]
        in_mc = mc_code[it] == a_mc
        out["share_anchor_mc"][i] = w[in_mc].sum() / max(w.sum(), EPS)
        home_reg = out["home_reg"][i]
        in_reg = reg_code[it] == home_reg
        out["share_home_reg"][i] = w[in_reg].sum() / max(w.sum(), EPS)
        # история item'ов
        seen = {}
        faved = set()
        messaged = set()
        for j in range(k - 1, -1, -1):
            itm = it[j]
            if itm not in seen:
                seen[itm] = tt[j]
            if ty[j] == 1:
                faved.add(itm)
            elif ty[j] == 2:
                messaged.add(itm)
        out["seen"][i] = seen
        out["faved"][i] = faved
        out["messaged"][i] = messaged
        out["hist_items"][i] = np.array(sorted(seen.keys(), key=lambda z: -seen[z])[:max_hist_items],
                                        dtype=np.int32)
    return out


# ------------------------------------------------------------------ кандидаты
def candidates_for_request(base, static, ctx, i, anchor, cell_mc, cell_geo, geo_level="loc",
                           n_cand=120):
    """Кандидаты: i2i-соседи якоря + топ ячейки + история покупателя (в ячейке)."""
    i2i = static["i2i"]
    msgc = static["msgc"]
    tops = static["cell_top"] if geo_level == "loc" else static["cell_top_reg"]
    geo_code = base["loc_code"] if geo_level == "loc" else base["reg_code"]

    cand = {}
    row = i2i.getrow(anchor)
    for idx, val in zip(row.indices, row.data):
        cand[int(idx)] = max(cand.get(int(idx), 0.0), float(val))
    row2 = msgc.getrow(anchor)
    for idx, val in zip(row2.indices, row2.data):
        cand[int(idx)] = max(cand.get(int(idx), 0.0), float(val))
    key = int(cell_mc) * (int(geo_code.max()) + 1) + int(geo_code[anchor] if False else 0)
    # top ячейки: microcat=x, geo=код ячейки
    geo_of_anchor = geo_code[anchor]
    ckey = int(cell_mc) * (int(geo_code.max()) + 1) + int(cell_geo)
    for it in tops.get(ckey, np.empty(0, dtype=np.int32)):
        cand.setdefault(int(it), 0.0)
    for it in ctx["hist_items"][i]:
        it = int(it)
        if int(base["mc_code"][it]) == int(cell_mc) and int(geo_code[it]) == int(cell_geo):
            cand.setdefault(it, 0.0)
    ids = np.fromiter(cand.keys(), dtype=np.int32, count=len(cand))
    return ids


# ------------------------------------------------------------------ сборка матрицы признаков
FEATURE_NAMES = None


def build_feature_matrix(base, static, ctx, req_anchor, req_time, cand_lists, cell_mc,
                         cell_geo, geo_level="loc"):
    """Матрица признаков (n_candidates_total, n_features) + метаданные групп."""
    stats = static["stats"]
    mc_code, reg_code, loc_code = base["mc_code"], base["reg_code"], base["loc_code"]
    geo_code = loc_code if geo_level == "loc" else reg_code
    views, favs, msgs = stats["views"], stats["favs"], stats["msgs"]
    last_t = stats["last_t"]
    attract = static["attract"]
    i2i = static["i2i"]
    msgc = static["msgc"]

    rows = []
    groups = []
    for i, ids in enumerate(cand_lists):
        n = len(ids)
        if n == 0:
            continue
        anchor = req_anchor[i]
        a_mc = mc_code[anchor]
        a_rg = reg_code[anchor]
        a_lc = loc_code[anchor]
        h_mc, h_rg, h_lc = ctx["home_mc"][i], ctx["home_reg"][i], ctx["home_loc"][i]
        seen = ctx["seen"][i]
        faved = ctx["faved"][i]
        messaged = ctx["messaged"][i]
        t0 = req_time[i]

        j_mc = mc_code[ids]
        j_rg = reg_code[ids]
        j_lc = loc_code[ids]
        j_v = views[ids]
        j_f = favs[ids]
        j_m = msgs[ids]
        j_cr = j_m / np.maximum(j_v, 1.0)
        j_age = (static["cutoff"] - last_t[ids]) / DAY
        j_active = (j_age <= 3.0).astype(np.float32)
        j_seen = np.array([1.0 if int(x) in seen else 0.0 for x in ids], dtype=np.float32)
        j_seen_age = np.array([(t0 - seen[int(x)]) / DAY if int(x) in seen else 30.0 for x in ids],
                              dtype=np.float32)
        j_fav = np.array([1.0 if int(x) in faved else 0.0 for x in ids], dtype=np.float32)
        j_msg = np.array([1.0 if int(x) in messaged else 0.0 for x in ids], dtype=np.float32)

        row = i2i.getrow(anchor)
        i2i_map = {int(k): float(v) for k, v in zip(row.indices, row.data)}
        j_i2i = np.array([i2i_map.get(int(x), 0.0) for x in ids], dtype=np.float32)
        row2 = msgc.getrow(anchor)
        m_map = {int(k): float(v) for k, v in zip(row2.indices, row2.data)}
        j_mc_sim = np.array([m_map.get(int(x), 0.0) for x in ids], dtype=np.float32)

        j_mc_eq_anchor = (j_mc == a_mc).astype(np.float32)
        j_rg_eq_anchor = (j_rg == a_rg).astype(np.float32)
        j_lc_eq_anchor = (j_lc == a_lc).astype(np.float32)
        j_mc_eq_home = (j_mc == h_mc).astype(np.float32)
        j_rg_eq_home = (j_rg == h_rg).astype(np.float32)
        j_lc_eq_home = (j_lc == h_lc).astype(np.float32)
        j_geo_eq_cell = (geo_code[ids] == cell_geo[i]).astype(np.float32)
        j_mc_eq_cell = (j_mc == cell_mc[i]).astype(np.float32)

        # ранг привлекательности внутри ячейки
        cell_key = cell_mc[i] * (int(geo_code.max()) + 1) + cell_geo[i]
        cell_ids = static["_cell_top"].get(cell_key) if "_cell_top" in static else None

        f = np.column_stack([
            np.full(n, np.log1p(ctx["n_ev"][i])), np.full(n, np.log1p(ctx["n_msg"][i])),
            np.full(n, ctx["n_msg"][i] / max(ctx["n_ev"][i], 1.0)),
            np.full(n, ctx["last_age"][i]), np.full(n, ctx["share_anchor_mc"][i]),
            np.full(n, ctx["share_home_reg"][i]), np.full(n, ctx["recent_msg"][i]),
            np.full(n, np.log1p(ctx["n_dist"][i])), np.full(n, ctx["n_fav"][i]),
            np.full(n, 1.0 if ctx["home_mc"][i] == a_mc else 0.0),
            np.full(n, 1.0 if ctx["home_reg"][i] == a_rg else 0.0),
            np.full(n, 1.0 if ctx["home_loc"][i] == a_lc else 0.0),
            np.full(n, np.log1p(views[anchor])), np.full(n, np.log1p(msgs[anchor])),
            j_mc_eq_anchor, j_rg_eq_anchor, j_lc_eq_anchor,
            j_mc_eq_home, j_rg_eq_home, j_lc_eq_home, j_geo_eq_cell, j_mc_eq_cell,
            np.log1p(j_v), np.log1p(j_f), np.log1p(j_m), j_cr,
            np.clip(j_age, 0, 60), j_active, j_seen, np.clip(j_seen_age, 0, 60),
            j_fav, j_msg, np.log1p(j_i2i), np.log1p(j_mc_sim),
            np.log1p(attract[ids]),
        ]).astype(np.float32)
        rows.append(f)
        groups.append(n)
    X = np.vstack(rows) if rows else np.zeros((0, 36), dtype=np.float32)
    return X, np.array(groups, dtype=np.int32)


FEATURE_NAMES = [
    "u_log_ev", "u_log_msg", "u_msg_rate", "u_last_age", "u_share_anchor_mc",
    "u_share_home_reg", "u_recent_msg", "u_log_distinct", "u_n_fav", "u_home_mc_eq_anchor",
    "u_home_reg_eq_anchor", "u_home_loc_eq_anchor", "a_log_views", "a_log_msgs",
    "j_mc_eq_anchor", "j_rg_eq_anchor", "j_lc_eq_anchor",
    "j_mc_eq_home", "j_rg_eq_home", "j_lc_eq_home", "j_geo_eq_cell", "j_mc_eq_cell",
    "j_log_views", "j_log_favs", "j_log_msgs", "j_contact_rate",
    "j_age_days", "j_active", "j_seen_by_user", "j_seen_age", "j_fav_by_user",
    "j_msg_by_user", "j_log_i2i", "j_log_msgcooc", "j_log_attract",
]
