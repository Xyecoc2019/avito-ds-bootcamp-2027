"""Пайплайн i2i-рексистемы v2.

Ключевая идея (из разбора лога): покупатель листает ленту объявлений одной
микрокатегории и пишет продавцу одного из объявлений своей сессии. Поэтому
кандидаты строятся из: i2i-соседей якоря и сессии, объявлений текущей сессии
покупателя и топ-объявлений микрокатегории/ячейки.

Все глобальные величины — с cutoff-временем (строго раньше), все персональные —
только по событиям до момента якоря.
"""
import time

import numpy as np
import scipy.sparse as sp

from i2i_lib import (DAY, build_i2i, build_msg_cooc, item_stats, ndcg_at_k, ndcg_cond,
                     recall_at_k, recency_weight)

CACHE = r"X:\project_non\bootcamp_w1_2027\cache"
LOG = open(f"{CACHE}/pipe.log", "a", buffering=1)
SESSION_US = 60 * 60 * 1_000_000


def log(msg, t=None):
    s = f"[{time.time() - t:7.1f}s] {msg}" if t else msg
    LOG.write(s + "\n")
    LOG.flush()
    print(s, flush=True)


class Static:
    """Офлайн-статика, посчитанная на данных строго раньше cutoff."""

    def __init__(self, base, cutoff, topk=40, cell_topn=200, gap_us=30 * 60 * 1_000_000,
                 window=6, tag=None, load=False):
        self.base = base
        self.cutoff = cutoff
        self.topk = topk
        self.cell_topn = cell_topn
        self.tag = tag
        if load and tag:
            self._load()
        else:
            self._build(gap_us, window)

    def _build(self, gap_us, window):
        b = self.base
        t = time.time()
        self.mc_code = np.unique(b["mc"], return_inverse=True)[1].astype(np.int32)
        self.reg_code = np.unique(b["reg"], return_inverse=True)[1].astype(np.int32)
        self.loc_code = np.unique(b["loc"], return_inverse=True)[1].astype(np.int32)
        b["mc_code"], b["reg_code"], b["loc_code"] = self.mc_code, self.reg_code, self.loc_code
        self.stats = item_stats(b, self.cutoff)
        log("static: item stats", t)
        t = time.time()
        self.i2i = build_i2i(b, self.cutoff, gap_us=gap_us, window=window, topk=self.topk)
        log("static: i2i cooc", t)
        t = time.time()
        self.msgc = build_msg_cooc(b, self.cutoff, topk=self.topk)
        log("static: msg cooc", t)
        t = time.time()
        views, favs, msgs = self.stats["views"], self.stats["favs"], self.stats["msgs"]
        self.contact_rate = (msgs / np.maximum(views, 1.0)).astype(np.float32)
        self.nev = self.stats["n_raw"]
        self.attract = (msgs + 0.3 * favs + 0.5 * views * self.contact_rate).astype(np.float32)
        # списки: микрокатегория, (мк, локация), (мк, регион)
        self.mc_top = self._tops(self.mc_code, self.attract, self.cell_topn)
        self.mc_top_nev = self._tops(self.mc_code, self.nev, self.cell_topn)
        self.cell_top = self._tops(self.mc_code.astype(np.int64) * (int(self.loc_code.max()) + 1)
                                   + self.loc_code, self.attract, self.cell_topn)
        self.cell_top_reg = self._tops(self.mc_code.astype(np.int64) * (int(self.reg_code.max()) + 1)
                                       + self.reg_code, self.attract, self.cell_topn)
        log("static: cell tops", t)
        if self.tag:
            self._save()

    @staticmethod
    def _tops(keys, score, topn):
        order = np.lexsort((-score, keys))
        ks = keys[order]
        idx = order.astype(np.int32)
        sc = score[order]

        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]

        out_keys, flat, vals, indptr = [], [], [], [0]

        for s, e in zip(starts, ends):
            take = min(e - s, topn)

            out_keys.append(int(ks[s]))
            flat.append(idx[s:s + take])
            vals.append(sc[s:s + take])
            indptr.append(indptr[-1] + take)

        return {
            "keys": np.array(out_keys, dtype=np.int64),
            "indptr": np.array(indptr, dtype=np.int64),
            "items": np.concatenate(flat) if flat else np.zeros(0, dtype=np.int32),
            "scores": np.concatenate(vals) if vals else np.zeros(0, dtype=np.float32),
        }

    @staticmethod
    def cell_get(ct, cell_key):
        keys, indptr = ct["keys"], ct["indptr"]
        pos = np.searchsorted(keys, cell_key)
        if pos >= len(keys) or keys[pos] != cell_key:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        return ct["items"][indptr[pos]:indptr[pos + 1]], ct["scores"][indptr[pos]:indptr[pos + 1]]

    def _save(self):
        sp.save_npz(f"{CACHE}/i2i_{self.tag}.npz", self.i2i)
        sp.save_npz(f"{CACHE}/msgc_{self.tag}.npz", self.msgc)
        np.savez(f"{CACHE}/stats_{self.tag}.npz", **self.stats, attract=self.attract,
                 contact_rate=self.contact_rate)
        for nm, ct in (("loc", self.cell_top), ("reg", self.cell_top_reg), ("mc", self.mc_top),
                       ("mcnev", self.mc_top_nev)):
            np.savez(f"{CACHE}/celltop_{nm}_{self.tag}.npz", **ct)

    def _load(self):
        self.stats = dict(np.load(f"{CACHE}/stats_{self.tag}.npz"))
        self.attract = self.stats.pop("attract")
        self.contact_rate = self.stats.pop("contact_rate")
        self.nev = self.stats["n_raw"]
        self.i2i = sp.load_npz(f"{CACHE}/i2i_{self.tag}.npz")
        self.msgc = sp.load_npz(f"{CACHE}/msgc_{self.tag}.npz")
        self.cell_top = dict(np.load(f"{CACHE}/celltop_loc_{self.tag}.npz"))
        self.cell_top_reg = dict(np.load(f"{CACHE}/celltop_reg_{self.tag}.npz"))
        self.mc_top = dict(np.load(f"{CACHE}/celltop_mc_{self.tag}.npz"))
        self.mc_top_nev = dict(np.load(f"{CACHE}/celltop_mcnev_{self.tag}.npz"))
        self.mc_code = self.base["mc_code"]
        self.reg_code = self.base["reg_code"]
        self.loc_code = self.base["loc_code"]


# --------------------------------------------------------------- профиль покупателя
def user_context(base, req_users, req_times, req_anchor, session_us=SESSION_US):
    """Профиль по событиям СТРОГО раньше момента якоря + текущая сессия."""
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    n_users = base["n_users"]
    u_start = np.searchsorted(ev_user, np.arange(n_users), side="left")
    u_end = np.searchsorted(ev_user, np.arange(n_users), side="right")
    mc_code, reg_code, loc_code = base["mc_code"], base["reg_code"], base["loc_code"]
    n = len(req_users)
    ctx = {
        "home_mc": np.zeros(n, dtype=np.int32), "home_reg": np.zeros(n, dtype=np.int32),
        "home_loc": np.zeros(n, dtype=np.int32),
        "sess_mc": np.zeros(n, dtype=np.int32), "sess_reg": np.zeros(n, dtype=np.int32),
        "sess_loc": np.zeros(n, dtype=np.int32),
        "n_ev": np.zeros(n, dtype=np.float32), "n_view": np.zeros(n, dtype=np.float32),
        "n_fav": np.zeros(n, dtype=np.float32), "n_msg": np.zeros(n, dtype=np.float32),
        "n_dist": np.zeros(n, dtype=np.float32), "n_sess": np.zeros(n, dtype=np.float32),
        "last_age": np.full(n, 30.0, dtype=np.float32),
        "share_anchor_mc": np.zeros(n, dtype=np.float32),
        "share_home_reg": np.zeros(n, dtype=np.float32),
        "recent_msg": np.zeros(n, dtype=np.float32),
        "seen": [None] * n, "faved": [None] * n, "messaged": [None] * n,
        "hist_items": [None] * n, "sess_items": [None] * n, "sess_time": [None] * n,
        "recent_items": [None] * n, "recent_time": [None] * n, "recent_map": [None] * n,
    }
    for i in range(n):
        seen, faved, messaged = {}, set(), set()
        ctx["seen"][i], ctx["faved"][i], ctx["messaged"][i] = seen, faved, messaged
        ctx["hist_items"][i] = np.zeros(0, dtype=np.int32)
        ctx["sess_items"][i] = np.zeros(0, dtype=np.int32)
        ctx["sess_time"][i] = np.zeros(0, dtype=np.int64)
        ctx["recent_items"][i] = np.zeros(0, dtype=np.int32)
        ctx["recent_time"][i] = np.zeros(0, dtype=np.int64)
        ctx["recent_map"][i] = {}
        u = int(req_users[i])
        t0 = req_times[i]
        s, e = u_start[u], u_end[u]
        if e <= s:
            continue
        sl = slice(s, e)
        t = ev_time[sl]
        k = int(np.searchsorted(t, t0, side="left"))
        if k <= 0:
            continue
        it = ev_item[sl][:k]
        ty = ev_type[sl][:k]
        tt = t[:k]
        w = recency_weight(tt)
        ctx["n_ev"][i] = k
        ctx["n_view"][i] = (ty == 0).sum()
        ctx["n_fav"][i] = (ty == 1).sum()
        ctx["n_msg"][i] = (ty == 2).sum()
        ctx["last_age"][i] = (t0 - tt[-1]) / DAY
        ctx["recent_msg"][i] = int(((ty == 2) & (tt > t0 - DAY)).sum())
        ctx["n_dist"][i] = len(np.unique(it))

        def _mode(vals, weights):
            if len(vals) == 0:
                return 0
            order = np.argsort(vals, kind="stable")
            vs, ws = vals[order], weights[order]
            uniq, start = np.unique(vs, return_index=True)
            sums = np.add.reduceat(ws, start)
            return uniq[int(np.argmax(sums))]

        ctx["home_mc"][i] = _mode(mc_code[it], w)
        ctx["home_reg"][i] = _mode(reg_code[it], w)
        ctx["home_loc"][i] = _mode(loc_code[it], w)
        a_mc = mc_code[req_anchor[i]]
        in_mc = mc_code[it] == a_mc
        ctx["share_anchor_mc"][i] = w[in_mc].sum() / max(w.sum(), 1e-9)
        in_reg = reg_code[it] == ctx["home_reg"][i]
        ctx["share_home_reg"][i] = w[in_reg].sum() / max(w.sum(), 1e-9)

        # текущая сессия: последний час; широкий контекст: последние сутки
        m = tt > t0 - session_us
        si, st = it[m], tt[m]
        ctx["n_sess"][i] = len(np.unique(si))
        ctx["sess_items"][i] = si
        ctx["sess_time"][i] = st
        m2 = tt > t0 - 24 * 3600 * 1_000_000
        ctx["recent_items"][i] = it[m2]
        ctx["recent_time"][i] = tt[m2]
        rmap = {}
        for j in range(len(it) - 1, -1, -1):
            itm = int(it[j])
            if itm not in rmap:
                rmap[itm] = int(tt[j])
        ctx["recent_map"][i] = rmap
        if len(si):
            ctx["sess_mc"][i] = _mode(mc_code[si], w[m])
            ctx["sess_reg"][i] = _mode(reg_code[si], w[m])
            ctx["sess_loc"][i] = _mode(loc_code[si], w[m])
        for j in range(k - 1, -1, -1):
            itm = int(it[j])
            if itm not in seen:
                seen[itm] = int(tt[j])
            if ty[j] == 1:
                faved.add(itm)
            elif ty[j] == 2:
                messaged.add(itm)
        ctx["hist_items"][i] = np.fromiter(seen.keys(), dtype=np.int32)
    return ctx


# --------------------------------------------------------------- кандидаты
def make_candidates(base, static, ctx, req_users, req_anchor, req_time, cell_mc, cell_geo,
                    n_mc=60, n_cell=60, n_recent=60, n_sess=40, n_sess_nb=60, geo_level="loc"):

    i2i = static.i2i
    msgc = static.msgc

    mc_code = base["mc_code"]
    loc_code = base["loc_code"]
    reg_code = base["reg_code"]

    loc_n2 = int(loc_code.max()) + 1
    reg_n2 = int(reg_code.max()) + 1
    n_items = len(mc_code)

    out = []

    for i in range(len(req_users)):
        anchor = int(req_anchor[i])
        anchor_mc = int(mc_code[anchor])
        anchor_reg = int(reg_code[anchor])

        messaged = ctx["messaged"][i]
        cand = {}

        def put(it, val=0.0):
            k = int(it)

            if k < 0 or k >= n_items:
                return

            if k == anchor:
                return

            if mc_code[k] != anchor_mc:
                return

            if reg_code[k] != anchor_reg:
                return

            if k in messaged:
                return

            if k not in cand or cand[k] < val:
                cand[k] = val

        # i2i-соседи якорного объявления
        row = i2i.getrow(anchor)
        for k, v in zip(row.indices, row.data):
            put(k, float(v))

        # соседи по сообщениям
        row2 = msgc.getrow(anchor)
        for k, v in zip(row2.indices, row2.data):
            put(k, float(v))

        # текущая сессия покупателя
        sess = ctx["sess_items"][i]
        for x in sess[-n_sess:]:
            put(x)

        # недавно просмотренные объявления
        # Недавно просмотренные объявления за последние 24 часа
        recent = ctx["recent_items"][i]
        recent_uniq = list(dict.fromkeys(
            int(x) for x in recent[::-1]
        ))[:n_recent]

        for x in recent_uniq:
            put(x)

        for x in recent_uniq:
            put(x)

        # i2i-окрестность недавних объявлений
        sess_nb = {}

        for x in recent_uniq[:20]:
            r = i2i.getrow(x)

            for k, v in zip(r.indices, r.data):
                kk = int(k)

                if sess_nb.get(kk, 0.0) < float(v):
                    sess_nb[kk] = float(v)

        if sess_nb:
            for k, v in sorted(
                sess_nb.items(),
                key=lambda z: -z[1]
            )[:n_sess_nb]:
                put(k, v)

        # топ объявлений микрокатегории
        items, _ = Static.cell_get(
            static.mc_top,
            anchor_mc
        )

        for it in items[:n_mc]:
            put(it)

        # топ объявлений микрокатегории и региона/локации
        # топ объявлений микрокатегории и локации
        loc_key = anchor_mc * loc_n2 + int(loc_code[anchor])
        items, _ = Static.cell_get(static.cell_top, loc_key)

        for it in items[:200]:
            put(it)

        # топ объявлений микрокатегории и региона
        reg_key = anchor_mc * reg_n2 + anchor_reg
        items, _ = Static.cell_get(static.cell_top_reg, reg_key)

        for it in items[:200]:
            put(it)

        out.append(
            np.fromiter(
                cand.keys(),
                dtype=np.int32,
                count=len(cand)
            )
        )

    return out


FEATURES = [
    "u_log_ev", "u_log_msg", "u_msg_rate", "u_last_age", "u_share_anchor_mc",
    "u_share_home_reg", "u_recent_msg", "u_log_distinct", "u_n_fav", "u_log_sess",
    "u_home_mc_eq_anchor", "u_home_reg_eq_anchor", "u_home_loc_eq_anchor",
    "u_sess_mc_eq_anchor", "u_sess_loc_eq_anchor", "u_sess_reg_eq_anchor",
    "a_log_views", "a_log_msgs", "a_log_nev",
    "j_mc_eq_anchor", "j_rg_eq_anchor", "j_lc_eq_anchor",
    "j_mc_eq_home", "j_rg_eq_home", "j_lc_eq_home",
    "j_mc_eq_sess", "j_lc_eq_sess", "j_geo_eq_cell", "j_mc_eq_cell",
    "j_log_views", "j_log_favs", "j_log_msgs", "j_contact_rate", "j_log_nev",
    "j_age_days", "j_active", "j_seen_by_user", "j_seen_age", "j_fav_by_user",
    "j_msg_by_user", "j_in_session", "j_in_recent", "j_recent_age", "j_log_i2i",
    "j_log_msgcooc", "j_log_i2i_sess", "j_log_attract",
]


def build_features(base, static, ctx, req_anchor, req_time, cands, cell_mc, cell_geo,
                   geo_level="loc"):
    stats = static.stats
    mc_code, reg_code, loc_code = base["mc_code"], base["reg_code"], base["loc_code"]
    views, favs, msgs = stats["views"], stats["favs"], stats["msgs"]
    last_t = stats["last_t"]
    nev = static.nev
    attract = static.attract
    contact_rate = static.contact_rate
    rows = []
    groups = []
    for i, ids in enumerate(cands):
        n = len(ids)
        if n == 0:
            rows.append(np.zeros((0, len(FEATURES)), dtype=np.float32))
            groups.append(0)
            continue
        anchor = int(req_anchor[i])
        t0 = req_time[i]
        a_mc, a_rg, a_lc = mc_code[anchor], reg_code[anchor], loc_code[anchor]
        h_mc, h_rg, h_lc = ctx["home_mc"][i], ctx["home_reg"][i], ctx["home_loc"][i]
        s_mc, s_rg, s_lc = ctx["sess_mc"][i], ctx["sess_reg"][i], ctx["sess_loc"][i]
        seen = ctx["seen"][i]
        faved = ctx["faved"][i]
        messaged = ctx["messaged"][i]
        sess_items = set(int(x) for x in ctx["sess_items"][i])
        sess_time = ctx["sess_time"][i]
        j_mc, j_rg, j_lc = mc_code[ids], reg_code[ids], loc_code[ids]
        j_v, j_f, j_m = views[ids], favs[ids], msgs[ids]
        j_cr = contact_rate[ids]
        j_nev = nev[ids]
        j_age = np.clip((static.cutoff - last_t[ids]) / DAY, 0, 60)
        j_active = (j_age <= 3.0).astype(np.float32)
        j_seen = np.fromiter((1.0 if int(x) in seen else 0.0 for x in ids), np.float32, n)
        j_seen_age = np.fromiter(((t0 - seen[int(x)]) / DAY if int(x) in seen else 30.0
                                  for x in ids), np.float32, n)
        j_fav = np.fromiter((1.0 if int(x) in faved else 0.0 for x in ids), np.float32, n)
        j_msg = np.fromiter((1.0 if int(x) in messaged else 0.0 for x in ids), np.float32, n)
        j_in_sess = np.fromiter((1.0 if int(x) in sess_items else 0.0 for x in ids), np.float32, n)
        recent_map = ctx["recent_map"][i]
        j_in_recent = np.fromiter((1.0 if int(x) in recent_map else 0.0 for x in ids), np.float32, n)
        j_recent_age = np.fromiter(
            ((t0 - recent_map[int(x)]) / DAY if int(x) in recent_map else 30.0 for x in ids),
            np.float32, n)
        r = static.i2i.getrow(anchor)
        i2i_map = {int(k): float(v) for k, v in zip(r.indices, r.data)}
        j_i2i = np.fromiter((i2i_map.get(int(x), 0.0) for x in ids), np.float32, n)
        r2 = static.msgc.getrow(anchor)
        m_map = {int(k): float(v) for k, v in zip(r2.indices, r2.data)}
        j_msim = np.fromiter((m_map.get(int(x), 0.0) for x in ids), np.float32, n)
        # максимум i2i-похожести на объявления текущей сессии
        sess_nb = {}
        for x in ctx["sess_items"][i][-40:]:
            rr = static.i2i.getrow(int(x))
            for k, v in zip(rr.indices, rr.data):
                kk = int(k)
                if sess_nb.get(kk, 0.0) < float(v):
                    sess_nb[kk] = float(v)
        j_i2i_sess = np.fromiter((sess_nb.get(int(x), 0.0) for x in ids), np.float32, n)
        f = np.column_stack([
            np.full(n, np.log1p(ctx["n_ev"][i])), np.full(n, np.log1p(ctx["n_msg"][i])),
            np.full(n, ctx["n_msg"][i] / max(ctx["n_ev"][i], 1.0)),
            np.full(n, ctx["last_age"][i]), np.full(n, ctx["share_anchor_mc"][i]),
            np.full(n, ctx["share_home_reg"][i]), np.full(n, ctx["recent_msg"][i]),
            np.full(n, np.log1p(ctx["n_dist"][i])), np.full(n, ctx["n_fav"][i]),
            np.full(n, np.log1p(ctx["n_sess"][i])),
            np.full(n, 1.0 if h_mc == a_mc else 0.0), np.full(n, 1.0 if h_rg == a_rg else 0.0),
            np.full(n, 1.0 if h_lc == a_lc else 0.0),
            np.full(n, 1.0 if s_mc == a_mc else 0.0), np.full(n, 1.0 if s_lc == a_lc else 0.0),
            np.full(n, 1.0 if s_rg == a_rg else 0.0),
            np.full(n, np.log1p(views[anchor])), np.full(n, np.log1p(msgs[anchor])),
            np.full(n, np.log1p(nev[anchor])),
            (j_mc == a_mc).astype(np.float32), (j_rg == a_rg).astype(np.float32),
            (j_lc == a_lc).astype(np.float32),
            (j_mc == h_mc).astype(np.float32), (j_rg == h_rg).astype(np.float32),
            (j_lc == h_lc).astype(np.float32),
            (j_mc == s_mc).astype(np.float32), (j_lc == s_lc).astype(np.float32),
            ((loc_code if geo_level == "loc" else reg_code)[ids] == cell_geo[i]).astype(np.float32),
            (j_mc == cell_mc[i]).astype(np.float32),
            np.log1p(j_v), np.log1p(j_f), np.log1p(j_m), j_cr, np.log1p(j_nev),
            j_age, j_active, j_seen, j_seen_age, j_fav, j_msg,
            j_in_sess, j_in_recent, np.clip(j_recent_age, 0, 60),
            np.log1p(j_i2i), np.log1p(j_msim),
            np.log1p(j_i2i_sess), np.log1p(attract[ids]),
        ]).astype(np.float32)
        rows.append(f)
        groups.append(n)
    X = np.vstack(rows) if rows else np.zeros((0, len(FEATURES)), dtype=np.float32)
    return X, np.array(groups, dtype=np.int32)


def heuristic_score(X, weights):
    w = np.array([weights.get(f, 0.0) for f in FEATURES], dtype=np.float32)
    return X @ w


def rank_from_scores(cands, scores, groups):
    out = {}
    off = 0
    for i, g in enumerate(groups):
        if g == 0:
            out[i] = []
            continue
        s = scores[off:off + g]
        ids = cands[i]
        off += g
        if len(s) == 0:
            out[i] = []
            continue
        k = min(len(s), 100)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        out[i] = ids[top]
    return out
