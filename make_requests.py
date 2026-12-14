"""Построение наборов запросов (тест + валидация) и меток R_q."""
import numpy as np
import polars as pl

from i2i_lib import DAY, item_index, user_index

D = r"X:\Downloads\bootcamp_w1_2027\bootcamp_w1_2027\public_dataset"


def load_test_requests(base):
    for name in ("requests", "requests_extra"):
        df = pl.read_parquet(D + rf"\{name}.parquet")
        d = {
            "request_id": df["request_id"].to_list(),
            "user": user_index(base, df["user_id"].to_numpy()),
            "anchor": item_index(base, df["anchor_item_id"].to_numpy()),
            "time": df["anchor_view_offset_us"].to_numpy().astype(np.int64),
            "raw_user": df["user_id"].to_numpy().astype(np.int32),
            "raw_anchor": df["anchor_item_id"].to_numpy().astype(np.int32),
        }
        yield name, d


def build_window_requests(base, t0, t1, max_requests=None, seed=0):
    """Запросы по протоколу площадки: все различные просмотренные item'ы в окне."""
    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])
    sel = (ev_type == 0) & (ev_time >= t0) & (ev_time < t1)
    u = ev_user[sel]
    it = ev_item[sel]
    tt = ev_time[sel]
    del sel
    # дедуп по (user, item): оставляем последний просмотр
    key = u.astype(np.int64) * base["n_items"] + it
    order = np.lexsort((tt, key))
    key_s, tt_s, it_s = key[order], tt[order], it[order]
    last = np.ones(len(key_s), dtype=bool)
    last[:-1] = key_s[1:] != key_s[:-1]
    u_s = u[order][last]
    it_s = it_s[last]
    tt_s = tt_s[last]
    print(f"    window requests: {len(u_s)} (users {len(np.unique(u_s))})", flush=True)
    if max_requests is not None and len(u_s) > max_requests:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(u_s), max_requests, replace=False)
        pick.sort()
        u_s, it_s, tt_s = u_s[pick], it_s[pick], tt_s[pick]
    raw_user = base["users"][u_s]
    raw_anchor = base["item_ids"][it_s]
    rid = [f"r_{int(ru)}_{int(ri)}" for ru, ri in zip(raw_user, raw_anchor)]
    return {"request_id": rid, "user": u_s, "anchor": it_s, "time": tt_s,
            "raw_user": raw_user, "raw_anchor": raw_anchor}



def build_labels(
    base,
    req_users,
    req_anchors,
    cutoff,
    window_us=24 * 3600 * 1_000_000,
):
    """Метки: первое сообщение пользователя по объявлению
    в течение 24 часов после общего cutoff.
    """

    ev_user = np.asarray(base["ev_user"])
    ev_item = np.asarray(base["ev_item"])
    ev_type = np.asarray(base["ev_type"])
    ev_time = np.asarray(base["ev_time"])

    # Все события первого сообщения
    msg_idx = np.flatnonzero(ev_type == 2)

    msg_users = ev_user[msg_idx]
    msg_items = ev_item[msg_idx]
    msg_times = ev_time[msg_idx]

    # Сортировка по user, item, time:
    # для каждой пары user-item первым будет самое раннее сообщение.
    order = np.lexsort((msg_times, msg_items, msg_users))

    pu = msg_users[order]
    pi = msg_items[order]
    pt = msg_times[order]

    first = np.ones(len(pu), dtype=bool)

    if len(first) > 1:
        first[1:] = (
            (pu[1:] != pu[:-1])
            | (pi[1:] != pi[:-1])
        )

    pu = pu[first]
    pi = pi[first]
    pt = pt[first]

    # Возвращаем сортировку по user, time,
    # чтобы searchsorted по времени работал корректно.
    time_order = np.lexsort((pt, pu))

    pu = pu[time_order]
    pi = pi[time_order]
    pt = pt[time_order]

    # Группировка сообщений по пользователям
    if len(pu) == 0:
        return {}

    bounds = np.flatnonzero(
        np.r_[True, pu[1:] != pu[:-1]]
    )
    bounds = np.r_[bounds, len(pu)]

    msg_by_user = {}

    for a, b in zip(bounds[:-1], bounds[1:]):
        u = int(pu[a])
        msg_by_user[u] = (pi[a:b], pt[a:b])

    # Единое окно меток для всех запросов
    cutoff = int(cutoff)
    end_time = cutoff + int(window_us)

    labels = {}

    for i in range(len(req_users)):
        u = int(req_users[i])

        if u not in msg_by_user:
            continue

        items, times = msg_by_user[u]

        lo = np.searchsorted(times, cutoff, side="right")
        hi = np.searchsorted(times, end_time, side="right")

        if hi <= lo:
            continue

        anchor = int(req_anchors[i])

        relevant = set(
            int(x)
            for x in items[lo:hi]
            if int(x) != anchor
        )

        if relevant:
            labels[i] = relevant

    return labels



def labels_to_raw(base, labels):
    """Перевод меток в исходные item_id (для метрик)."""
    return {i: {int(base["item_ids"][x]) for x in v} for i, v in labels.items()}
