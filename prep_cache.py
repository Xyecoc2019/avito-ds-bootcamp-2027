"""Базовый кэш данных: плотные индексы item/user, события, отсортированные по (user, time).

Запуск: python prep_cache.py  (лог пишется в cache/prep.log)
"""
import os
import time

import numpy as np
import polars as pl

D = r"X:\Downloads\bootcamp_w1_2027\bootcamp_w1_2027\public_dataset"
CACHE = r"X:\project_non\bootcamp_w1_2027\cache"
os.makedirs(CACHE, exist_ok=True)
LOG = open(f"{CACHE}/prep.log", "a", buffering=1)

ETYPE = {"view": 0, "favorite": 1, "first_text_message": 2}


def log(msg, t):
    LOG.write(f"[{time.time() - t:7.1f}s] {msg}\n")
    LOG.flush()
    print(f"[{time.time() - t:7.1f}s] {msg}", flush=True)


def main():
    t = time.time()
    cat = pl.read_parquet(D + r"\catalog.parquet")

    # Удаляем единственную некорректную запись каталога
    cat = cat.filter(pl.col("item_id") != -2147483648)

    # Сортировка каталога по item_id
    order = np.argsort(cat["item_id"].to_numpy())

    item_ids = cat["item_id"].to_numpy().astype(np.int32)[order]
    mc = cat["microcat_id"].to_numpy().astype(np.int32)[order]
    reg = cat["region_id"].to_numpy().astype(np.int32)[order]
    loc = cat["location_id"].to_numpy().astype(np.int32)[order]

    print(f"Catalog items: {len(item_ids)}")
    print(f"Invalid IDs: {(item_ids == -2147483648).sum()}")
    del cat, order
    np.save(f"{CACHE}/item_ids.npy", item_ids)
    np.save(f"{CACHE}/item_mc.npy", mc)
    np.save(f"{CACHE}/item_reg.npy", reg)
    np.save(f"{CACHE}/item_loc.npy", loc)
    log(f"catalog: {len(item_ids)} items, mc={len(np.unique(mc))}, reg={len(np.unique(reg))}, loc={len(np.unique(loc))}", t)

    t = time.time()
    h = pl.read_parquet(D + r"\history.parquet")
    log(f"history read: {h.shape}", t)

    t = time.time()
    h = h.with_columns(pl.col("event_type").replace(ETYPE).cast(pl.Int8).alias("et"))
    log("event_type mapped", t)

    t = time.time()
    item_map = pl.DataFrame({"item_id": item_ids, "dense_item": np.arange(len(item_ids), dtype=np.int32)})
    h = h.join(item_map, on="item_id", how="left")
    log("item join", t)

    t = time.time()
    users = np.unique(h["user_id"].to_numpy()).astype(np.int32)
    user_map = pl.DataFrame({"user_id": users, "dense_user": np.arange(len(users), dtype=np.int32)})
    h = h.join(user_map, on="user_id", how="left")
    log(f"user join: {len(users)} users", t)

    t = time.time()
    h = h.sort(["dense_user", "event_time_offset_us"], maintain_order=False)
    log("sorted", t)

    t = time.time()
    n_before = h.height
    h = h.filter(pl.col("dense_item").is_not_null())
    log(f"kept only catalog items: {h.height}/{n_before}", t)

    t = time.time()
    ev_user = h["dense_user"].to_numpy().astype(np.int32)
    ev_item = h["dense_item"].to_numpy().astype(np.int32)
    ev_type = h["et"].to_numpy().astype(np.int8)
    ev_time = h["event_time_offset_us"].to_numpy().astype(np.int64)
    log("to numpy", t)

    np.save(f"{CACHE}/users.npy", users)
    np.save(f"{CACHE}/ev_user.npy", ev_user)
    np.save(f"{CACHE}/ev_item.npy", ev_item)
    np.save(f"{CACHE}/ev_type.npy", ev_type)
    np.save(f"{CACHE}/ev_time.npy", ev_time)
    log(f"saved: events={len(ev_user)} t=[{ev_time.min()},{ev_time.max()}]", t)


if __name__ == "__main__":
    main()
