"""Fraction of seed entities whose time-valid neighbourhood exceeds the sampling cap, per edge type.

For every table that references the entity table by a foreign key, count for each seed row
(entity id, seed time) the child rows with that id and child time <= seed time: the true hop-1
degree. The caps are the fixed num_neighbors (hop 1 and hop 2). Foreign keys of the entity table
itself give at most one neighbour and are skipped. Reads only the tables (no graph build).
Output: results/data_checks/{database}_degree.json
"""
import argparse

import numpy as np
import pandas as pd

from common import ROOT, dump_json, load_cfg, load_dataset_and_task

p = argparse.ArgumentParser()
p.add_argument("--database", required=True)
args = p.parse_args()

cfg, tasks = load_cfg()
tcfg = tasks[args.database]
caps = cfg["fixed"]["num_neighbors"]
_, task, db = load_dataset_and_task(args.database, tcfg["task"])
entity = task.entity_table


def seconds(series):
    """Datetime column -> int64 seconds; NaT -> None mask."""
    s = pd.to_datetime(series)
    return s.values.astype("datetime64[s]").astype("int64"), s.isna().values


def neighbour_counts(child_ids, child_t, seed_ids, seed_t):
    """Number of child rows per seed with the same id and child time <= seed time."""
    t0 = min(child_t.min(), seed_t.min())
    k = max(child_t.max(), seed_t.max()) - t0 + 2
    keys = np.sort(child_ids * k + (child_t - t0 + 1))
    hi = np.searchsorted(keys, seed_ids * k + (seed_t - t0 + 1), side="right")
    lo = np.searchsorted(keys, seed_ids * k, side="left")
    return hi - lo


splits = {s: task.get_table(s).df for s in ["train", "val", "test"]}
# edge types: child table, fkey column pointing at the entity table
edges = [(name, col) for name, t in db.table_dict.items()
         for col, target in t.fkey_col_to_pkey_table.items() if target == entity]

result = {"entity_table": entity, "caps": caps, "edge_types": {}}
over = {s: {c: np.zeros(len(df), dtype=bool) for c in caps} for s, df in splits.items()}
for child, col in edges:
    cdf = db.table_dict[child].df
    cdf = cdf[cdf[col].notna()]
    time_col = db.table_dict[child].time_col
    if time_col is None:  # static child table: all rows valid at any seed time
        child_t = np.zeros(len(cdf), dtype="int64")
    else:
        child_t, nat = seconds(cdf[time_col])
        child_t[nat] = child_t[~nat].min() if (~nat).any() else 0
    child_ids = cdf[col].values.astype("int64")
    name = f"{child}.{col}"
    result["edge_types"][name] = {}
    for s, df in splits.items():
        seed_t, _ = seconds(df[task.time_col])
        n = neighbour_counts(child_ids, child_t, df[task.entity_col].values.astype("int64"), seed_t)
        result["edge_types"][name][s] = {
            **{f"frac_gt_{c}": float((n > c).mean()) for c in caps},
            "max": int(n.max()), "median": float(np.median(n)),
        }
        for c in caps:
            over[s][c] |= n > c

result["any_edge_type"] = {
    s: {f"frac_gt_{c}": float(over[s][c].mean()) for c in caps} for s in splits}

print(f"database={args.database} task={tcfg['task']} entity_table={entity} caps={caps}")
print("fraction of seeds with more time-valid neighbours than the cap (train / val / test)")
for name, r in result["edge_types"].items():
    print(f"\n{name}  (train max {r['train']['max']}, median {r['train']['median']:.0f})")
    for c in caps:
        print(f"  >{c}: " + " / ".join(f"{r[s][f'frac_gt_{c}']:.3f}" for s in splits))
print("\nany edge type")
for c in caps:
    print(f"  >{c}: " + " / ".join(f"{result['any_edge_type'][s][f'frac_gt_{c}']:.3f}" for s in splits))
dump_json(result, ROOT / "results" / "data_checks" / f"{args.database}_degree.json")
