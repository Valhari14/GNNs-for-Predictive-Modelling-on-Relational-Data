"""Train one model with one hyperparameter combination on one database, for one or more seeds.

Based on relbench examples/gnn_entity.py (RelBench 3 API). Fixed settings come from
configs/experiment.yaml; the tuned settings are given on the command line and must be grid values.
Validation AUROC after every epoch, early stopping, best-validation state kept.
  --stage tune   validation only, test is not touched
  --stage final  test evaluated once at the best-validation state; per-row predictions saved
Output: results/{stage}/{model}/{database}/{combination}/seed{n}.json (+ seed{n}_test_preds.csv)
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import pandas as pd
import torch
from torch.nn import BCEWithLogitsLoss
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything

from common import ROOT, Timer, data_state, dump_json, load_cfg, load_dataset_and_task
from models import ATTENTION_MODELS, MODELS, RDLModel, atomic_routes
from relbench.base import TaskType
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal
from text_embedder import GloveTextEmbedding

p = argparse.ArgumentParser()
p.add_argument("--database", required=True)
p.add_argument("--model", required=True, choices=MODELS)
p.add_argument("--stage", required=True, choices=["tune", "final"])
p.add_argument("--lr", type=float, required=True)
p.add_argument("--batch_size", type=int, required=True)
p.add_argument("--channels", type=int, required=True)
p.add_argument("--num_layers", type=int, required=True)
p.add_argument("--dropout", type=float, required=True)
p.add_argument("--heads", type=int, default=None, help="attention models only")
p.add_argument("--seeds", type=int, nargs="+", default=None,
               help="default: tuning_seed (tune) or final_seeds (final)")
p.add_argument("--max_epochs", type=int, default=None, help="smoke test only; writes to results/smoke")
p.add_argument("--cache_dir", default=os.path.expanduser("~/.cache/relbench_examples"))
p.add_argument("--force", action="store_true", help="overwrite existing results")
args = p.parse_args()

cfg, tasks = load_cfg()
fixed, grid = cfg["fixed"], cfg["grid"]
hp = {k: getattr(args, k) for k in ["lr", "batch_size", "channels", "num_layers", "dropout"]}
if args.model in ATTENTION_MODELS:
    hp["heads"] = args.heads
elif args.heads is not None:
    p.error("--heads is only for attention models")
for k, v in hp.items():
    if v not in grid[k]:
        p.error(f"--{k} {v} is not a grid value {grid[k]}")
combination = "_".join(f"{k}{v}" for k, v in hp.items())
smoke = args.max_epochs is not None
max_epochs = args.max_epochs or fixed["max_epochs"]
seeds = args.seeds or ([fixed["tuning_seed"]] if args.stage == "tune" else fixed["final_seeds"])
task_name = tasks[args.database]["task"]
out_dir = ROOT / "results" / ("smoke" if smoke else args.stage) / args.model / args.database / combination

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_num_threads(1)
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

# ---------------- data and graph (timed separately) ----------------
with Timer() as t_load:
    dataset, task, db = load_dataset_and_task(args.database, task_name)
assert task.task_type == TaskType.BINARY_CLASSIFICATION
tables = {s: task.get_table(s) for s in ["train", "val", "test"]}
sizes = {s: len(t.df) for s, t in tables.items()}
if sizes != tasks[args.database]["expected"]:
    raise SystemExit(f"split sizes {sizes} != expected {tasks[args.database]['expected']}")

stypes_path = Path(f"{args.cache_dir}/{args.database}/stypes.json")
if stypes_path.exists():
    col_to_stype_dict = json.loads(stypes_path.read_text())
    for cols in col_to_stype_dict.values():
        for col, s in cols.items():
            cols[col] = stype(s)
else:
    col_to_stype_dict = get_stype_proposal(db)
    stypes_path.parent.mkdir(parents=True, exist_ok=True)
    stypes_path.write_text(json.dumps(col_to_stype_dict, indent=2, default=str))

with Timer() as t_graph:
    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=col_to_stype_dict,
        text_embedder_cfg=TextEmbedderConfig(text_embedder=GloveTextEmbedding(device="cpu"), batch_size=256),
        cache_dir=f"{args.cache_dir}/{args.database}/materialized",
        remove_columns=task.hidden_columns(),
    )
inputs = {s: get_node_train_table_input(table=t, task=task) for s, t in tables.items()}
state = data_state(dataset)
print(f"preprocessing: load={t_load.seconds:.1f}s graph={t_graph.seconds:.1f}s", flush=True)
if args.model == "c2_routes":
    print("atomic routes:", *atomic_routes(data.edge_types), sep="\n  ")


def loader(split):
    ti = inputs[split]
    return NeighborLoader(
        data, num_neighbors=fixed["num_neighbors"], time_attr="time",
        input_nodes=ti.nodes, input_time=ti.time, transform=ti.transform,
        batch_size=hp["batch_size"], temporal_strategy=fixed["temporal_strategy"],
        shuffle=split == "train", num_workers=fixed["num_workers"],
    )


@torch.no_grad()
def predict(model, split):
    model.eval()
    out = [torch.sigmoid(model(b.to(device), task.entity_table)).view(-1).cpu() for b in loader(split)]
    return torch.cat(out).numpy()


def train_epoch(model, optimizer, train_loader, loss_fn):
    model.train()
    loss_sum = n = steps = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch, task.entity_table).view(-1)
        loss = loss_fn(pred.float(), batch[task.entity_table].y.float())
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * pred.size(0)
        n += pred.size(0)
        steps += 1
        if steps >= fixed["max_steps_per_epoch"]:
            break
    return loss_sum / n, steps


for seed in seeds:
    json_path = out_dir / f"seed{seed}.json"
    if json_path.exists() and not args.force:
        print(f"skip existing {json_path}")
        continue

    seed_everything(seed)
    train_loader = loader("train")
    model = RDLModel(args.model, data, col_stats_dict, hp["channels"], hp["num_layers"],
                     hp["dropout"], hp.get("heads")).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    loss_fn = BCEWithLogitsLoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    epochs, best_val, best_epoch, best_state, wait = [], -math.inf, None, None, 0
    with Timer() as t_total:
        for epoch in range(1, max_epochs + 1):
            with Timer() as t_tr:
                loss, steps = train_epoch(model, optimizer, train_loader, loss_fn)
            with Timer() as t_va:
                val_auc = task.evaluate(predict(model, "val"), tables["val"])[fixed["metric"]]
            epochs.append({"epoch": epoch, "train_loss": loss, "val_auroc": val_auc, "steps": steps,
                           "train_s": t_tr.seconds, "val_s": t_va.seconds})
            print(f"[{args.model} {args.database} {combination} seed{seed}] epoch {epoch} "
                  f"loss {loss:.4f} val {val_auc:.4f} ({t_tr.seconds + t_va.seconds:.0f}s)", flush=True)
            if val_auc > best_val:
                best_val, best_epoch, wait = val_auc, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= fixed["patience"]:
                    break
    peak_mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

    result = {
        "model": args.model, "database": args.database, "task": task_name, "stage": args.stage,
        "smoke_test": smoke, "seed": seed, "hyperparameters": hp, "combination": combination,
        "fixed": fixed, "max_epochs": max_epochs, "split_sizes": sizes, "data_state": state,
        "evaluation_regime": "RelBench default: dataset.get_db(), frozen at the test cut-off",
        "gpu": gpu, "num_params": n_params, "epochs": epochs, "stopped_epoch": len(epochs),
        "best_epoch": best_epoch, "best_val_auroc": best_val, "test_auroc": None,
        "train_time_total_s": t_total.seconds, "peak_gpu_mem_mb": peak_mem,
        "preprocessing": {"load_dataset_and_db_s": t_load.seconds, "graph_build_s": t_graph.seconds},
    }

    if args.stage == "final":  # single test evaluation, at the best-validation state
        model.load_state_dict(best_state)
        test_pred = predict(model, "test")
        test_full = task.get_table("test", mask_input_cols=False)  # labels, for evaluation only
        result["test_auroc"] = task.evaluate(test_pred, test_full)[fixed["metric"]]
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            task.entity_col: test_full.df[task.entity_col].to_numpy(),
            task.time_col: test_full.df[task.time_col].to_numpy(),
            "label": test_full.df[task.target_col].to_numpy(),
            "score": test_pred,
        }).to_csv(out_dir / f"seed{seed}_test_preds.csv", index=False)
        print(f"[{args.model} {args.database} {combination} seed{seed}] best epoch {best_epoch} "
              f"val {best_val:.4f} test {result['test_auroc']:.4f}")

    dump_json(result, json_path)
