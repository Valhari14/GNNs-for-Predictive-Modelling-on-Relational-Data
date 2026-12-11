import json
import os
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_cfg():
    """Returns (experiment config with 'fixed' and 'grid', tasks)."""
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    tasks = yaml.safe_load((ROOT / "configs" / "tasks.yaml").read_text())
    assert cfg["fixed"]["include_task_tables"] == "none", "label tables must not be added"
    assert cfg["fixed"]["upto_test_timestamp"] is True, "RelBench default evaluation regime only"
    return cfg, tasks


def load_dataset_and_task(database, task_name):
    """Returns dataset, task, db (frozen at test cut-off, RelBench default)."""
    from relbench import load_dataset

    dataset = load_dataset(database)
    task = dataset.load_task(task_name)
    db = dataset.get_db()  # default argument: upto_test_timestamp=True
    return dataset, task, db


def split_sizes(task):
    # get_table is uncached: build once. Test is masked (input cols only) but has all rows.
    return {s: len(task.get_table(s).df) for s in ["train", "val", "test"]}


def data_state(dataset):
    """Best-effort record of the data state: relbench version, HF cache snapshots, cut-offs."""
    import relbench

    out = {
        "relbench_version": relbench.__version__,
        "val_timestamp": str(dataset.val_timestamp),
        "test_timestamp": str(dataset.test_timestamp),
        "hf_snapshots": [],
    }
    try:
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        hub = Path(os.environ.get("HF_HUB_CACHE", hub))
        for repo in sorted(hub.glob("datasets--stanford-star--*")):
            out["hf_snapshots"].append(
                {repo.name: sorted(p.name for p in (repo / "snapshots").glob("*"))}
            )
    except Exception as e:  # noqa: BLE001
        out["hf_snapshots_error"] = repr(e)
    return out


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
