"""Gate-1 data check: table names, row counts, split sizes vs expected. Exits 1 on mismatch."""
import argparse
import sys

from common import data_state, dump_json, ROOT, load_cfg, load_dataset_and_task, split_sizes

p = argparse.ArgumentParser()
p.add_argument("--database", required=True)
args = p.parse_args()

_, tasks = load_cfg()
t = tasks[args.database]
dataset, task, db = load_dataset_and_task(args.database, t["task"])

print(f"database={args.database} task={t['task']} regime=get_db() default (frozen at test cut-off)")
print(f"val_timestamp={dataset.val_timestamp} test_timestamp={dataset.test_timestamp}")
print(f"task_type={task.task_type} entity_table={task.entity_table} target={task.target_col}")
print("\nTables (rows):")
for name, table in db.table_dict.items():
    print(f"  {name}: {len(table.df)}")
sizes = split_sizes(task)
print(f"\nsplit sizes: {sizes}\nexpected:    {t['expected']}")
dump_json(
    {"tables": {n: len(tb.df) for n, tb in db.table_dict.items()}, "splits": sizes,
     "expected": t["expected"], "data_state": data_state(dataset)},
    ROOT / "results" / "data_checks" / f"{args.database}.json",
)
if sizes != t["expected"]:
    print("MISMATCH: stop and report.")
    sys.exit(1)
print("OK")
