# REPORT

**Evaluation regime:** RelBench default. `dataset.get_db()` with its default argument (database frozen at the test cut-off), `include_task_tables = none`. Test evaluated once per final run, at the best-validation epoch.

## Environment
`results/environment.json`: Python 3.10.20, torch 2.5.1+cu121, torch_geometric 2.8.0.post1, pyg-lib 0.4.0+pt25cu121, pytorch-frame 0.3.0, relbench 3.1.0, sentence-transformers 5.7.0. The GPU of each run is recorded in its JSON.

## Data checks
| Database / task | train / val / test | val / test cut-off |
|---|---|---|
| rel-f1 / driver-top3 | 1,353 / 588 / 726 | 2005-01-01 / 2010-01-01 |
| rel-avito / user-clicks | 59,454 / 21,183 / 47,996 | 2015-05-08 / 2015-05-14 |
| rel-arxiv / paper-citation | 534,233 / 155,845 / 193,696 | 2022-01-01 / 2023-01-01 |

All match the brief. Hugging Face snapshots: `stanford-star/relbench-v1` `21d7284d…` (rel-f1, rel-avito), `stanford-star/relbench-v2-extra` `6b02dae3…` (rel-arxiv).

Share of test entities above the sampler cap `[512, 256]`: to compute (`src/degree_check.py`).

## Tuning
_Per database: selected combination per model, its validation AUROC, parameter count, time._

## Results (test AUROC, mean ± SD over seeds 1, 2, 3)
_To fill._

## Comparisons (paired bootstrap 95% CI)
_To fill._

## Deviations and questions
- C2 (routes without attention) is our implementation (brief Section 6.2): RelGNN's route extraction (identical output to `get_atomic_routes`, checked) and composite message passing, with `SAGEConv` (sum) in place of attention.
- RelGNN's route rule treats every table with two or more foreign keys as a bridge, including tables with features (for example `AdsInfo` on rel-avito). Followed as published.
- The published RelBench configuration (sampler 128) is not in the grid. Its reproduction under the shared configuration is in `archive/shared_config/REPORT.md`: C1 76.81 / 65.67 / 82.53 against published 75.54 / 65.90 / 82.50.
- At most 2,000 steps per epoch (RelBench). Binds only at batch size 256 on rel-arxiv (2,087 batches per epoch).
- Early stopping counts an epoch as an improvement only if validation AUROC strictly increases.
- Test AUROC is computed with `task.evaluate` on the unmasked test table, so the per-row predictions carry labels.
- `data_state` lists every Hugging Face snapshot in the cache, not only the one loaded.
