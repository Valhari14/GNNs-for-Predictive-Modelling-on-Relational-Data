# GNN Components for Predictive Modelling on Relational Data

Evaluating existing GNNs and their components to determine design choices for relational data. Built on [RelBench](https://arxiv.org/abs/2407.20060), it starts from a GraphSAGE baseline and adds route-based message passing, attention and PNA aggregation, alongside [RelGNN](https://arxiv.org/abs/2502.06784). Every model is tuned on every database and compared on test AUROC.

## Scope

| Database | Task | Type / metric |
|---|---|---|
| rel-f1 | driver-top3 | binary classification, AUROC |
| rel-avito | user-clicks | binary classification, AUROC |
| rel-arxiv | paper-citation | binary classification, AUROC |

| Cell | Model |
|---|---|
| C1 | GraphSAGE |
| C2 | GraphSAGE + routes |
| C3 | GraphSAGE + routes + attention |
| C4 | GraphSAGE + PNA |
| C5 | RelGNN |
| C8 | RelGNN + PNA |
| C6, C7 (tier 2) | routes + PNA, attention + PNA |

## Method

**Tuning.** Every model gets the same grid and procedure on each database.

| Hyperparameter | Values |
|---|---|
| learning rate | 0.001, 0.005, 0.01 |
| batch size | 256, 512 |
| hidden size | 128, 256 |
| layers | 1, 2 |
| dropout (after each layer's ReLU) | 0, 0.2 |
| attention heads (attention models only) | 1, 2, 4, 8 |

**Fixed for all models.**
- Adam, binary cross-entropy, neighbour sampler `[512, 256]` (2 hops, uniform, temporal).
- Up to 50 epochs, early stopping on validation AUROC (patience 5), best-validation state kept. At most 2,000 steps per epoch, as in RelBench.
- PNA aggregators (mean, max, min, std) and scalers (identity, amplification, attenuation) are fixed.
- RelGNN's `simplified_MP` and self-loop positional encoding are off.

**Selection and evaluation.**
- One run per combination with seed 0. The combination with the best validation AUROC is selected per model and database.
- The selected combination is rerun with seeds 1, 2, 3, and test is evaluated once at the best-validation epoch.
- Reported as mean ± SD of test AUROC. Differences between models use a paired bootstrap 95% CI over test rows, and a difference counts as supported if the CI excludes zero. The analysis is exploratory, with no multiple-comparison correction.
- Evaluation regime is RelBench's default: `get_db()` with its default argument and `include_task_tables = none`.

**Implementation notes.**
- C2 is our implementation: RelGNN's route extraction and composite message passing, with `SAGEConv` (sum) in place of attention.
- Routes follow RelGNN's rule, which treats every table with two or more foreign keys as a bridge.
- Settings are in [`configs/experiment.yaml`](configs/experiment.yaml).

## Data

| Database / task | train / val / test | val / test cut-off |
|---|---|---|
| rel-f1 / driver-top3 | 1,353 / 588 / 726 | 2005-01-01 / 2010-01-01 |
| rel-avito / user-clicks | 59,454 / 21,183 / 47,996 | 2015-05-08 / 2015-05-14 |
| rel-arxiv / paper-citation | 534,233 / 155,845 / 193,696 | 2022-01-01 / 2023-01-01 |

Split sizes match RelBench on all three databases (`src/data_check.py`).

## Status

C1 to C3 are implemented and data checks are done. C4 to C8, the tuning driver, the bootstrap analysis and all tuned runs are still to do.

## Repository layout

```
configs/    experiment.yaml (fixed settings, grid), tasks.yaml
src/
  run.py            train one model / setting (tune or final stage)
  models.py         C1, C2, C3
  common.py         data loading and helpers
  data_check.py     split-size check against expected values
  degree_check.py   share of test entities above the sampler cap
  record_env.py     writes results/environment.json
  text_embedder.py  GloVe text embedding
results/    environment and data-check outputs
REPORT.md   environment, data checks, results
```

## Setup

Tested with Python 3.10, torch 2.5.1+cu121, torch_geometric 2.8.0, relbench 3.1.0 (full versions in `results/environment.json`).

```bash
# torch and pyg-lib are CUDA-specific and installed separately
pip install pyg_lib -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
pip install -r requirements.txt
```

## Usage

Run from the repository root.

```bash
python src/data_check.py --database rel-f1

python src/run.py --database rel-f1 --model c1_graphsage --stage tune \
    --lr 0.005 --batch_size 512 --channels 128 --num_layers 2 --dropout 0.2
```

Models: `c1_graphsage`, `c2_routes`, `c3_attention` (`--heads` for the attention model). `--stage final` uses seeds 1, 2, 3 by default. Each run writes a JSON and the per-row test predictions to `results/`.

## References

- [RelBench: A Benchmark for Deep Learning on Relational Databases](https://arxiv.org/abs/2407.20060)
- [RelBench v2: A Large-Scale Benchmark and Repository for Relational Data](https://arxiv.org/abs/2602.12606)
- [RelGNN: Composite Message Passing for Relational Deep Learning](https://arxiv.org/abs/2502.06784) ([code](https://github.com/snap-stanford/RelGNN))
