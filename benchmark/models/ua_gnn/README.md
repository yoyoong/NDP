# UA-GNN: Buchwald-Hartwig random split benchmark

Source: [seokhokang/reaction_yield_nn](https://github.com/seokhokang/reaction_yield_nn),
revision `4cef5d5982b39525ab06846b054618a9f5fbb46b`, Apache-2.0.
Paper: Kwon et al., *Uncertainty-aware prediction of chemical reaction yields with
graph neural networks*, Journal of Cheminformatics 14, 2 (2022),
https://doi.org/10.1186/s13321-021-00579-z.

The upstream repository publishes source and graph data, without trained model
weights. UA-GNN requires no pretraining: each split starts from random parameters.
For the common task interface, `--checkpoint benchmark/models/ua_gnn` identifies the
initialization configuration and fixed graph features. For `--mode evaluate`, it
identifies the independently trained model directory instead.

From the NDP project root, using the existing `test` environment:

```bash
python -m benchmark.models.ua_gnn.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark \
  --model ua_gnn --mode train-eval --checkpoint benchmark/models/ua_gnn \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 \
  --checkpoint-dir benchmark/models/ua_gnn/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/ua_gnn/random_splits
```

The assets are already prepared. The wildcard runs six ratios, five independent
repetitions per ratio (30 models), sequentially. Use
`split_70_30_random_5.json` to run five 70/30 repetitions only, or add
`--runs 70_30_Random1` to select one repetition. `--cpu` is supported. Both modules
also support direct script execution. Existing checkpoint directories are
protected from overwriting.

To re-evaluate saved models with the same MC draws:

```bash
python -m benchmark.yield_prediction_benchmark \
  --model ua_gnn --mode evaluate \
  --checkpoint 'benchmark/models/ua_gnn/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 --output-dir outputs/benchmark/yield_prediction/ua_gnn/evaluation
```

## Protocol

The six JSON collections use exactly the same 3955-row `FullCV_01` source order,
indices and split identities as YieldBERT. This worksheet supplies the complete
source table; its original train/test boundary is not used. Seeds are 42-46.
Training counts use `floor(3955 * train_fraction)`. Smaller training sets in each
repetition are nested within larger ones. There is no validation set. Each ratio
has one `split_<train>_<test>_random_5.json` containing five repetitions, with no
per-repetition directories or exported train/test tables.

| Train/test | Train rows | Test rows | Repetitions |
|---|---:|---:|---:|
| 70/30 | 2768 | 1187 | 5 |
| 50/50 | 1977 | 1978 | 5 |
| 30/70 | 1186 | 2769 | 5 |
| 20/80 | 791 | 3164 | 5 |
| 10/90 | 395 | 3560 | 5 |
| 5/95 | 197 | 3758 | 5 |

Defaults reproduce the official training/inference settings: node features 43,
bond features 8, MPNN hidden size 64, graph representation 1024, three NNConv/GRU
message-passing steps, three Set2Set steps, and a 512/512/two-output FNN with
dropout 0.1. The outputs are mean and log variance. The loss is
`0.9*MSE + 0.1*mean(error²*exp(-logvar)+logvar)`.

Each model trains for 500 fixed epochs with Adam, batch size 128, weight decay
1e-5, and learning rate 1e-3. MultiStepLR reduces the learning rate by 0.1 after
epochs 400 and 450. The training batch size is capped at the number of training
rows; `drop_last=True` matches upstream. Normalization uses only training-label
mean and **population** standard deviation (`ddof=0`, unlike YieldBERT's `ddof=1`).
Each epoch restores training mode. Training uses only the selected training rows;
the final checkpoint is scored without test-based selection.

Inference averages 30 FNN passes with dropout enabled, reverses normalization and
uses the shared scorer's default [0,100] clipping. Model seed 42 is the default;
inference uses a reproducible RNG scope, so reload/evaluation with the same batch
size repeats the same MC draws. `--epochs`, `--train-batch-size`, `--batch-size`,
`--learning-rate`, `--seed`, `--runs` and `--no-clip` work as for YieldBERT. Shorter
epoch counts are smoke tests; the LR milestones remain 400/450.

## Implementation and feature provenance

All model-specific code is in `benchmark/models/ua_gnn/yield_prediction.py`. The graph operations use
native PyTorch with the upstream parameter names and network structure; runtime
DGL installation is unnecessary. An optional numerical test compares outputs and
all parameter gradients against the unchanged upstream DGL model. Molecules are
encoded once per optimization batch, retaining their multiplicity in each
reaction. At inference the deterministic GNN embeddings are reused for the 30
stochastic FNN passes. No graph embeddings are reused between optimizer updates.

Preparation downloads the official `dataset_1_0.npz` and extracts a label-free
catalog of its 51 unique molecular graphs. Every official reaction string and
label is matched against the complete BH source table before preparation succeeds.
These fixed atom/bond features preserve the original RDKit preprocessing,
including the upstream replacement of `~` bonds by `-`. The catalog has no fitted
parameters or yield labels and requires no RDKit processing at runtime. This
adapter currently accepts molecules from this BH catalog; unknown molecules
raise an explicit error.

```text
benchmark/models/ua_gnn/
  config.json                         architecture, inference settings, feature checksum
  provenance.json                     source revisions, URLs, SHA-256 hashes
  source/                             unchanged upstream scripts, README, licenses
  checkpoints/random_splits/<run>/    weights, config, feature catalog and calibration
benchmark/data/Buchwald-Hartwig_Ahneman/
  Dreher_and_Doyle_input_data.xlsx     complete unchanged source workbook
  bh_smiles_reference.json            shared frozen chemistry catalog
  split_*_random_5.json               six ratio collections, 30 splits
  ua_gnn/upstream_graphs.npz           official graph dataset
  ua_gnn/molecule_graphs.npz           compact label-free feature catalog
```

Every saved checkpoint includes its feature catalog, `pytorch_model.bin`,
`config.json` and checkpoint-local `benchmark.json` (training settings, train-label
transform and split identity). Evaluation validates the input split identity.
Source snapshots and downloaded features are separate from learned weights.

Outputs match YieldBERT: `metrics.csv`, `metrics_summary.csv` (mean/population std
separately for each ratio), `metrics.json` and each run's `predictions.csv`,
`metrics.json`, `metadata.json`. R2 is unitless; MAE/RMSE are percentage points.

## Validation

All 20 related tests passed, including the optional DGL 1.1.3 output/gradient
comparison, MC-dropout reload reproducibility and the existing YieldBERT tests.
A complete 500-epoch run of `70_30_Random1` produced R2 **0.968902**, MAE
**2.998805** and RMSE **4.732730** on 1187 test reactions. This validates one
repetition; the other 29 full benchmarks have not been run. The checkpoint is
under `checkpoints/verification/70_30_Random1/`, and results and validation metadata
are under `outputs/benchmark/yield_prediction/ua_gnn/verification/` in the project.
The documented training command uses a separate `checkpoints/random_splits/`
directory, so all 30 models can start independently.
