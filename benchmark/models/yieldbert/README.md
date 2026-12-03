# YieldBERT: Buchwald–Hartwig random split benchmark

This benchmark independently fine-tunes the official RXNFP MLM-pretrained BERT on
30 new splits: five repetitions each of 70/30, 50/50, 30/70, 20/80, 10/90 and 5/95.
Each ratio has one JSON containing all five repetitions, indices and shared source
metadata; there are no per-split
train/test CSV exports or top-level `benchmark.json` run manifest.

Upstream: https://github.com/rxn4chemistry/rxn_yields

Run from the repository root with the `test` conda environment:

```bash
python -m benchmark.models.yieldbert.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model yieldbert --mode train-eval \
  --checkpoint benchmark/models/yieldbert/pretrained/bert_pretrained \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --epochs 10 --train-batch-size 16 --batch-size 32 --gpu 6 \
  --output-dir outputs/benchmark/yield_prediction/yieldbert/random_splits
```

The assets and all six ratio JSONs (30 splits) are already prepared locally. The preparation
command recreates them deterministically; `--seed 42 --repeats 5` are the defaults.
Replace `--gpu 6` with `--cpu` for CPU execution. The benchmark command trains and
evaluates all 30 models sequentially. To run one ratio, change the split argument to
`benchmark/data/Buchwald-Hartwig_Ahneman/split_70_30_random_5.json`. That one file
runs all five repetitions. Select individual repetitions with
`--runs 70_30_Random1 70_30_Random3`. Both modules also support direct script execution.

## Index format and data alignment

```text
benchmark/models/yieldbert/
  pretrained/bert_pretrained/                  original MLM BERT, config, vocabulary
  source/                                     upstream snapshots, licenses
  checkpoints/random_splits/<ratio>_Random<N>/ independently trained regressors
  provenance.json                             pinned URLs, revisions, SHA-256 hashes
benchmark/data/Buchwald-Hartwig_Ahneman/       shared by all six models
  Dreher_and_Doyle_input_data.xlsx              one unchanged source workbook
  bh_smiles_reference.json                     frozen chemistry catalog
  split_70_30_random_5.json                     five 70/30 random splits
  split_50_50_random_5.json                     five 50/50 random splits
  split_30_70_random_5.json                     five 30/70 random splits
  split_20_80_random_5.json                     five 20/80 random splits
  split_10_90_random_5.json                     five 10/90 random splits
  split_05_95_random_5.json                     five 5/95 random splits
```

The JSON collection has `version: 2`, `ratio`, `n_rows`, `n_repeats`, `definition`
and `splits`. The common `definition` records the dataset, ratios and source
(path, checksum, workbook sheet and chemistry reference) once. Each `splits` entry
records `name`, `repeat`, `seed`, `identity`, `row_indices_sha256` and `row_indices`
(`train`, `val`, `test`). There are no model names or checkpoint paths. Relative
source paths are resolved against the JSON's parent directory. The evaluator
expands every entry into an independent training/evaluation run; legacy single-run
JSONs remain readable. The six former per-ratio folders have been removed.

Indices are zero-based row positions in the unchanged workbook's `FullCV_01`
sheet (3955 experiments). This sheet supplies a fixed complete source table; the
original official FullCV train/test partitions are not used. Random permutations
use NumPy `default_rng` with seeds 42–46. For the same repetition, smaller training
sets are prefixes of the same permutation. These nested subsets make learning
curve comparisons consistent across ratios. There is no validation split (`val=[]`).

Training counts use `floor(3955 * train_fraction)`; the remaining rows form the test
set. Train/test indices are disjoint, unique and cover all source rows.

| Train/test ratio | Train rows | Test rows | Repetitions |
|---|---:|---:|---:|
| 70/30 | 2768 | 1187 | 5 |
| 50/50 | 1977 | 1978 | 5 |
| 30/70 | 1186 | 2769 | 5 |
| 20/80 | 791 | 3164 | 5 |
| 10/90 | 395 | 3560 | 5 |
| 5/95 | 197 | 3758 | 5 |

## Training and evaluation protocol

Each run starts independently from `pretrained/bert_pretrained`, with a newly
initialized regression head and model seed 42. The recipe follows upstream's
pretrained BH settings: 10 epochs, training batch size 16, learning rate 9.659e-5,
hidden dropout 0.7987, max sequence length 300, FP32, AdamW (epsilon 1e-8, weight
decay 0), linear learning-rate decay, no warmup and max gradient norm 1.

The effective dropout schedule reproduces the original SimpleTransformers 0.34.4
training loop: it calls `model.train()` once before all epochs, then its epoch-end
evaluation calls `model.eval()` without restoring train mode. Consequently, epoch 1
uses dropout and epochs 2–10 optimize with dropout disabled. We reproduce that
mode transition explicitly without reading test labels during training. Evaluation
mode does not disable autograd; all encoder and regressor parameters still update.
The upstream loop and its license are saved under `source/`. Logs include each
epoch's mode, and checkpoint metadata records `recipe` and `epoch_model_modes`.

Earlier locally trained checkpoints that kept 0.7987 dropout enabled for all ten
epochs do not reproduce this schedule. Retrain those from the original pretrained
weights, using a new `--checkpoint-dir` and `--output-dir` to preserve the old runs.

On the same `70_30_Random1` split (2768 train / 1187 test), correcting only this
mode schedule improved R2 from -0.013579 to 0.950539, MAE from 23.332509 to
3.844138 and RMSE from 27.019434 to 5.968685. The first-epoch loss was identical
(1.023023); the corrected final loss was 0.012708. This verifies one repetition,
not the five-run average. Results and comparison metadata are saved under
`outputs/benchmark/yield_prediction/yieldbert/mode_fix_verification/`; the trained
checkpoint is under `checkpoints/mode_fix_verification/70_30_Random1/`.

This implementation uses Hugging Face BERT and RXNFP's `SmilesTokenizer` directly.
The final fixed-epoch checkpoint is evaluated, without test-based model selection.
Only training-label mean and sample standard deviation (`ddof=1`) are used for
normalization. Inference reverses that normalization and clips predictions to
[0,100] by default. The original experimental labels, including measurement noise
outside this range, are preserved. MAE/RMSE use percentage points; R2 is unitless.
The frozen upstream RDKit 2020.03.2 molecule catalog preserves original reaction
strings across newer RDKit installations.

`--epochs`, `--train-batch-size`, `--learning-rate` and `--seed` control training.
Training receives only the selected training rows. The default checkpoint root is
`benchmark/models/yieldbert/checkpoints/random_splits/`; customize it with `--checkpoint-dir`.
Existing checkpoint directories are protected from accidental overwriting.

To evaluate those saved models again without training, use the same index files
and a checkpoint path template (keep the braces quoted):

```bash
python -m benchmark.yield_prediction_benchmark --model yieldbert --mode evaluate \
  --checkpoint 'benchmark/models/yieldbert/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json --gpu 6 \
  --output-dir outputs/benchmark/yield_prediction/yieldbert/random_splits_evaluation
```

Each saved model has a checkpoint-local `benchmark.json` recording training
settings, label normalization and its split identity. This is model metadata,
separate from the removed top-level run manifest. Evaluation rejects models whose
training split identity differs from the input JSON, including the historical
BH-finetuned FullCV weights.

## Output

The example command saves results under
`outputs/benchmark/yield_prediction/yieldbert/random_splits/`:

- `metrics.csv`: all 30 split-level R2/MAE/RMSE values with ratio and seed.
- `metrics_summary.csv`: one row per ratio, with mean and population standard
  deviation (`ddof=0`) across its five repetitions.
- `metrics.json`: metrics, aggregation and package versions.
- `<ratio>_Random<N>/predictions.csv`, `metrics.json`, `metadata.json`: source row
  indices, aligned predictions, source/split/weight hashes and execution details.

The common loader supports CSV and Excel sources. For other datasets, use source
format `csv` or `xlsx`, optional `columns` mappings from raw to standard names, and
`reaction_smiles,yield` or `reactants,product,yield` plus condition SMILES. Explicit
reaction strings are preserved. Input units come from the JSON source metadata or
`--yield-units fraction|percent`. All adapters share `util.py`; model-specific
preparation and training remain in `benchmark/models/yieldbert/yield_prediction.py`.
