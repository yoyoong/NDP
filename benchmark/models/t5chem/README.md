# T5Chem: Buchwald-Hartwig yield prediction benchmark

Paper: Lu and Zhang, *Unified Deep Learning Model for Multitask Reaction
Predictions with Explanation*, JCIM 62, 1376-1387 (2022),
https://doi.org/10.1021/acs.jcim.1c01467.
Official source: https://github.com/HelloJocelynLu/t5chem.
Author-published weights and data: https://zenodo.org/records/14280768.

This adapter fine-tunes the official PubChem-pretrained T5 independently on each
new split. The original regression model, collator, training script and license
are pinned to paper-era revision `3975d1a79a38cb83ad56d1c13be53a1b4b8de682`.
The author's text-vocabulary tokenizer from revision
`06efc59edeace3005da435d1a118965c6b9c84e0` avoids the obsolete torchtext dependency
while preserving character and task-prefix token IDs. No installation of t5chem,
torchtext or sentencepiece is needed in the project's existing `test` environment.
The adapter restores the old vocabulary's unknown-token fallback when Hugging
Face registers added task tokens; the upstream source snapshot remains unchanged.

The paper-era head is `Linear(d_model, 2, bias=True)` followed by `LogSoftmax`.
The later upstream implementation changed the head and no-label return values;
this benchmark deliberately retains the original published regression model.

From the project root:

```bash
python -m benchmark.models.t5chem.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark \
  --model t5chem --mode train-eval \
  --checkpoint benchmark/models/t5chem/pretrained/simple \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 \
  --checkpoint-dir benchmark/models/t5chem/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/t5chem/random_splits
```

Assets are prepared locally. One JSON per ratio contains all five repetitions.
The wildcard runs all 30 models sequentially; use `split_70_30_random_5.json` for
five 70/30 repetitions, or `--runs 70_30_Random1` for one. `--cpu` and direct
script execution are also supported. Existing trained directories are protected
from overwriting.

For later evaluation of those trained checkpoints:

```bash
python -m benchmark.yield_prediction_benchmark \
  --model t5chem --mode evaluate \
  --checkpoint 'benchmark/models/t5chem/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 --output-dir outputs/benchmark/yield_prediction/t5chem/evaluation
```

## Splits and original model inputs

The complete source is the unchanged 3955-row `FullCV_01` workbook sheet used by
the other benchmark adapters. Its original train/test boundary is not used. Each
ratio uses five seeds, 42-46, with `floor(N * train_fraction)` training rows and
no validation set. Smaller training sets in a repetition are nested. All 30 row
index lists and split identities match YieldBERT and UA-GNN exactly.

| Train/test | Train rows | Test rows | Repetitions |
|---|---:|---:|---:|
| 70/30 | 2768 | 1187 | 5 |
| 50/50 | 1977 | 1978 | 5 |
| 30/70 | 1186 | 2769 | 5 |
| 20/80 | 791 | 3164 | 5 |
| 10/90 | 395 | 3560 | 5 |
| 5/95 | 197 | 3758 | 5 |

T5Chem's published BH SMILES differs from YieldBERT's serialization: reactants
and reagents are separated, the ligand and Pd precatalyst form a complex with
dative bonds, and the constant DMSO solvent is included. Preparation extracts the
complete `MFF_FullCV_01.txt` table from the author's archive, verifies all 3955
labels against the fixed workbook order and derives small component maps. These
maps reproduce **every official input exactly**, without new RDKit
canonicalization or storing yield labels. The common source/index format remains
identical across models; formatting happens inside the T5Chem adapter.

The `Yield:` task prompt is one protected token, followed by character-level
SMILES tokens. The tokenizer adds neither BOS nor EOS. The original source limit
is 500 tokens; all prepared BH inputs fit (maximum 284 including the prompt).
The adapter accepts the frozen BH component vocabulary; unknown components raise
an explicit error.

## Training and prediction

The original pretrained model has four encoder and four decoder layers,
`d_model=256`, eight attention heads and vocabulary size 100. Each split starts
from the same official PubChem-pretrained weights with a fresh two-output head.
Defaults follow the original BH setup: **100 epochs**, training batch size **32**,
learning rate **5e-4**, FP32, Hugging Face AdamW with bias correction, epsilon
1e-8, weight decay 0, linear LR decay, no warmup and gradient norm clipping at 1.
Padding is dynamic within each batch and the final partial batch is retained.
The shared benchmark model seed defaults to 42 (the original CLI default was
8570). `--seed` overrides it; split seeds are stored separately in the JSONs.

Labels are percentage yields. The soft target is `[1-y/100, y/100]`, and the loss
is KL divergence with `reduction='batchmean'`. There is no training mean/std
normalization. Targets outside [0,100] are clipped for a valid probability
distribution and counted in checkpoint metadata; the current BH labels already
fit this range. Test labels are preserved by the common scorer.

Training receives only the selected training rows. The final fixed-epoch model
is evaluated without validation/test-based checkpoint selection. For inference,
the original head's two log probabilities are converted to `100*exp(log_p_max)`.
No labels are supplied to the model at inference. The common scorer exports
R2/MAE/RMSE in the same format as the other models, with MAE/RMSE in percentage
points and default [0,100] clipping. There is no beam search or string-to-number
generation in this regression task.

## Assets and outputs

```text
benchmark/models/t5chem/
  source/                               pinned upstream scripts, MIT license
  pretrained/simple_pretrain.tar.bz2     author-published archive, checksum verified
  pretrained/simple/                    original config, weights, vocabulary, adapter settings
  checkpoints/random_splits/<run>/      fine-tuned weights and split identity
  provenance.json                       pinned URLs, revisions, hashes and input alignment
benchmark/data/Buchwald-Hartwig_Ahneman/
  Dreher_and_Doyle_input_data.xlsx       one unchanged source workbook
  bh_smiles_reference.json              shared frozen chemistry catalog
  split_*_random_5.json                  six ratio collections, 30 new splits
  t5chem/C_N_yield.tar.bz2               author's original dataset archive
  t5chem/official_reactions.txt          complete fixed-order table; no exported new splits
  t5chem/bh_input_reference.json         label-free input serialization map
```

The official pretrained archive (55.9 MB) has published MD5
`0c792d4cb198e433291d9b8a22c3ab21`; the dataset archive has MD5
`41abdeb4e6438146f8dbeed77229b631`. SHA-256 hashes are recorded as well. Extraction
copies only explicitly named ordinary files and creates no upstream package
initializers.

Each trained checkpoint contains `pytorch_model.bin`, `config.json`, `vocab.txt`,
its label-free `bh_input_reference.json`, `adapter_config.json` and checkpoint-local
`benchmark.json` with the split identity and training history. Evaluation rejects
a checkpoint trained on a different split. No top-level benchmark run manifest
is used.

Outputs are `metrics.csv`, `metrics_summary.csv` (mean and population std for each
ratio), `metrics.json`, and per-run `predictions.csv`, `metrics.json`,
`metadata.json`. Exported reaction SMILES retain the common source representation;
the adapter metadata records the exact input-map checksum and formatting rule.

## Validation

All 27 related tests passed, including complete encoder/decoder weight loading,
character/prompt token IDs, KL loss, inference without labels, checkpoint reload,
shared CLI/splits and the existing YieldBERT/UA-GNN tests. A full 100-epoch run of
`70_30_Random1` produced R2 **0.966531**, MAE **3.004391** and RMSE **4.909823** on
1187 test reactions. No training labels were clipped and no inputs were truncated.
This verifies one repetition; the other 29 full benchmarks have not been run.

The verified weights are under `checkpoints/verification/70_30_Random1/`, and
results and validation metadata are under
`outputs/benchmark/yield_prediction/t5chem/verification/` in the project.
The documented all-split command uses a separate `checkpoints/random_splits/`
directory, allowing all models to start independently from PubChem pretraining.
