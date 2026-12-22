# External benchmark models

MetaRF additionally supports BH yield prediction and a separate few-observation
workflow; its DFT catalog, split-specific training, grouping and commands are
documented in `models/metarf/README.md`.

Each model directory stores necessary upstream source snapshots, licenses, weights
and provenance. Dataset inputs are shared under `benchmark/data/`. The code uses
namespace packages without `__init__.py` or `__main__.py`:

- `benchmark/util.py`: shared source loading, index splits, downloads,
  dispatch and summaries.
- `benchmark/models/<model>/yield_prediction.py`: model-specific preparation, training
  and prediction; prepare with `python -m benchmark.models.<model>.yield_prediction prepare`.
- `benchmark/yield_prediction_benchmark.py`: shared yield task workflow;
  run with `python -m benchmark.yield_prediction_benchmark`.

All six models use `benchmark/data/Buchwald-Hartwig_Ahneman/`. It contains one
original workbook, one frozen `bh_smiles_reference.json`, and six split JSONs.
Model-specific representations live in `<dataset>/<model>/`, such as the UA-GNN
graph catalog, ReaMVP conformers and T5Chem input serialization. Model directories
have no `data/` folder. Future datasets use `<reaction>_<source/author>`, for example
`Suzuki-Miyaura_Perera`; `benchmark.util.dataset_directory` implements this layout.

Every model's `prepare` command uses the shared split preparation function.
The current layout migration preserved all indices and weight tensors. Because
split identities include relative source paths, the corresponding existing
checkpoint metadata was migrated together with the JSONs. The local record is
`benchmark/data/Buchwald-Hartwig_Ahneman/layout_migration.json`.

All models use the same index JSON inputs through `--split-json`. One file per
ratio contains `version: 2`, `ratio`, `n_rows`, `n_repeats`, a shared `definition`
(dataset, source, ratios), and `splits` (each repetition's name, seed, identity and
train/val/test indices). Names include the repetition count, for example
`split_70_30_random_5.json`. Source paths are relative to that JSON, with checksums.
Each file expands to all its repetitions; multiple files and `--runs` filtering
are supported. There are no per-ratio folders, per-split CSVs or checkpoint paths
in the JSON. Models share identical row indices through this format.

The same argument also accepts NDP prepared `split.json` files, including OOD
splits such as `data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json`.
The loader verifies sibling CSV checksums and reconstructs the exact saved row
order using `prepared.row_metadata` and `row_indices`. It requires no NDP embedding
files and does not open the external `definition.source_paths`. NDP CSV labels
are fractions; benchmark scores use those same labels multiplied by 100,
including the clipping performed during NDP data preparation.

For BH, source row IDs, molecular roles and labels are checked against the shared
workbook before constructing the existing frozen official reaction strings. This
retains every model's input convention and graph-cache compatibility; the split
files and CSVs are read-only. This bridge covers all six BH adapters; accepting
other datasets' NDP manifests does not supply missing model-specific graph
catalogs or input adapters.

NDP OOD validation aliases the test set. This alias is preserved and reported as
`validation_source: test`; training receives only train rows and uses the final
fixed epoch, with no validation/test-based checkpoint selection. Each OOD tag is a
separate run and summary group, for example `OOD_reactants_Halide_Br`, rather than
a random-split repetition. The benchmark checkpoint identity additionally binds
memberships, prepared CSV hashes and reaction representation; result metadata
retains the original NDP identity as `ndp_split_identity`.

For OOD-only inputs the default checkpoint root is
`benchmark/models/<model>/checkpoints/ood_splits/` and the default result root is
`outputs/benchmark/yield_prediction/<model>/ood/`. Explicit paths take precedence.

Models expose `create_predictor(checkpoint, train_data, *, device, batch_size)` and
`train_predictor(checkpoint, train_data, *, device, batch_size, output_dir, epochs,
train_batch_size, learning_rate, seed, split_identity)`. The returned predictor has
`predict(reactions)` (unclipped percentage-point yields), `metadata` and
`checkpoint_sha256`. Training receives only training rows. The task configures CUDA
visibility before the shared factory imports any model. Add a model by implementing
this interface in one module and registering it in `util.MODEL_MODULES`.

The yield task's default `--mode train-eval` independently trains a model for each
repetition inside the input JSONs before scoring. `--checkpoint` identifies initialization assets
(pretrained weights for YieldBERT/T5Chem/ReaMVP/HiCLR; pretrained condition GIN for AlignReact;
config and frozen graph features for UA-GNN);
trained weights go under `benchmark/models/<model>/checkpoints/random_splits/`. For later
inference, `--mode evaluate` accepts trained weights, including a `{run}` path
template. Checkpoint-local metadata records normalization and split identity;
training and evaluation partitions must match.

Outputs include split-level R2/MAE/RMSE, aligned predictions and mean/std grouped by
ratio. Downloaded weights and source data remain local and can be recreated with
the model's preparation command. See `models/yieldbert/README.md`, `models/ua_gnn/README.md`,
`models/t5chem/README.md`, `models/reamvp/README.md`, `models/hiclr/README.md` and `models/alignreact/README.md`
for runnable examples. Defaults are model-specific: YieldBERT uses 10 epochs and
training batch size 16; UA-GNN uses 500 epochs and training batch size 128, with
30 MC-dropout passes during prediction. UA-GNN uses native PyTorch graph operations
and needs no additional DGL runtime dependency or pretrained weights.
T5Chem uses the author's PubChem-pretrained weights, 100 epochs, training batch
size 32, character-level tokenization and the published soft-label KL regression
head. Its input adapter reproduces the original BH reactant/reagent serialization
while using the same indices and shared outputs as the other models.
ReaMVP uses the full stage-two-pretrained `rnn_geo` model, including its pretrained
regression head, and the author's fixed BH conformers. Its native PyTorch SchNet
retains the original GraphConv normalization without requiring DGL or ASE at
runtime. Defaults are 50 epochs, batch size 128 and learning rate 1e-3, with no
test-based tuning or epoch selection.
HiCLR uses the official pretrained encoder–decoder backbone with full fine-tuning
and conditions merged into SMILES. This explicitly named variant differs from the
paper's condition-adapter yield model, whose implementation is absent from the
public repository. Defaults are 200 epochs, batch size 32, MLP learning rate 1e-3
and backbone learning rate 1e-4; all 30 split identities match the other models.
AlignReact uses the official atom-aligned graph network and masking-pretrained
condition GIN. Its reaction network starts from scratch for each split; all model
parameters are trained for 200 epochs, with batch size 128 and Adam learning rate
5e-4. BH atom maps use the official reaction rules. Only label-free input graphs
are cached; condition GIN forward passes retain per-reaction multiplicities.

## NDP OOD training and evaluation

Run in the `test` conda environment. Assets prepared for the BH random benchmarks
are reused. These commands use a new destination each time the setup block is
executed and run the `Halide_Br` OOD split:

```bash
conda activate test
cd /home/hongyuyang_cluster/project/NDP
NDP_ROOT=/home/hongyuyang_cluster/project/NDP
BENCH_MODELS="$NDP_ROOT/benchmark/models"
BENCH_SPLIT="$NDP_ROOT/data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json"
BENCH_OUTPUT="$NDP_ROOT/outputs/benchmark/yield_prediction"
BENCH_GPU=0
BENCH_RUN="ood_$(date +%Y%m%d_%H%M%S)"

python -m benchmark.yield_prediction_benchmark --model yieldbert --mode train-eval --checkpoint "$BENCH_MODELS/yieldbert/pretrained/bert_pretrained" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/yieldbert/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/yieldbert/$BENCH_RUN" --gpu "$BENCH_GPU"
python -m benchmark.yield_prediction_benchmark --model ua_gnn --mode train-eval --checkpoint "$BENCH_MODELS/ua_gnn" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/ua_gnn/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/ua_gnn/$BENCH_RUN" --gpu "$BENCH_GPU"
python -m benchmark.yield_prediction_benchmark --model t5chem --mode train-eval --checkpoint "$BENCH_MODELS/t5chem/pretrained/simple" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/t5chem/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/t5chem/$BENCH_RUN" --gpu "$BENCH_GPU"
python -m benchmark.yield_prediction_benchmark --model reamvp --mode train-eval --checkpoint "$BENCH_MODELS/reamvp/pretrained/rnn_geo" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/reamvp/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/reamvp/$BENCH_RUN" --gpu "$BENCH_GPU"
python -m benchmark.yield_prediction_benchmark --model hiclr --mode train-eval --checkpoint "$BENCH_MODELS/hiclr/pretrained/hiclr" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/hiclr/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/hiclr/$BENCH_RUN" --gpu "$BENCH_GPU"
python -m benchmark.yield_prediction_benchmark --model alignreact --mode train-eval --checkpoint "$BENCH_MODELS/alignreact/pretrained/condition_gin" --split-json "$BENCH_SPLIT" --checkpoint-dir "$BENCH_MODELS/alignreact/checkpoints/$BENCH_RUN" --output-dir "$BENCH_OUTPUT/alignreact/$BENCH_RUN" --gpu "$BENCH_GPU"
```

To run all three halide holdouts, replace `--split-json "$BENCH_SPLIT"` with
`--split-json "$NDP_ROOT"/data/buchwald_hartwig_ahneman/OOD_split_reactants/*/split.json`.
Each input is trained independently. To reevaluate, use `--mode evaluate` and a
checkpoint template such as
`--checkpoint "$BENCH_MODELS/alignreact/checkpoints/$BENCH_RUN/{run}"` with the same
split JSON. Random-split trained checkpoints cannot evaluate OOD splits because
their split identities differ.

Validation records are under `outputs/validation/ood_benchmark_tests.json`
(58 tests passed; three optional DGL reference comparisons skipped) and
`outputs/validation/ood_benchmark_training_smoke.json`. The latter records a real
one-epoch UA-GNN run on all 2636 train / 1319 test rows of `Halide_Br`, with
identical predictions after checkpoint reload. It verifies the pipeline and is
not a substitute for the default 500-epoch UA-GNN benchmark.
