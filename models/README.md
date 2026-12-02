# External benchmark models

Each model directory stores necessary upstream source snapshots, licenses, weights,
data and provenance. Benchmark code uses namespace packages in `src/benchmark/`,
without `__init__.py` or `__main__.py`:

- `util.py`: shared source loading, index splits, downloads, dispatch and summaries.
- `<model>.py`: model-specific preparation, training and prediction.
- `<task_name>.py`: shared task workflow, such as `yield_prediction.py`.

All models use the same index JSON inputs through `--split-json`. One file per
ratio contains `version: 2`, `ratio`, `n_rows`, `n_repeats`, a shared `definition`
(dataset, source, ratios), and `splits` (each repetition's name, seed, identity and
train/val/test indices). Names include the repetition count, for example
`split_70_30_random_5.json`. Source paths are relative to that JSON, with checksums.
Each file expands to all its repetitions; multiple files and `--runs` filtering
are supported. There are no per-ratio folders, per-split CSVs or checkpoint paths
in the JSON. Models share identical row indices through this format.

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
trained weights go under `models/<model>/checkpoints/random_splits/`. For later
inference, `--mode evaluate` accepts trained weights, including a `{run}` path
template. Checkpoint-local metadata records normalization and split identity;
training and evaluation partitions must match.

Outputs include split-level R2/MAE/RMSE, aligned predictions and mean/std grouped by
ratio. Downloaded weights and source data remain local and can be recreated with
the model's preparation command. See `yieldbert/README.md`, `ua_gnn/README.md`,
`t5chem/README.md`, `reamvp/README.md`, `hiclr/README.md` and `alignreact/README.md`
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
