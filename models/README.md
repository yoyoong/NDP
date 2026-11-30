# External benchmark models

Each model has its own subdirectory containing necessary upstream source snapshots,
licenses, weights, data and provenance. Executable benchmark adapters live in
`src/benchmark/`, using namespace packages without `__init__.py` or `__main__.py`.

The benchmark code has three roles:

- `util.py`: shared data loading, manifests, downloads, model dispatch and summaries.
- `<model>.py`: all model-specific asset preparation and prediction code.
- `<task_name>.py`: common evaluation workflow, such as `yield_prediction.py`.

Each model module exposes `create_predictor(checkpoint, train_data, *, device,
batch_size)`. Its predictor provides `predict(reactions)` (unclipped percentage-point
yields), `metadata` and `checkpoint_sha256`. The task configures CUDA visibility
before the shared factory imports a model module. To add a model, implement this
interface in a single module and register it in `util.MODEL_MODULES`.

The shared yield workflow is `python -m src.benchmark.yield_prediction`: supply a
model, checkpoint and directory of prepared CSVs, or a manifest containing multiple
checkpoint/data pairs. Every adapter returns yields in percentage points; the shared
pipeline computes R2/MAE/RMSE and saves predictions and split-level summaries.

Downloaded binaries and data remain local and can be restored with the documented
preparation command. Source revisions and SHA-256 hashes are recorded for provenance.
