# MetaRF benchmark

Source: https://github.com/Nikki0526/MetaRF, commit `ac8a4900e58450d01915c3def6b09a2c01878cf4`; paper: https://doi.org/10.1186/s13321-023-00715-x. The repository does not contain a license file; upstream code is preserved in `source/` for provenance. The authors' BH DFT table is stored at `benchmark/data/Buchwald-Hartwig_Ahneman/metarf/official_dft.csv`.

The adapter matches BH reactants, ligand, base and additive to the authors' 120-dimensional DFT features. Canonicalization removes stereochemical notation to reconcile the two source representations; the catalog is required to have unique keys. Unsupported reactions fail explicitly. This is a BH-specific implementation, not a general SMILES-to-DFT encoder.

Each split trains a fresh 200-tree random forest on training rows only, followed by a 320→40→40→1 MAML network grouped by additive. The implementation uses PyTorch rather than TensorFlow. The original 20 epochs, 80 meta-tasks per epoch, 20 examples per task, 1e-5 inner learning rate and Adam outer optimizer are defaults. The random forest uses 61 features per split. The official code performs model selection on a separate held-out additive; this benchmark uses the final fixed epoch, without test-based selection. Rows from the training fold supply both RF fitting and meta-training, as in the author script. Neither the RF nor the network is initialized with the authors' split-specific weights. Evaluation without fine-tuning measures the new split-trained model directly.

The fine-tune benchmark groups the target split by additive and selects a specified number of observed yields **per additive**. It copies the trained network independently for each additive and observation count, applies SGD (one step, learning rate 1e-5 by default), and scores only reactions whose yields were not observed. `--sampling tsne-ks` uses two-dimensional t-SNE and farthest-point Kennard–Stone style selection on label-free DFT plus forest-prediction features within each additive. This differs from the authors' single t-SNE embedding of the complete dataset; choose `--sampling random` for random observations. More observations change the set of scored reactions, so metrics at different counts do not use identical target rows. Counts must be smaller than every additive's target-group size. `--observations 0` scores the entire target split without adaptation. The same run seed makes selections reproducible.

`metrics.csv` contains pooled R²/MAE/RMSE of unobserved reactions. Each `observations_<N>/` directory contains `observations.csv`, `predictions.csv` and `metadata.json` for auditing. A trained model is tied to the split identity, including the training partition; no random-split checkpoint can be used on an OOD split.

From the repository root, train and evaluate one BH OOD split:

```bash
python -m benchmark.yield_prediction_benchmark --model metarf --mode train-eval --checkpoint benchmark/models/metarf --split-json data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json --checkpoint-dir benchmark/models/metarf/checkpoints/ood_splits --output-dir outputs/benchmark/yield_prediction/metarf/ood --cpu
```

Then evaluate 0, 2, 5 and 10 observed reactions per additive:

```bash
python -m benchmark.yield_prediction_finetune_benchmark --checkpoint 'benchmark/models/metarf/checkpoints/ood_splits/{run}' --split-json data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json --observations 0 2 5 10 --output-dir outputs/benchmark/yield_prediction/metarf/ood_finetune --cpu
```

For a 70/30 random split, replace the split argument in both commands with `benchmark/data/Buchwald-Hartwig_Ahneman/split_70_30_random_5.json` and choose fresh checkpoint and output directories. The checkpoint template is expanded independently for all five runs. Use `--gpu 0` instead of `--cpu` if desired.
