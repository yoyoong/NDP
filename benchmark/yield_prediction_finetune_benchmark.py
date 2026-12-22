"""Evaluate MetaRF with different numbers of observed yields per additive."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.util import load_index_data, resolve_runs, read_json, sha256, write_json
from src.util.artifacts import ROOT, local_path


def select_observations(features, count, *, method, seed):
    """Use only unlabelled input features to choose observations."""
    import numpy as np
    from sklearn.manifold import TSNE
    from sklearn.metrics import pairwise_distances

    n = len(features)
    if count < 0 or count >= n:
        raise ValueError(f'Need 0 <= observations < group size ({n}); got {count}')
    if count == 0:
        return np.empty(0, dtype=int)
    if method == 'random':
        return np.random.default_rng(seed).permutation(n)[:count]
    if n < 3:
        raise ValueError('TSNE-KS sampling requires at least three candidates')
    # As in MetaRF, project DFT plus tree predictions to two dimensions and
    # select a space-filling sequence. Target yields are never used here.
    embedding = TSNE(n_components=2, perplexity=min(30, n - 1), random_state=seed,
                     init='pca', learning_rate='auto').fit_transform(features)
    span = np.ptp(embedding, axis=0)
    embedding = (embedding - embedding.min(axis=0)) / np.where(span == 0, 1, span)
    distances = pairwise_distances(embedding)
    if count == 1:
        return np.array([int(np.argmax(distances.mean(axis=1)))])
    a, b = np.unravel_index(distances.argmax(), distances.shape)
    chosen = [int(a), int(b)]
    closest = distances[:, chosen].min(axis=1)
    while len(chosen) < count:
        closest[chosen] = -1
        next_index = int(closest.argmax())
        chosen.append(next_index)
        closest = np.minimum(closest, distances[:, next_index])
    return np.asarray(chosen, dtype=int)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='MetaRF trained checkpoint; {run} expands to split name')
    parser.add_argument('--split-json', nargs='+', required=True)
    parser.add_argument('--observations', nargs='+', type=int, required=True, help='Known yields per additive')
    parser.add_argument('--split', choices=['test', 'val'], default='test')
    parser.add_argument('--sampling', choices=['tsne-ks', 'random'], default='tsne-ks')
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--cpu-threads', type=int, default=4)
    device_args = parser.add_mutually_exclusive_group()
    device_args.add_argument('--gpu')
    device_args.add_argument('--cpu', action='store_true')
    args = parser.parse_args(argv)
    if min(args.observations) < 0 or len(set(args.observations)) != len(args.observations):
        parser.error('observation counts must be unique and nonnegative')
    if args.steps < 1 or args.learning_rate <= 0 or min(args.batch_size, args.cpu_threads) < 1 or args.seed < 0:
        parser.error('steps, learning rate, batch size and cpu threads must be positive; seed must be nonnegative')
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import numpy as np
    import pandas as pd
    import torch
    from benchmark.models.metarf.yield_prediction import create_predictor
    from src.metrics.regression import point_regression_metrics

    torch.set_num_threads(args.cpu_threads)
    if args.gpu is not None and not torch.cuda.is_available():
        raise RuntimeError('--gpu was requested but CUDA is unavailable')
    device = 'cuda:0' if not args.cpu and torch.cuda.is_available() else 'cpu'
    runs = resolve_runs(split_json=args.split_json, model='metarf', checkpoint=args.checkpoint)
    output = local_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for run in runs:
        spec, stages = load_index_data(run['split_json'], run_name=run['name'])
        checkpoint = Path(run['checkpoint'])
        if read_json(checkpoint / 'benchmark.json').get('split_identity') != spec['identity']:
            raise ValueError('Checkpoint was not trained on this split; train MetaRF on this split first')
        target = stages[args.split]
        predictor = create_predictor(checkpoint, stages['train'], device=device, batch_size=args.batch_size)
        features, groups = predictor.feature_matrix(target.reactions)
        unique_groups = np.unique(groups)
        max_count = max(args.observations)
        selected = {}
        for group in unique_groups:
            positions = np.flatnonzero(groups == group)
            selected[group] = positions[select_observations(features[positions], max_count,
                                method=args.sampling, seed=args.seed)]
        for count in args.observations:
            predictions, context_rows = [], []
            for group in unique_groups:
                positions = np.flatnonzero(groups == group)
                context = selected[group][:count]
                targets = positions[~np.isin(positions, context)]
                model = predictor.adapt([target.reactions[i] for i in context], target.labels[context],
                                        steps=args.steps, learning_rate=args.learning_rate) if count else predictor
                raw = model.predict([target.reactions[i] for i in targets])
                for i, value in zip(targets, raw):
                    predictions.append({'row_id': int(target.frame.iloc[i]['row_id']), 'additive': int(group),
                                        'true_yield': float(target.labels[i]), 'predicted_yield': float(np.clip(value, 0, 100)),
                                        'unclipped_yield': float(value), 'reaction_smiles': target.reactions[i]})
                for i in context:
                    context_rows.append({'row_id': int(target.frame.iloc[i]['row_id']), 'additive': int(group),
                                         'observed_yield': float(target.labels[i]), 'reaction_smiles': target.reactions[i]})
            table = pd.DataFrame(predictions)
            if len(table) < 2:
                raise ValueError('At least two unobserved target reactions are required')
            metrics = point_regression_metrics(table.true_yield.to_numpy(), table.predicted_yield.to_numpy())
            row = {'model': 'metarf', 'run': run['name'], 'split': args.split, 'observations_per_additive': count,
                   'n_additives': len(unique_groups), 'n_observed': len(context_rows), 'n_evaluated': len(table),
                   'sampling': args.sampling, 'steps': args.steps, 'seed': args.seed, **metrics}
            folder = output / run['name'] / f'observations_{count}'
            folder.mkdir(parents=True, exist_ok=True)
            table.to_csv(folder / 'predictions.csv', index=False)
            pd.DataFrame(context_rows, columns=['row_id', 'additive', 'observed_yield', 'reaction_smiles']).to_csv(folder / 'observations.csv', index=False)
            write_json(folder / 'metadata.json', {**row, 'split_identity': spec['identity'], 'split_json_sha256': sha256(run['split_json']),
                       'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': predictor.checkpoint_sha256,
                       'forest_sha256': predictor.metadata['forest_sha256'], 'adaptation_learning_rate': args.learning_rate,
                       'metrics_scope': 'pooled unobserved reactions', 'yield_units': 'percent'})
            results.append(row)
            pd.DataFrame(results).to_csv(output / 'metrics.csv', index=False)
            print(f"{run['name']} observations={count} n={len(table)} R2={metrics['r2']:.6f} MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f}", flush=True)
    write_json(output / 'metrics.json', {'runs': results, 'yield_units': 'percent'})


if __name__ == '__main__':
    main()
