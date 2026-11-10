"""Validation-selected ablations using the existing model and frozen outer splits.

Search reads labels only from the outer training pool. Refit jobs must be
created from frozen search/CV results before any outer test metrics are read.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ReactionTaskDataModule, resolve_dataset_config
from src.evaluation import evaluate_task, move_task_to_device
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports, load_config, seed_everything


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def subset(task, indices):
    indices = torch.as_tensor(indices, dtype=torch.long, device=task['y'].device)
    count = len(task['y'])
    return {
        key: ({name: values[indices] for name, values in value.items()} if isinstance(value, dict)
              else value[indices] if torch.is_tensor(value) and value.ndim and value.shape[0] == count
              else [value[i] for i in indices.cpu().tolist()] if isinstance(value, list) and len(value) == count
              else value)
        for key, value in task.items()
    }


def score(truth, prediction):
    truth = np.asarray(truth).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    return {'r2': float(r2_score(truth, prediction)),
            'mae': float(mean_absolute_error(truth, prediction)),
            'rmse': float(np.sqrt(mean_squared_error(truth, prediction)))}


def make_config(base, job, root):
    config = resolve_dataset_config(base)
    config.pop('paths', None)
    ratio = job['ratio']
    config['data'].update(dataset='buchwald_hartwig_ahneman', split_method='random',
                          split_ratios=[ratio, 0, round(1 - ratio, 10)], use_context=False,
                          context_percentages=[0], min_context=0)
    options = job.get('options', {})
    config['data']['categorical_conditions'] = options.get('conditions', ['ligand', 'base', 'additive'])
    config['model'].update(hidden_dim=options.get('hidden', 128),
                           dropout=options.get('dropout', 0.1))
    embedding = options.get('embedding', 64)
    for name in config['model']['condition_embedding_dims']:
        config['model']['condition_embedding_dims'][name] = embedding
    if 'embedding_dims' in options:
        config['model']['condition_embedding_dims'].update(options['embedding_dims'])
    config['training'].update(
        stage=options.get('stage', 'mean'), lr=options.get('lr', 1e-4),
        weight_decay=options.get('weight_decay', 1e-4),
        mean_loss_weight=options.get('mean_loss_weight', 10.0),
        max_epochs=job.get('epochs', options.get('epochs', 3000)),
        validation_context_percentages=[0], validation_draws=1,
        validation_samples=8, validation_sampling_steps=50,
        accelerator='gpu', devices=1, precision='32-true', task_shift_std=0.0,
    )
    config['evaluation'].update(finetune=False, repeats=1, device='cuda')
    config['logging']['wandb'].update(enabled=False, name=job['id'])
    ratio_name = f'{ratio:g}'
    cache = root / 'data' / ratio_name
    config['paths'] = {
        'embedding_caches': {name: str(cache / f'rxnfp_random_{name}.pt') for name in ('train', 'val', 'test')},
        'split_csvs': {name: str(cache / f'random_{name}.csv') for name in ('train', 'val', 'test')},
        'checkpoint_dir': str(root / 'checkpoints' / job['id']),
        'output_dir': str(root / 'evaluation' / job['id']),
    }
    return resolve_dataset_config(config)


def make_model(config, data, device):
    seed_everything(int(config['seed']))
    return NeuralDiffusionProcess(
        model_cfg=config['model'], diffusion_cfg=config['diffusion'], training_cfg=config['training'],
        vocab_sizes=data.vocab_sizes, categorical_names=config['data']['categorical_conditions'],
        continuous_dim=data.continuous_dim, rxnfp_dim=data.feature_dim,
        context_ratios=[0], min_context=0, evaluation_cfg={'finetune': False},
    ).to(device)


@torch.no_grad()
def predict(model, task, *, samples=8, steps=50):
    row = evaluate_task(model, task, [0], repeats=1, num_samples=samples,
                        sampling_steps=steps, eta=0.0, seed=42,
                        sample_batch_size=4, mean_only=model.training_stage == 'mean', finetune=False)[0]
    return row['truth'], row['samples'].mean(0), row


def save_checkpoint(model, state, config, path, epoch, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    pl, _, _ = lightning_imports()
    torch.save({'state_dict': state, 'hyper_parameters': dict(model.hparams),
                'pytorch-lightning_version': pl.__version__, 'epoch': epoch - 1,
                'global_step': epoch, 'ablation': metadata}, path)
    config = copy.deepcopy(config)
    config['evaluation']['checkpoint'] = str(path)
    path.with_suffix('.yaml').write_text(yaml.safe_dump(config, sort_keys=False))


def run_job(base, job, root, device, data_cache):
    config = make_config(base, job, root)
    key = (job['ratio'], tuple(config['data']['categorical_conditions']))
    if key not in data_cache:
        data_cache[key] = ReactionTaskDataModule(config)
        data_cache[key].setup()
    data = data_cache[key]
    pool = move_task_to_device(data.tasks['train'][0], device)
    pool_ids = pool['row_id'].cpu().tolist()
    order = np.random.default_rng(int(config['seed']) + 10_009).permutation(len(pool_ids))
    refit = job.get('refit', False)
    if refit:
        fit, validation = pool, None
        fit_positions, validation_positions = np.arange(len(pool_ids)), np.array([], dtype=int)
    elif 'fold' in job:
        folds = np.array_split(order, 3)
        validation_positions = folds[job['fold']]
        fit_positions = np.concatenate([fold for index, fold in enumerate(folds) if index != job['fold']])
        fit, validation = subset(pool, fit_positions), subset(pool, validation_positions)
    else:
        size = max(2, round(len(pool_ids) * 0.2))
        validation_positions, fit_positions = order[:size], order[size:]
        fit, validation = subset(pool, fit_positions), subset(pool, validation_positions)
    metadata = {
        'job': job, 'outer_train_rows': len(pool_ids),
        'fit_rows': len(fit_positions), 'selection_rows': len(validation_positions),
        'fit_row_ids': [pool_ids[i] for i in fit_positions],
        'selection_row_ids': [pool_ids[i] for i in validation_positions],
        'outer_test_row_ids': data.tasks['test'][0]['row_id'].tolist(),
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path('src/model.py'), Path('src/attention.py'), Path('src/data.py'))},
        'selection_policy': 'fixed epochs refit' if refit else 'independent holdout inside outer train; no test metrics',
    }
    assert not set(metadata['fit_row_ids']) & set(metadata['selection_row_ids'])
    assert not set(pool_ids) & set(metadata['outer_test_row_ids'])
    model = make_model(config, data, device)
    if job.get('init_checkpoint'):
        payload = torch.load(job['init_checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(payload['state_dict'], strict=True)
    optimizer = model.configure_optimizers()
    maximum = int(config['training']['max_epochs'])
    every = int(job.get('check_every', 25 if model.training_stage == 'mean' else 100))
    patience = int(job.get('patience', 16 if model.training_stage == 'mean' else 5))
    best_score, best_epoch, stale, best_state = -float('inf'), 0, 0, None
    history = []
    start = time.perf_counter()
    for epoch in range(1, maximum + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = model.training_task_loss(fit)
        if not torch.isfinite(losses['loss']):
            raise FloatingPointError(f'{job["id"]} epoch {epoch}: non-finite loss')
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config['training']['gradient_clip_val']))
        optimizer.step()
        if not refit and (epoch % every == 0 or epoch == maximum):
            model.eval()
            truth, prediction, _ = predict(model, validation)
            scores = score(truth, prediction)
            history.append({'epoch': epoch, **scores, 'train_mean_loss': float(losses['mean_loss'].detach())})
            if scores['r2'] > best_score + 1e-7:
                best_score, best_epoch, stale = scores['r2'], epoch, 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if stale >= patience:
                break
    model.eval()
    checkpoint = Path(config['paths']['checkpoint_dir']) / 'best.ckpt'
    if refit:
        best_epoch = maximum
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    else:
        model.load_state_dict(best_state, strict=True)
    metadata.update(best_epoch=best_epoch, completed_epochs=epoch, elapsed_seconds=time.perf_counter() - start,
                    validation_r2=None if refit else best_score, checkpoint=str(checkpoint))
    save_checkpoint(model, best_state, config, checkpoint, best_epoch, metadata)
    if refit:
        test = move_task_to_device(data.tasks['test'][0], device)
        truth, prediction, row = predict(model, test, samples=50, steps=100)
        metadata['test_metrics'] = score(truth, prediction)
        target_ids = test['row_id'][row['target_indices'].to(device)].cpu().numpy()
        pd.DataFrame({'row_id': target_ids, 'true_yield': truth, 'prediction_mean': prediction}).to_csv(
            checkpoint.parent / 'test_predictions.csv', index=False)
    else:
        truth, prediction, row = predict(model, validation)
        target_ids = validation['row_id'][row['target_indices'].to(device)].cpu().numpy()
        pd.DataFrame({'row_id': target_ids, 'true_yield': truth, 'prediction_mean': prediction}).to_csv(
            checkpoint.parent / 'selection_predictions.csv', index=False)
    pd.DataFrame(history).to_csv(checkpoint.parent / 'selection_history.csv', index=False)
    atomic_json(metadata, root / 'results' / f'{job["id"]}.json')
    print(json.dumps({'id': job['id'], 'val_r2': metadata['validation_r2'],
                      'best_epoch': best_epoch, 'seconds': round(metadata['elapsed_seconds'], 2),
                      'test': metadata.get('test_metrics')}), flush=True)
    del model, optimizer, best_state, pool, fit, validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/rdnp_random.yaml')
    parser.add_argument('--root', required=True)
    parser.add_argument('--jobs', required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    base = load_config(args.config)
    jobs = json.loads(Path(args.jobs).read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    print(f'GPU={os.environ.get("CUDA_VISIBLE_DEVICES")} {torch.cuda.get_device_name()}; jobs={len(jobs)}', flush=True)
    data_cache = {}
    for index, job in enumerate(jobs):
        if index % args.shards != args.shard or (root / 'results' / f'{job["id"]}.json').exists():
            continue
        run_job(base, job, root, device, data_cache)


if __name__ == '__main__':
    main()
