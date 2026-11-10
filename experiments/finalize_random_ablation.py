"""Freeze validation-selected configs and run the ordinary train/evaluate CLIs."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml


RATIOS = [.7, .5, .3, .2, .1, .05, .025]


def read_results(root):
    return [json.loads(path.read_text()) for path in (root / 'results').glob('*.json')]


def rankings(root, rows):
    groups = {}
    for ratio in RATIOS:
        group = [r for r in rows if r['job']['ratio'] == ratio
                 and r['job']['id'].startswith(('pilot', 'search', 'small', 'exact70'))]
        if len(group) != 40:
            raise RuntimeError(f'{ratio}: screening incomplete ({len(group)}/40)')
        groups[ratio] = sorted(group, key=lambda r: -r['validation_r2'])[:3]
    return groups


def prepare_cv(root):
    rows = read_results(root)
    jobs = []
    for ratio, group in rankings(root, rows).items():
        for row in group:
            for fold in range(3):
                if any(r['job'].get('screening_job') == row['job']['id']
                       and r['job'].get('fold') == fold for r in rows):
                    continue
                jobs.append(dict(id=f'cv_final_{row["job"]["id"]}_f{fold}', ratio=ratio,
                                 options=row['job']['options'], fold=fold, screening_job=row['job']['id']))
    (root / 'cv_completion_jobs.json').write_text(json.dumps(jobs, indent=2))
    print(f'Missing CV fits: {len(jobs)}', flush=True)


def freeze(root):
    rows = read_results(root)
    selected, jobs = [], []
    base = yaml.safe_load((root / 'baseline_config.yaml').read_text())
    for ratio, candidates in rankings(root, rows).items():
        ranked = []
        for candidate in candidates:
            folds = [r for r in rows if r['job'].get('screening_job') == candidate['job']['id']]
            if {r['job']['fold'] for r in folds} != {0, 1, 2}:
                raise RuntimeError(f'Incomplete CV: {candidate["job"]["id"]}')
            ranked.append({'screening_job': candidate['job']['id'], 'options': candidate['job']['options'],
                           'cv_r2': statistics.mean(r['validation_r2'] for r in folds),
                           'cv_r2_std': statistics.pstdev(r['validation_r2'] for r in folds),
                           'epochs': int(statistics.median(r['best_epoch'] for r in folds)),
                           'folds': [{'job': r['job']['id'], 'r2': r['validation_r2'],
                                      'best_epoch': r['best_epoch']} for r in folds]})
        winner = max(ranked, key=lambda r: r['cv_r2'])
        selected.append({'ratio': ratio, **winner, 'cross_validation_candidates': ranked})
        for kind in ('winner', 'baseline'):
            options = winner['options'] if kind == 'winner' else {}
            config = copy.deepcopy(base)
            config['data'].update(dataset='buchwald_hartwig_ahneman', split_method='random',
                                  split_ratios=[ratio, 0, round(1-ratio, 10)], use_context=False,
                                  context_percentages=[0], min_context=0,
                                  categorical_conditions=options.get('conditions', ['ligand', 'base', 'additive']))
            config['model'].update(hidden_dim=options.get('hidden', 128), dropout=options.get('dropout', .1))
            for name in config['model']['condition_embedding_dims']:
                config['model']['condition_embedding_dims'][name] = options.get('embedding', 64)
            config['model']['condition_embedding_dims'].update(options.get('embedding_dims', {}))
            epochs = winner['epochs'] if kind == 'winner' else base['training']['max_epochs']
            config['training'].update(stage='mean', lr=options.get('lr', 1e-4),
                                       weight_decay=options.get('weight_decay', 1e-4),
                                       mean_loss_weight=options.get('mean_loss_weight', 10.),
                                       max_epochs=epochs, validation_context_percentages=[0],
                                       check_val_every_n_epoch=epochs if kind == 'winner' else 10,
                                       validation_draws=1, task_shift_std=0.0)
            config['evaluation'].update(finetune=False)
            name = f'{kind}_{ratio:g}'
            cache = root / 'data' / f'{ratio:g}'
            config['paths'] = {
                'embedding_caches': {s: str(cache / f'rxnfp_random_{s}.pt') for s in ('train', 'val', 'test')},
                'split_csvs': {s: str(cache / f'random_{s}.csv') for s in ('train', 'val', 'test')},
                'checkpoint_dir': str(root / 'native_checkpoints' / name),
                'output_dir': str(root / 'evaluation' / name),
            }
            config['evaluation']['checkpoint'] = str(Path(config['paths']['checkpoint_dir']) / 'best.ckpt')
            config['logging']['wandb'].update(enabled=False, name=name)
            path = root / 'native_configs' / f'{name}.yaml'
            path.parent.mkdir(exist_ok=True)
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append(dict(name=name, ratio=ratio, kind=kind, config=str(path)))
    # This is written BEFORE the first native test evaluation.
    manifest = {'selection': selected, 'jobs': jobs,
                'policy': 'No test-based selection. Top 3 independent inner holdout; highest 3-fold mean R2; fixed median epochs; refit all outer train rows.'}
    (root / 'frozen_selection.json').write_text(json.dumps(manifest, indent=2))
    for row in selected:
        print(row['ratio'], row['screening_job'], round(row['cv_r2'], 6), row['epochs'], flush=True)


def native(root, shard, shards):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    manifest = json.loads((root / 'frozen_selection.json').read_text())
    logs = root / 'native_logs'
    logs.mkdir(exist_ok=True)
    for index, job in enumerate(manifest['jobs']):
        if index % shards != shard:
            continue
        result = root / 'native_results' / f'{job["name"]}.json'
        if result.exists():
            continue
        with (logs / f'{job["name"]}.log').open('w') as handle:
            for script in ('train.py', 'evaluate.py'):
                command = [sys.executable, script, '--config', job['config'], '--gpu', gpu]
                if script == 'train.py':
                    command.append('--no-wandb')
                subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        config = yaml.safe_load(Path(job['config']).read_text())
        metadata = json.loads((Path(config['paths']['output_dir']) / 'evaluation_metadata.json').read_text())
        import csv
        with (Path(config['paths']['output_dir']) / 'metrics_summary.csv').open() as handle:
            metrics = list(csv.DictReader(handle))[0]
        result.parent.mkdir(exist_ok=True)
        record = {**job, 'metrics': metrics, 'checkpoint': metadata['checkpoint'],
                  'checkpoint_sha256': metadata['checkpoint_sha256']}
        result.write_text(json.dumps(record, indent=2))
        print(job['name'], 'TEST R2', metrics['r2'], 'MAE', metrics['mae'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare-cv', 'freeze', 'native'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.phase == 'prepare-cv':
        prepare_cv(root)
    elif args.phase == 'freeze':
        freeze(root)
    else:
        native(root, args.shard, args.shards)


if __name__ == '__main__':
    main()
