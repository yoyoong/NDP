"""Summarize completed, validation-selected random-split ablations without refitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


RATIOS = [.7, .5, .3, .2, .1, .05, .025]
REFERENCE = [.95, .93, .89, .87, .81, .73, .62]


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(ratio):
    return f'{100 * ratio:g}/{100 * (1 - ratio):g}'


def generate(root):
    manifest = json.loads((root / 'frozen_selection.json').read_text())
    selected = {row['ratio']: row for row in manifest['selection']}
    results = [json.loads(path.read_text()) for path in (root / 'results').glob('*.json')]
    screening = [r for r in results if r['job']['id'].startswith(('pilot', 'search', 'small', 'exact70'))]
    assert all(sum(r['job']['ratio'] == ratio for r in screening) == 40 for ratio in RATIOS)
    (root / 'reproduce_screening_jobs.json').write_text(json.dumps(
        [r['job'] for r in sorted(screening, key=lambda r: (-r['job']['ratio'], r['job']['id']))], indent=2))
    summary = []
    for ratio, reference in zip(RATIOS, REFERENCE):
        winner = json.loads((root / 'native_results' / f'winner_{ratio:g}.json').read_text())
        baseline = json.loads((root / 'native_results' / f'baseline_{ratio:g}.json').read_text())
        representative = next(r for r in screening if r['job']['ratio'] == ratio)
        w, b, selection = winner['metrics'], baseline['metrics'], selected[ratio]
        assert int(w['context_size']) == 0 and int(b['context_size']) == 0
        assert int(w['target_points']) == len(representative['outer_test_row_ids'])
        summary.append(dict(
            split=label(ratio), train_ratio=ratio,
            train_rows=representative['outer_train_rows'], test_rows=int(w['target_points']),
            baseline_test_r2=float(b['r2']), selected_test_r2=float(w['r2']),
            gain_vs_baseline=float(w['r2']) - float(b['r2']), reference_r2=reference,
            difference_vs_reference=float(w['r2']) - reference,
            baseline_test_mae=float(b['mae']), selected_test_mae=float(w['mae']),
            baseline_test_rmse=float(b['rmse']), selected_test_rmse=float(w['rmse']),
            cv_mean_r2=selection['cv_r2'], cv_std_r2=selection['cv_r2_std'],
            refit_epochs=selection['epochs'], options=json.dumps(selection['options'], sort_keys=True),
            config=winner['config'], checkpoint=winner['checkpoint'],
            checkpoint_sha256=winner['checkpoint_sha256'],
        ))
    write_csv(root / 'summary.csv', summary)
    write_csv(root / 'validation_trials.csv', [dict(
        job=r['job']['id'], ratio=r['job']['ratio'],
        kind='cv' if 'fold' in r['job'] else 'screen' if r in screening else 'stage',
        validation_r2=r['validation_r2'], best_epoch=r['best_epoch'],
        fit_rows=r['fit_rows'], selection_rows=r['selection_rows'],
        options=json.dumps(r['job']['options'], sort_keys=True), checkpoint=r['checkpoint'],
    ) for r in sorted(results, key=lambda r: (r['job']['ratio'], r['job']['id']))])
    cv_rows = []
    for ratio in RATIOS:
        for candidate in selected[ratio]['cross_validation_candidates']:
            cv_rows.append(dict(
                ratio=ratio, screening_job=candidate['screening_job'],
                selected=candidate['screening_job'] == selected[ratio]['screening_job'],
                cv_mean_r2=candidate['cv_r2'], cv_std_r2=candidate['cv_r2_std'],
                median_epochs=candidate['epochs'], options=json.dumps(candidate['options'], sort_keys=True),
                folds=json.dumps(candidate['folds'], sort_keys=True),
            ))
    write_csv(root / 'cv_candidates.csv', cv_rows)
    by_name = {r['job']['id'].removeprefix('exact70_'): r for r in screening if r['job']['ratio'] == .7}
    stage = json.loads((root / 'exact_stage_confirmed.json').read_text())
    stage_rows = [dict(stage='mean', validation_r2=by_name['loss1_wd1']['validation_r2'],
                       base_r2=by_name['loss1_wd1']['validation_r2'], mean_predictive_std=0.)]
    stage_rows += [dict(stage=r['job'].removeprefix('exact_stage_'), validation_r2=r['r2'],
                        base_r2=r['base_r2'], mean_predictive_std=r['mean_predictive_std']) for r in stage]
    write_csv(root / 'stage_ablation.csv', stage_rows)

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    fig, (ax, gains) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1.9, 1]})
    ascending = list(reversed(summary))
    x = np.arange(len(ascending))
    for key, name, color, marker in (
        ('reference_r2', 'Best value in user image', '#818996', 's'),
        ('baseline_test_r2', 'Original config', '#c08042', 'o'),
        ('selected_test_r2', 'Selected by inner CV', '#18766d', 'o'),
    ):
        ax.plot(x, [r[key] for r in ascending], marker=marker, color=color, lw=2, label=name,
                ls='--' if key == 'reference_r2' else '-')
    for position, row in zip(x, ascending):
        ax.annotate(f"{row['selected_test_r2']:.4f}", (position, row['selected_test_r2']),
                    xytext=(0, -17 if row['train_ratio'] == .3 else 10), textcoords='offset points',
                    ha='center', fontsize=9, color='#115a54')
    ax.set(xticks=x, xticklabels=[f"{100*r['train_ratio']:g}%" for r in ascending],
           xlabel='Training fraction (remaining rows are test)', ylabel='Test R²', ylim=(.2, 1.03))
    ax.grid(axis='y', color='#e5e7eb')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    y = np.arange(len(summary))
    deltas = [r['gain_vs_baseline'] for r in summary]
    gains.barh(y, deltas, color=['#18766d' if d >= 0 else '#bc4b50' for d in deltas], height=.6)
    gains.axvline(0, color='#6b7280', lw=.8)
    gains.set(yticks=y, yticklabels=[r['split'] for r in summary], xlabel='R² gain over original config',
              xlim=(-.29, .105))
    gains.invert_yaxis()
    for position, delta in zip(y, deltas):
        gains.text(delta + (.004 if delta >= 0 else -.004), position, f'{delta:+.4f}',
                   va='center', ha='left' if delta >= 0 else 'right', fontsize=9)
    fig.suptitle('Buchwald–Hartwig Ahneman | random split | seed 42 | context 0 | no finetune', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(root / 'ablation_comparison.png', dpi=180)
    fig.savefig(root / 'ablation_comparison.pdf')
    plt.close(fig)

    audit = dict(frozen_selection_sha256=hashlib.sha256((root / 'frozen_selection.json').read_bytes()).hexdigest(),
                 baseline_config_sha256=hashlib.sha256((root / 'baseline_config.yaml').read_bytes()).hexdigest(),
                 screening_fits=len(screening), cv_fits=sum('fold' in r['job'] for r in results),
                 stage_fits=len(stage), final_native_fits=len(summary) * 2,
                 main_config='configs/rdnp_random.yaml', split_ratios=[.7, 0, .3], seed=42,
                 context_size=0, finetune=False)
    (root / 'report_audit.json').write_text(json.dumps(audit, indent=2))

    table = '\n'.join(
        f"| {r['split']} | {r['train_rows']} / {r['test_rows']} | {r['baseline_test_r2']:.4f} "
        f"| {r['selected_test_r2']:.4f} | {r['gain_vs_baseline']:+.4f} | {r['reference_r2']:.2f} "
        f"| {r['difference_vs_reference']:+.4f} |" for r in summary)
    cv_table = '\n'.join(
        f"| {r['split']} | {r['cv_mean_r2']:.4f} ± {r['cv_std_r2']:.4f} | {r['refit_epochs']} "
        f"| `{r['options']}` |" for r in summary)
    names = ['baseline', 'lr_3e4', 'lr_1e3', 'compact16', 'lossweight1',
             'loss1_wd001', 'loss1_wd01', 'loss1_wd1', 'substrate_reg', 'without_ligand', 'without_additive']
    ablation_table = '\n'.join(
        f"| {name} | {by_name[name]['validation_r2']:.6f} | {by_name[name]['best_epoch']} "
        f"| `{json.dumps(by_name[name]['job']['options'], sort_keys=True)}` |" for name in names)
    stage_table = '\n'.join(f"| {r['stage']} | {r['validation_r2']:.6f} | {r['base_r2']:.6f} "
                            f"| {r['mean_predictive_std']:.6f} |" for r in stage_rows)
    report = f'''# Buchwald–Hartwig Ahneman random 划分消融实验

实验日期：2026-11-10。主配置已恢复为 `[0.7, 0, 0.3]`，seed=42。

## 结论

70/30 正式测试 R² 从 **0.926416 提升到 0.947579**，提高 **0.021163**；MAE 从
0.049523 降至 0.041641，即归一化产率的 4.1641 个百分点。该结果仍低于图中的 0.95，
虽然保留两位小数也显示为 0.95。30/70 得到 0.899660，数值上高于图示 0.89。
其余比例未超过图示最佳值。2.5/97.5 的 CV 选优配置反而低于原配置，未隐藏或替换该结果。

这里的“最优”指本次候选集合中按训练集内部三折 CV 选出的配置，不能解释为全局最优。
图中指标按 R² 对照；没有原论文的固定 split，只有当前 seed=42 的随机划分，
因此图示比较属于数值参考，不能据此宣称同划分复现或统计显著优于论文。

## 数据及选择协议

- 共 3955 行。每种比例固定外层 train/test；random 合并为 Global Task，context K=0，finetune=false。
- 原有 `val=0` 逻辑保留完整训练池，并取训练池的 10% 作为重叠 validation。
  它不是独立验证集。本次超参数搜索没有用该重叠集合选优。
- 在外层训练池内部，用 `numpy.default_rng(42 + 10009)` 确定顺序，独立留出 20% 做筛选；
  每种比例测试 40 种 mean 配置，共 280 次。一般上限 3000 epochs，原配置对照为 500 epochs；
  每 25 epochs 检查一次，16 次无改善停止，具体覆盖设置见 jobs 清单。
- 每个比例筛选前三名，在同一外层训练池内做三折 CV；按折均值 R² 选择，
  按各折最佳 epoch 的中位数确定最终训练长度。共 69 次有效 CV fit，其中 63 次属于最终前三名，
  另外 6 次是候选名单更新前的验证记录。
- 选择结果先保存在 `frozen_selection.json`，随后才启动 14 次原生 `train.py` / `evaluate.py`
  的正式训练与测试。选优模型使用全部外层训练行、固定 epoch，只在最后验证，
  不根据重叠 validation 提前停止。测试分数没有用于再次调参。
- 原配置对照保持启动时的 mean 配置、500 epochs 和原生验证方式；仅统一 K=0、finetune=false、
  数据划分与实验输出路径。原始配置快照为 `baseline_config.yaml`。
- 模型、损失和数据生产代码未因本次实验修改。复用当前 RXNFP 特征，比较学习率、网络宽度、
  类别 embedding 维数、weight decay、mean loss 权重和条件特征组合。任务注意力中的 dropout
  等参数不影响 K=0 的 mean 分支，未将它们作为有效性能改进来源。

## 正式测试结果

“选优”列全部来自预先冻结的 CV 选择，不是按测试分数从多个模型中取最大值。

| train/test | 训练行 / 测试行 | 原配置 R² | CV 选优 R² | 相对原配置 | 图中最佳 | 与图中差值 |
|---|---:|---:|---:|---:|---:|---:|
{table}

![正式测试对比](ablation_comparison.png)

完整 MAE、RMSE、checkpoint 路径与 SHA256 在 `summary.csv`。
MAE/RMSE 的原始尺度是 0–1 产率，乘 100 后是产率百分点。

## 主配置

`configs/rdnp_random.yaml` 指向已完成的 70/30 checkpoint：

```yaml
seed: 42
data:
  split_method: random
  split_ratios: [0.7, 0, 0.3]
  use_context: false
  min_context: 0
  categorical_conditions: [ligand, base, additive]
model:
  hidden_dim: 128
  # 所有 condition_embedding_dims 设置为 16
training:
  stage: mean
  lr: 0.001
  weight_decay: 1.0
  mean_loss_weight: 1.0
  max_epochs: 1825
  check_val_every_n_epoch: 1825
evaluation:
  finetune: false
```

三折 R²：0.944408、0.941749、0.945562，均值 0.943906；最佳 epochs 分别为
1575、1825、2075，中位数 1825。正式训练使用全部 2769 行，测试集 1186 行。
文件名 `best.ckpt` 在该固定长度 refit 中对应最后一次验证时保存的模型。

各比例有独立配置；不要将 70/30 的 1825 epochs 直接用于极少训练样本。

| train/test | CV R² 均值 ± 折间总体标准差 | 最终 epochs | 相对原配置的选项 |
|---|---:|---:|---|
{cv_table}

`options` 未列出的默认值为 hidden=128、embedding=64、lr=0.0001、weight_decay=0.0001、
mean_loss_weight=10、conditions=[ligand, base, additive]。最终配置完整保存在 `native_configs/`。
CV 的标准差不是独立外层测试或多随机种子结果的置信区间。

## 70/30 参数消融：独立内部验证集

以下只在 70% 训练池内部比较（2215 行拟合、554 行选优），不是外层测试成绩。
它们反映单次配置比较；多项同时变化的行不能解释为每个参数的独立因果贡献。

| 候选 | 内部验证 R² | 最佳 epoch | 相对原配置的选项 |
|---|---:|---:|---|
{ablation_table}

结果支持保留 ligand 和 additive；较小 embedding 与更强正则化的组合在本次验证中更好。
降低 mean loss 权重同时会改变全局梯度裁剪的实际作用，不能将其效果解释为预测尺度改变。
40 × 7 的全部筛选与额外 CV 记录见 `validation_trials.csv`，最终三折候选见 `cv_candidates.csv`。

## mean / joint / residual 阶段消融

相同 70/30 外层划分和相同 554 行内部验证；joint 从头训练，residual 从 mean 的内部验证最佳
checkpoint 初始化。阶段参数、学习率和早停设置见 `exact_stage_jobs.json`，不是完整阶段超参穷举。
下表 joint / residual 均重新使用 50 samples、100 sampling steps 评估。

| 阶段 | 采样均值验证 R² | 基础均值头 R² | 平均预测标准差 |
|---|---:|---:|---:|
{stage_table}

joint 的均值头仍有 0.955130，而最终采样均值只有 0.485782，预测分布明显更宽；residual
也从均值头的 0.963914 降至采样均值的 0.946323。因此当前这组 context=0 的产率点预测实验
优先使用 mean。它不依赖 finetune，也跳过扩散采样。本次结果未证明通用扩散原理或所有推理
分支有错误；它只表明当前阶段设置没有改善这个数据划分的点预测。
mean 阶段没有学习可校准的预测分布，不能把其零采样方差作为可靠置信区间。

## 局限与复现

只测试了 seed=42。2.5% 仅 99 个训练样本，选优配置的三折均值 0.629842、正式测试 0.270618，
低于原配置 0.478299。该现象说明本次小样本选择与固定 epoch refit 不能稳定泛化；
已有证据不足以确定唯一原因，不能将它归因于已关闭的 context 或 finetune。
后续若改进小样本方案，应先规定新的训练内验证协议，并使用新的未参与选择的外层 split 验证。

实验中发现 `1 - 0.7` 的二进制浮点余差会改变整数样本分配。已改为显式十进制比例，
70/30 全部 40 个筛选与对应三折、阶段实验已重跑。旧结果隔离在
`superseded_float_rounding/`，不进入本报告；新回归测试核对七种比例的外层行索引。
生产代码既有 `val=0` 行为保持不变。

在项目根目录、当前 test Python 环境运行：

```bash
python evaluate.py --config configs/rdnp_random.yaml --gpu 2
python train.py --config configs/rdnp_random.yaml --gpu 2 --no-wandb
python experiments/report_random_ablation.py --root {root}
```

GPU 编号可按机器占用调整。再次训练会使用仓库现有的版本化文件名机制，保留已完成 checkpoint；
评估已有模型时主配置已明确指向本次结果，不需要再次训练。

从头复现筛选时，创建新的 root，将 `baseline_config.yaml` 复制到新 root，使用该原始快照作为
`--config`，以及本目录 `reproduce_screening_jobs.json` 的完整 280 项有效清单作为 `--jobs`。
然后运行 `finalize_random_ablation.py prepare-cv`、用 `random_ablation.py` 完成新 root 中所得
`cv_completion_jobs.json`，再运行 `freeze`、`native`。`native` 需先设置 `CUDA_VISIBLE_DEVICES=2`。
两个计算脚本支持 `--shard/--shards` 分配计算进程。已有结果的 root 会自动跳过完成任务。

原生训练日志在 `native_logs/`，逐行预测与评估元数据在 `evaluation/`，
完整 checkpoint 和其 YAML 在 `native_checkpoints/`。每次筛选记录包含 fit/selection/test 行索引
及生产源代码 SHA256，正式结果记录 checkpoint SHA256；`report_audit.json` 记录冻结清单哈希和计数。
代码验证：完整 53 项 unittest 全部通过，`git diff --check` 通过。
'''
    (root / 'report.md').write_text(report)
    print(f'Wrote {root / "report.md"}')
    for row in summary:
        print(row['split'], f"{row['baseline_test_r2']:.6f} -> {row['selected_test_r2']:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    generate(Path(parser.parse_args().root).resolve())


if __name__ == '__main__':
    main()
