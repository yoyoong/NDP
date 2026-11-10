# R-DNP：条件残差扩散神经过程

模型只包含条件特征编码、ANP Context Encoder、条件均值预测器和残差 Denoiser。采样支持直接读取 Context，或先用 Context 适应一个临时输出头。唯一配置入口是 `configs/rdnp.yaml`。

## 模型与损失

产率在数据处理中统一为 `[0,1]`，连续反应条件使用训练集统计量标准化。分类条件使用 embedding，与 RXNFP 和连续条件拼接为 `X`。

\[
H_C=E_\phi(X_C,Y_C),\qquad \mu_T=g_\phi(X_T,H_C)
\]

Context Encoder 对 `(X_C,Y_C)` 编码并进行 Self-Attention；Mean Predictor 以 `X_T` 为 query，对 `H_C` 进行 Cross-Attention。Context 为空时跳过 Cross-Attention，使用同一个预测头给出无观测预测。均值预测头不使用 Target Self-Attention。

\[
\Delta_0=Y_T-\operatorname{stopgrad}(\mu_T),\qquad
\Delta_t=\sqrt{\bar\alpha_t}\Delta_0+\sqrt{1-\bar\alpha_t}\epsilon
\]

Denoiser 输入 `Delta_t, t, X_T, H_C, stopgrad(mu_T)`，保留 Target Self-Attention 和 Context Cross-Attention。默认 `prediction_type: v` 只改变同一个输出头的数值参数化：

\[
\hat\epsilon=\sqrt{1-\bar\alpha_t}\Delta_t+\sqrt{\bar\alpha_t}v_\theta,
\qquad
\hat\Delta_0=\sqrt{\bar\alpha_t}\Delta_t-\sqrt{1-\bar\alpha_t}v_\theta.
\]

这使恢复残差时不再除以接近零的 `sqrt(alpha_bar)`。训练仍计算下面的 **epsilon MSE**，不是另加一项 v MSE；两者关系是 `epsilon_MSE = alpha_bar * v_MSE`。`prediction_type: epsilon` 用于复核旧的直接噪声预测 checkpoint；加载旧权重时缺省保持 epsilon，不会悄悄改变其含义。

\[
\mathcal L=\lambda_{mean}\operatorname{MSE}(\mu_T,Y_T)
+\lambda_{diff}\operatorname{MSE}(\hat\epsilon,\epsilon)
\]

各项 MSE 都对当前任务的未观测 Target 取平均，然后对 batch 中的任务取平均。`mean_loss` 是归一化产率误差，`diffusion_loss` 是标准高斯噪声误差，数值尺度不同是正常的。日志记录未加权分项，`loss` 使用配置中的权重。

当前 `mean_loss_weight: 10`、`diffusion_loss_weight: 1`，联合训练总损失为 `10 * mean_loss + diffusion_loss`。扩散训练以 `Y_T - mu.detach()` 为残差，以同一个停止梯度的均值为条件。

没有残差缩放、产率居中、残差适配器、kernel ridge、先验辅助损失、Context inpainting、样本重居中或模型混合。输出头适应仅在采样时按 `finetune` 开关执行，临时复制现有输出头，没有增加持久网络层或参数。训练没有输出头适应内循环或指导损失；已有简化架构 checkpoint 的权重仍可加载，保存配置中的旧指导参数会被忽略。

`model.context_y_scale: 64` 只放大 Context Encoder 输入的产率通道，使一个标量标签能与数百个 X 特征竞争；不改变产率、残差和损失的单位。`training.task_shift_std` 默认设为 `0.0`，保持实测产率不变。设为正数时，有 Context 的 mean/joint 训练 episode 会为同一任务全部产率加同一个随机偏移并限制到物理边界，Context 和 Target 始终使用一致标签；零 Context、冻结的 residual 阶段及验证/测试均不施加偏移。此增强会改变任务响应分布，不能仅凭“鼓励使用 Context”就认为它必然有益。Perera substrate 的对照中，关闭原有 `0.15` 偏移并按实际 fine-tune 方式选择 checkpoint 后，验证平均 R² 优于原模型。

## 训练

在项目目录、已安装 `requirements.txt` 依赖的环境中运行：

```bash
python train.py --config configs/rdnp.yaml --stage joint --max-epochs 500 --gpu 0
```

数据预处理自动执行并复用 RXNFP 缓存，无需单独运行预处理脚本。`suzuki_miyaura_perera` 按底物组成任务使用 `split_method: substrate`；`random` 按行划分，再把每个 split 组织成一个全局任务。`random` 的训练、验证和评估始终使用 K=0，忽略 `use_context: true`、`context_percentages`、`validation_context_percentages` 和 `min_context`；全部行作为 Target。只有按任务划分时才可使用 Context，并遵循 `use_context` 配置。

训练伪代码：

```python
for task in training_tasks:
    percentage = random_choice(data.context_percentages)
    C, T = random_disjoint_context_and_remaining_targets(task, percentage)
    Y = task.y
    if stage != "residual" and len(C):
        Y = clip(Y + normal(0, task_shift_std), 0, 1)  # 仅训练 episode
    H_C = context_encoder(X[C], Y[C]) if len(C) else None
    mu = mean_predictor(X[T], H_C)
    mean_loss = mse(mu, Y[T])
    if stage != "mean":
        delta0 = Y[T] - mu.detach()
        t, epsilon = random_timestep(), randn_like(delta0)
        delta_t = sqrt(alpha_bar[t]) * delta0 + sqrt(1 - alpha_bar[t]) * epsilon
        head = denoiser(delta_t, t, X[T], H_C, mu.detach())
        delta_hat, epsilon_hat = diffusion.model_predictions(delta_t, t, head)
        diffusion_loss = mse(epsilon_hat, epsilon)
    optimize(active_mean_loss + active_diffusion_loss)  # 按阶段选择并加权
```

保留三个训练阶段：

| 阶段 | 更新模块 | 训练目标 | 验证预测 |
|---|---|---|---|
| `mean` | Condition Encoder、Context Encoder、Mean Predictor | 加权 mean MSE | 基础均值 |
| `residual` | Denoiser | 加权 epsilon MSE | 完整生成样本的均值 |
| `joint` | 全部模块 | 两项加权 MSE，扩散均值 detach | 完整生成样本的均值 |

`residual` 阶段会同时冻结均值相关模块的参数并关闭其 dropout。联合训练中，扩散仍可通过 `X_T` 和 `H_C` 更新共享编码器；不会沿残差构造或基础均值条件反向更新 Mean Predictor。

建议先分阶段训练，确认均值预测器后再训练残差。新运行使用独立后缀，保留旧失败运行用于比较：

```bash
python train.py --config configs/rdnp.yaml --stage mean --run-name repair-mean --max-epochs 300 --gpu 0
python train.py --config configs/rdnp.yaml --stage residual --run-name repair-residual \
  --init-checkpoint checkpoints/suzuki_miyaura_perera/substrate/best-repair-mean.ckpt \
  --max-epochs 500 --gpu 0
```

也可使用原命令 `--stage joint` 同时训练两项损失。新训练直接复用 `evaluation.finetune/finetune_steps/finetune_lr` 执行验证并选择 checkpoint，避免用未适应的验证分数选择部署时需要适应的模型。临时输出头只用于验证预测，不参与训练梯度或更新全局参数；没有这些设置的旧 checkpoint 保持原有验证行为。修改验证适应设置后应开始新运行，避免将历史验证分数与新的口径混用。

开始新训练默认保留已有文件，并自动使用 `-v1`、`-v2` 等文件名后缀。`--run-name` 指定后缀且禁止覆盖已有同名运行。恢复训练使用对应运行保存的配置和 `last` checkpoint：

```bash
python train.py --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml \
  --resume --max-epochs 1000 --gpu 0
```

`--fast-dev-run` 用于单 batch 检查，不保存 checkpoint；`--rebuild-data` 强制重建特征缓存。数据对齐已经检查过，本次修复无需重建数据。不要用旧保存配置恢复失败运行来代替新配置训练；`--resume` 不允许改变输出参数化或 Context 输入尺度。用 `--init-checkpoint` 迁移 epsilon 到 v 时会保留均值、重置 Denoiser，防止把同形状权重误当成另一种物理含义；改变输入尺度时会同时调整第一层标签列以保持初始化函数。

## 采样与评价

在实际传给评估入口的配置中设置：

```yaml
evaluation:
  finetune: true
  finetune_steps: 100
  finetune_lr: 0.001
```

`split_method: random` 时，配置解析始终强制 `evaluation.finetune: false`，无论配置或旧 checkpoint 是否启用；验证、评估日志和 metadata 均使用实际关闭后的设置。只有按任务划分时，`finetune: true` 才会启用适应，设为 `false` 或省略该字段则保持不更新参数的推理。`finetune_steps` 控制临时输出头的 Adam 更新步数，`finetune_lr` 是其学习率，与 `training.lr` 独立。只需保留这三个采样配置。旧的 `config-v5.yaml` 等保存配置没有新字段时默认关闭，要修改实际使用的那份配置，或用新配置显式指定已有 checkpoint：

```bash
python evaluate.py --config configs/rdnp.yaml \
  --checkpoint checkpoints/suzuki_miyaura_perera/substrate/best-v5.ckpt --gpu 0
```

适应全部位于 `model.sample_task()` 调用的模型内部：每组 Context/Target 只复制并适应一次 `mean_predictor.output`，仅拟合 `Y_C`，关闭特征 dropout，不读取 `Y_T`。适应后的均值同时作为 Denoiser 条件和最终产率重建的基础，所有样本块和反向扩散时间步共用它。零 Context 自动跳过适应；调用结束后丢弃临时副本，不改变全局权重、已有梯度、冻结标志或训练模式。支持外部 `torch.no_grad()` 和 `torch.inference_mode()` 调用。

直接调用模型时，同样通过采样参数开启：

```python
samples = model.sample_task(
    task, context_indices, target_indices,
    num_samples=50, sample_batch_size=10,
    finetune=True, finetune_steps=100, finetune_lr=0.001,
)
```

评估入口只传递设置并记录 metadata，不负责拟合输出头，也不会用点预测替换样本均值。内部通过 `return_base_mean=True` 同时取得本次采样使用的基础均值，`base_R2` 因而在开启适应时评价 `mu_FT`；默认模型采样 API 仍只返回 `[S, N_T]` 的样本张量。

```python
H_C = context_encoder(X_C, Y_C)
mu = mean_predictor(X_T, H_C)
if finetune and len(X_C):
    mu = adapt_local_output_head_on_context(X_C, Y_C, X_T, H_C)
for draw in range(num_samples):
    delta = randn(num_targets, 1)
    delta = reverse_diffusion(delta, X_T, H_C, mu)
    sample[draw] = clip(mu + delta, 0, 1) # 仅在恢复产率后处理边界
prediction = sample.mean(axis=0)
uncertainty = sample.std(axis=0)
```

`finetune: true` 可以用于已有 joint/residual checkpoint，但原有 Denoiser 是以未适应的基础均值和残差训练的；此开关不会自动重训扩散或保证适应后的完整生成 R²。采样使用 `mu_FT` 作为条件并重新生成残差，不进行样本重居中；均值、方差、区间和正式 R² 始终来自同一批最终样本，不能把 `base_R2` 当作完整生成性能。

默认使用 1000 个线性扩散时间步，终点 `alpha_bar` 约为 `4e-5`，与标准高斯初始化相匹配；DDIM 反向过程只走 100 步。`ddim_eta: 0` 使用确定性 DDIM 更新，每次初始化的噪声仍不同；`eta: 1` 且走全部时间步时为 DDPM 后验采样。残差反向过程不裁剪。

直接联合训练后的评估：

```bash
python evaluate.py --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml --gpu 0
```

分阶段训练后的评估：

```bash
python evaluate.py --config checkpoints/suzuki_miyaura_perera/substrate/config-repair-residual.yaml --gpu 0
```

也可通过 `--checkpoint`、`--output-dir`、`--num-samples`、`--sampling-steps` 覆盖对应评估参数。评估入口自动识别 checkpoint 的训练阶段：`joint/residual` 评价完整生成结果；`mean` 直接评价均值预测器，不调用未训练的扩散模型，同样支持 `evaluation.finetune`。例如：

```bash
python evaluate.py --config checkpoints/suzuki_miyaura_perera/substrate/config-repair-mean.yaml --gpu 0
```

mean 阶段仍生成 CSV、图片和 metadata，`R2 = base_R2`，最终点预测统一限制在 `[0,1]`，不裁剪训练中的均值或扩散残差。每组 Context 只有一次确定性预测，`num_samples` 和 `sampling_steps` 不生效；metadata 记录实际 `num_samples: 1`、`sampling_steps: 0` 和 `prediction_mode: mean_only`。单次 Context 的方差为零；离线汇总多个 Context 重复后，标准差和区间反映 Context 选择造成的预测差异，不能作为学到的扩散不确定性。评估输出仍直接覆盖同名文件。

验证与评估共用 `src/evaluation.py`。`random` 始终仅使用 `[0]`，包括加载保存了非零 Context 比例的旧 checkpoint；不会抽取 Context 或进行基于 Context 的微调。按任务划分且启用 Context 时，使用 checkpoint 保存的 `validation_context_percentages`，例如 `[0, 1.25, 2.5, 5, 10, 20]`：

1. 每个任务、每次重复先固定一个随机排列，各档 Context 使用嵌套前缀。`K=round(N*p/100)`，正比例至少 `min_context` 个点，0% 始终为零。
2. 各档均评价最大 Context 集合之外的同一批 Target，保证未知点集合可比；每次重复保留自己的条件预测分布。实际部署可查询任何未观测条件，不受这套评分划分限制。
3. 训练验证每个任务、每档比例、每次重复分别计算 R²，再等权平均，**0% 和 1.25% 均纳入验证均值**。离线评估按任务、Context 比例和 `row_id` 对齐，将同一条件在可用重复中的预测取平均，再计算该任务/比例的 MAE、RMSE、R² 和基础均值指标；任务间分别汇总。Target 在某次重复中不存在时，不补零，也不纳入该点的重复计数。
4. checkpoint 固定按 `val/r2` 最大化选取，EarlyStopping 也监控该指标。`patience` 是验证检查次数。
5. mean 阶段验证基础均值，residual/joint 阶段验证完整生成结果。离线评估与验证的默认采样次数不同，因此分数会有 Monte Carlo 差异。

离线评估将每个条件在各可用 Context 重复下的最终产率样本合并成等权经验混合分布，其均值恰好是各次预测均值的平均。MAE、RMSE、R²、标准差、经验区间、覆盖率、区间宽度和高斯近似 NLL 均来自该混合分布。标准差同时包含单次采样变化和不同 Context 预测之间的变化；`variance_floor` 仅用于 NLL 数值稳定，不改写样本方差或区间。每个条件实际参与的重复数保存在 `predictions.csv` 的 `n_repeats` 中。

同时报告 `base_r2/base_rmse` 作为基础均值诊断，以及 `sample_boundary_fraction`。这些诊断不会替换完整生成分布的 R² 或不确定性。若生成 R² 远低于 base R² 且样本大部分落在 0/1，应检查扩散，而不能仅根据 noise MSE 下降断言模型学好了。旧直接 epsilon 配置在末端约有 157 倍的噪声误差放大；原失败运行的详细检查见输出目录中的 `diagnosis_20261106.md`。

## 文件组织

```text
data/<dataset>/<split_method>/
    rxnfp_<split_method>_{train,val,test}.pt
    <split_method>_{train,val,test}.csv
checkpoints/<dataset>/<split_method>/
    best.ckpt, last.ckpt, config.yaml, best.yaml
outputs/<dataset>/<split_method>/
    evaluation_metadata.json, contexts.csv, predictions.csv
    metrics_by_task_context.csv, metrics_summary.csv
    predicted_vs_true.png, context_size_vs_error.png, uncertainty_vs_context_size.png
```

多次训练的配置和权重使用相同文件名后缀。训练指标在终端显示，可选通过 W&B 记录，不保存本地训练曲线 CSV 或训练摘要 JSON。评估生成的 CSV、PNG 和 JSON 使用固定文件名，每次评估直接覆盖输出目录中的同名文件，不随 checkpoint 添加版本后缀。`metrics_by_task_context.csv` 保留逐次指标，`predictions.csv` 保存按条件平均后的预测，`metrics_summary.csv` 每行对应一个任务和 Context 比例。终端按任务分别显示汇总，不打印全局 Average R2。metadata 的 `average_r2` 保留为各任务/比例汇总 R² 的宏平均，并记录新的聚合方法。保存的配置包含实际 checkpoint 和数据划分参数，复现实验时使用该配置。

旧复杂分支的消融、诊断、试跑结果与对应 R-DNP 权重已清理；原始数据、数据缓存和其他数据集的原 NDP 结果保留。旧复杂架构 checkpoint 不兼容当前模型，需要重新训练。

测试：

```bash
python -m unittest discover -s tests -v
```
