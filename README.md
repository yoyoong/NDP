# R-DNP：条件残差扩散神经过程

模型只包含条件特征编码、ANP Context Encoder、条件均值预测器和残差 Denoiser。采样支持直接读取 Context，或先用 Context 适应一个临时输出头。模型配置入口为 `configs/rdnp_random.yaml` 和 `configs/rdnp_task.yaml`，特征配置统一在 `configs/features.yaml`。


## 自动特征准备

直接运行训练即可。`train.py` 根据模型配置中的数据集和 `data.representation`，在训练启动时准备所选反应表征；评估也会检查并更新需要的特征。无需独立提取命令。

`configs/features.yaml` 仅管理编码器参数、条件列选择、分子角色输入、名称到 SMILES 的映射和类别 embedding 维数。数据集、输入路径、划分方式和随机种子来自 `configs/rdnp_random.yaml` 或 `configs/rdnp_task.yaml`；条件列为 `null` 时采用对应数据集/任务的默认角色配置。表征方法直接在模型 YAML 的 `data.representation` 中选择，可取 `rxnfp`、`drfp`、`role_aware_morgan`；特征参数自动从 `configs/features.yaml` 加载。训练保存的配置包含这些参数的快照，恢复和评估时沿用该次运行的设置。

训练默认复用与当前化学输入和参数匹配的有效向量。每次启动都会重新读取源数据并组装完整反应输入；新增反应、底物/条件分子/产物变化或损坏的向量会自动重算，特征参数或缓存格式不匹配时会自动重建。温度、时间和产率变化会重新进入数据处理；分子结构未改变时，指纹可以继续复用。`--rebuild-features` 可在训练中强制重算全部所选特征。特征准备保持 Python、NumPy 和 PyTorch 的随机状态，避免缓存冷热影响模型初始化。

| 方法 | 默认维数 | 定义与实现参考 |
| --- | ---: | --- |
| `rxnfp` | 256 | [RXNFP 作者实现](https://github.com/rxn4chemistry/rxnfp)，对完整反应 SMILES 编码 |
| `drfp` | 2048 | [DRFP 论文](https://doi.org/10.1039/D1DD00006C)、[作者编码器](https://github.com/reymond-group/drfp/blob/main/src/drfp/fingerprint.py)，半径 3、包含整环；反应物与条件合并后对产物做子结构集合对称差 |
| `role_aware_morgan` | 12294 | [Role-aware Morgan 论文](https://arxiv.org/abs/2609.22167)、[作者 common.py](https://github.com/chinmaymirji/morgan-fp-yield-prediction/blob/main/training_scripts/utils/common.py)，半径 2、2048 维计数指纹、手性、逐分子截断至 50 再 `log1p` |

Morgan 按反应物 R、试剂/条件 M、产物 P 求和后拼接 `[R, M, P, P-R, P-(R+M), abs(P-(R+M))]`，再加入原实现的六个标量：三种角色的组分数量、反应物/试剂存在标志、组分总数。产物支持多个组分。DRFP 接入方式同时参考了作者的 [Ahneman 产率预测预处理](https://github.com/reymond-group/drfp/blob/main/scripts/encoding/encode_buchwald_hartwig_reactions.py) 和 [alchemical_pairs 的应用代码](https://github.com/reymond-group/alchemical_pairs/blob/main/fda_approved.ipynb)。这里只复用表征设计，训练器仍为 R-DNP。

每个实验行使用自己的完整反应特征，包含反应物、可用的 reagent/catalyst/ligand/base/solvent/additive 分子和产物；任务分组不再决定特征输入。Ahneman 从原始底物构造产物，并补入作者预处理中的固定钯催化剂；Perera 从完整反应的左侧分离底物，其余分子保留为条件。原子映射号移除、组分规范化排序；同一分子从反应字符串和条件列重复出现时避免重复加入，输入已有的重复组分保留。

RXNFP 默认使用 `rxnfp.input_format: precursors`，将组分转换为预训练模型使用的 `反应物.条件>>产物`。其词表中没有单独的 `>`，直接使用三段角色字符串会将两个分隔符编码为 `[UNK]`；DRFP 和 Role-aware Morgan 仍接收三段角色输入。该格式设置参与缓存签名，修复后的新训练会自动生成新缓存。已有保存配置缺少此字段时保留原有输入行为，以便复现相应 checkpoint；更改输入格式需要重新训练。

新 RXNFP 包含完整逐行条件，区别于旧实现的任务级反应核心输入；规范化 SMILES 和组分排序也会改变 Transformer 输入。当前条件 embedding 默认为 16 维，旧 task 配置为 64 维。比较新旧方法时应分别控制这些因素，不能将差异视为单纯的代码迁移。

名称或编号无法直接生成分子指纹时保留已有类别 embedding，并给出提示；可在 `inputs.smiles_mappings` 中补充分子结构，例如 `base: {triethylamine: CCN(CC)CC}`。条件列已有 SMILES 或完整反应已携带的分子会保留。温度、时间沿用训练集的插补、标准化，不从验证或测试产率学习特征。产率、任务 ID 和行号不参与指纹计算。

缓存保存在 `data/<dataset>/features/<representation>/<signature>.pt`，按数据集、表征方法和参数签名区分，相同反应去重存储。random/task 划分共用同一特征库；训练按当前 seed、比例、任务分组和筛选条件在内存中选择行。写入时加锁并原子替换；按源行和分子输入对齐，检查参数、维数和有限性。新训练使用完整逐行反应表征；已有 v2 任务核心缓存仅供旧 checkpoint 评估使用。

例如，在 `configs/rdnp_random.yaml` 中设置：

```yaml
data:
  representation: drfp  # 也可选 rxnfp 或 role_aware_morgan
  dataset: buchwald_hartwig_ahneman
  split_method: random
```

然后直接训练和评估：

```bash
python train.py --config configs/rdnp_random.yaml --gpu 0

# 首次运行保存的配置；后续版本使用终端输出的实际 config-vN.yaml
python evaluate.py --config checkpoints/buchwald_hartwig_ahneman/random/config.yaml --gpu 0
```

checkpoint 和评估结果按数据集/任务类型保存到 `checkpoints/<dataset>/<split_method>/`、`outputs/<dataset>/<split_method>/`。更换表征方法继续使用这两个目录，新训练通过 `-v1`、`-v2` 等文件名后缀区分。评估使用该次训练保存的配置，特征选择和实际 checkpoint 会随配置一起恢复。

有 Context 的任务划分使用 `configs/rdnp_task.yaml`，目录同样按其中的 `data.dataset` 和 `data.split_method` 生成。CPU 运行将 `--gpu 0` 改为 `--cpu`。

## 模型与损失

产率在数据处理中统一为 `[0,1]`，连续反应条件使用训练集统计量标准化。分类条件使用 embedding，与反应特征和连续条件拼接为 `X`。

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
python train.py --config configs/rdnp_random.yaml --stage joint --max-epochs 500 --gpu 0
```

训练启动时自动检查并准备当前特征，缓存可供多次训练复用。`suzuki_miyaura_perera` 按底物组成任务使用 `split_method: substrate`；`random` 按行划分，再把每个 split 组织成一个全局任务。`random` 的训练、验证和评估始终使用 K=0，忽略 `use_context: true`、`context_percentages`、`validation_context_percentages` 和 `min_context`；全部行作为 Target。只有按任务划分时才可使用 Context，并遵循 `use_context` 配置。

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
python train.py --config configs/rdnp_random.yaml --stage mean --run-name repair-mean --max-epochs 300 --gpu 0
python train.py --config configs/rdnp_random.yaml --stage residual --run-name repair-residual \
  --init-checkpoint checkpoints/suzuki_miyaura_perera/substrate/best-repair-mean.ckpt \
  --max-epochs 500 --gpu 0
```

也可使用原命令 `--stage joint` 同时训练两项损失。新训练直接复用 `evaluation.finetune/finetune_steps/finetune_lr` 执行验证并选择 checkpoint，避免用未适应的验证分数选择部署时需要适应的模型。临时输出头只用于验证预测，不参与训练梯度或更新全局参数；没有这些设置的旧 checkpoint 保持原有验证行为。修改验证适应设置后应开始新运行，避免将历史验证分数与新的口径混用。

开始新训练默认保留已有文件，并自动使用 `-v1`、`-v2` 等文件名后缀。`--run-name` 指定后缀且禁止覆盖已有同名运行。恢复训练使用对应运行保存的配置和 `last` checkpoint：

```bash
python train.py --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml \
  --resume --max-epochs 1000 --gpu 0
```

`--fast-dev-run` 用于单 batch 检查，不保存 checkpoint；`--rebuild-features` 可强制重算当前训练表征，默认自动更新需要变化的特征。不要用旧保存配置恢复失败运行来代替新配置训练；`--resume` 不允许改变输出参数化或 Context 输入尺度。用 `--init-checkpoint` 迁移 epsilon 到 v 时会保留均值、重置 Denoiser，防止把同形状权重误当成另一种物理含义；改变输入尺度时会同时调整第一层标签列以保持初始化函数。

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
python evaluate.py --config configs/rdnp_random.yaml \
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
src/features/
    __init__.py
    extract_features.py  # 配置、输入组装、缓存及训练时自动准备
    rxnfp_features.py
    drfp_features.py
    morgan_features.py
data/<dataset>/features/<representation>/
    <signature>.pt, <signature>.lock
checkpoints/<dataset>/<split_method>/
    best.ckpt, last.ckpt, config.yaml, best.yaml
outputs/<dataset>/<split_method>/
    evaluation_metadata.json, contexts.csv, predictions.csv
    metrics_by_task_context.csv, metrics_summary.csv
    predicted_vs_true.png, context_size_vs_error.png, uncertainty_vs_context_size.png
```

多次训练的配置和权重使用相同文件名后缀。训练指标在终端显示，可选通过 W&B 记录，不保存本地训练曲线 CSV 或训练摘要 JSON。评估生成的 CSV、PNG 和 JSON 使用固定文件名，每次评估直接覆盖输出目录中的同名文件，不随 checkpoint 添加版本后缀。`metrics_by_task_context.csv` 保留逐次指标，`predictions.csv` 保存按条件平均后的预测，`metrics_summary.csv` 每行对应一个任务和 Context 比例。终端按任务分别显示汇总，不打印全局 Average R2。metadata 的 `average_r2` 保留为各任务/比例汇总 R² 的宏平均，并记录新的聚合方法。保存的配置包含实际 checkpoint、特征参数快照和数据划分参数，复现实验时使用该配置。

旧复杂分支的消融、诊断、试跑结果与对应 R-DNP 权重已清理；原始数据、数据缓存和其他数据集的原 NDP 结果保留。旧复杂架构 checkpoint 不兼容当前模型，需要重新训练。

测试：

```bash
python -m unittest discover -s tests -v
```
