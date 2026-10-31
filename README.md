# Multi-dataset HTE Residual Diffusion Neural Process (R-DNP)

这是一个 PyTorch / PyTorch Lightning 的条件残差扩散神经过程（R-DNP）。保留原有 Context Encoder、Mean Predictor、Target Denoiser 和 GaussianDiffusion，先由 context 预测基础均值，再联合生成 target 残差，最终返回 `clip(mu + residual, 0, 1)`。测试默认无需梯度更新。task-level 划分用于对训练中从未出现过的 substrate pair 或 reagent task，仅给 K 条 context reactions 后，联合生成其余 condition space 的完整 yield function；`random` 划分则将所有数据视为一个 Global Task，按行划分后在各 split 内进行 context-conditioned few-shot prediction。

## 数据与防泄漏设计

同时支持 Ahneman Buchwald–Hartwig 数据的 `FullCV_01` sheet：3,955 条反应、15 种 aryl halides、4 种 ligands、3 种 bases 和 22 种 additives（原表缺少 5 个组合）。`split_method: substrate` 使用原来的 15 个底物任务；`split_method: additive` 则把 22 个添加剂作为任务，芳基卤化物/配体/碱作为 task 内条件，用于严格测试 unseen-additive prediction。`split_method: random` 按 reaction row 划分，每个 split 的全部行组成同一个 Global Task；原始底物 task ID 只用于查找每行对应的 RXNFP，不再决定模型任务边界。random 不按原始 task 的 `min_task_size` 过滤，保留所有反应行。

Perera Suzuki–Miyaura 数据包含 5,760 条反应、15 个 substrate tasks、每个 task 384 个 condition points。使用 `substrate` 方法时按完整 task 而非 reaction row 切分；仅 `random` 方法按行切分。

Nielsen deoxyfluorination 数据使用 `deoxyfluorination_nielsen` 标签：37 个 alcohols × 5 个 sulfonyl fluorides 构成 185 个 substrate-pair tasks，每个 task 含 4 个 base conditions。默认按 `[0.8, 0.1, 0.1]` 划分为 149/18/18 个 train/val/test tasks，reaction core 为 `alcohol.sulfonyl_fluoride>>fluorinated_product`。

Reaxys-MultiCondi-Yield 数据使用 `reaxys_multicondi_yield` 标签。原始 train/val/test 文件合并为 `Reaxys-MultiCondi-Yield.csv` 后统一重新划分：`split_method: reaction` 把 `can_rxn_smiles` 作为完整 task 划分，`split_method: random` 则按 reaction row 划分并组成 Global Task；两者均由 `split_ratios` 控制，默认比例为 `[0.6, 0.2, 0.2]`。每行使用 reaction RXNFP 以及 `new_reagent_smi`/`new_catalyst_smi`/`new_solvent_smi` 离散条件预测产率，当前不启用 `new_time`/`new_temperature`。Reaxys 的 reaction-task 划分默认 `use_context: false`，使用 K=0，不支持 `--finetune`；random 则默认启用 context，可进行 few-shot prediction 和 `--finetune`。显式设置 `use_context: false` 仍可禁用 context。

数据集相关的文件路径、sheet、列 aliases、task 字段和 categorical/continuous conditions 都集中注册在 `src/data.py` 的 `DATASETS`。所有条件的 embedding dimensions 在 `configs/demo.yaml` 的 `model.condition_embedding_dims` 中统一配置；不同数据集只会使用各自所需的条件。数据集只需选择：

```yaml
data:
  dataset: buchwald_hartwig_ahneman
  split_method: additive
  split_ratios: [0.8, 0.0, 0.2]
```

其他可选标签为 `buchwald_hartwig_rinehart`、`deoxyfluorination_nielsen`、`suzuki_miyaura_perera` 和 `reaxys_multicondi_yield`。Ahneman 的 task-level 方法还支持 `ligand` 和 `base`；所有数据集都支持 `random`。所有方法（包括默认的 substrate）均使用独立的 `data/<dataset>/<split_method>/` 和 `outputs/<dataset>/<split_method>/`。旧配置中的 `task_axis` 仍可读取，新配置使用 `split_method`。

`split_ratios` 顺序为 train/val/test。正常情况下三者是不重叠且和为 1 的划分；当 val 比例为 0 时，先按 train/test 比例完成划分，再从 train 中固定随机抽取 10% 作为重叠的 validation，train 本身保持不变。因此 `[0.7, 0.0, 0.3]` 会得到名义比例 `[0.7, 0.07, 0.3]`，三者相加为 107% 是预期行为。`random` 方法按 reaction row 抽取；task-level 方法按完整 task 抽取，避免拆散 task。

Perera 原始 Excel 含 substrate 标签和 ligand/base/solvent/yield；processed TSV 含完整 reaction SMILES、归一化 yield 和原 Excel 的零基行号。加载器会自动按数据集注册的列 aliases 识别并把两者一对一合并。当前两张表没有 temperature/time，因此连续 condition 向量长度为 0；以后表中出现对应字段时会自动启用，并只用 train tasks 拟合 standardization statistics。

偶联数据的 reaction core 严格构造成：

```text
electrophile_smiles.nucleophile_smiles>>product_smiles
```

底物任务使用偶联 reaction core 生成 task-level RXNFP；添加剂/配体/碱任务使用对应试剂 SMILES 的 identity reaction 生成 task-level RXNFP，从而让测试任务结构可用而 yield 不泄漏。训练和评估启动时自动检查并准备数据。缓存有效时直接复用；比例、seed 或原始数据变化时刷新划分成员和 CSV，只为缺失/结构变化的 task 计算 RXNFP。模型名称/向量维度变化会重新生成不兼容的向量。旧路径中的兼容缓存可自动迁入新布局，旧文件保留。epoch 内不调用 RXNFP Transformer。

默认目录结构如下，文件名也包含 split_method，比例不单独建目录：

```text
data/<dataset>/<split_method>/
  rxnfp_<split_method>_train.pt     # 同样有 val/test
  <split_method>_train.csv          # 原始行，同样有 val/test
checkpoints/<dataset>/<split_method>/<stage>/  # stage 为 mean/residual/joint
  best.ckpt, best.yaml, last.ckpt, config.yaml, logs/
outputs/<dataset>/<split_method>/
  evaluation/mean/                 # 按实际 checkpoint 的 stage 保存
  ablations/context/
  diagnostics/context/
```

每份缓存保存成员、seed、比例、输入指纹和 RXNFP 模型信息；无需 task_split.json。CSV 保留原始列及原文件行序。写缓存使用进程锁和原子替换，RXNFP 推理不改变训练/采样 RNG。可用 `paths.data_root` / `paths.checkpoint_root` / `paths.output_root` 更换根目录；显式的旧 paths 或 CLI 目录覆盖仍可使用。新示例不再硬编码 checkpoint/output 路径，修改 dataset/split_method 会自动选择对应目录。

缺失 ligand/base 被显式编码为 `__NONE__`，不是丢行。yield 被转换并截断到 `[0,1]`。

## 模型

- `x = RXNFP + 当前任务轴下启用的 categorical condition embeddings + standardized continuous conditions`；普通 task 共享一个 RXNFP，Global Task 则为每行保留对应的 RXNFP。
- context token：`MLP([x_context, y_context])`，随后使用 4 层、无位置编码的 Transformer encoder，因此对 context 排列保持 equivariance，cross-attention 聚合对排列保持 invariant。
- 基础均值：`mu = mean_predictor(x_target, context_encoder(x_context, y_context))`。
- 训练扩散对象：`residual = (y_target - mu.detach()) / residual_scale`；Denoiser 的均值条件同样使用 `mu.detach()`。`residual_scale` 默认 1，若预训练均值后的训练集残差明显小于单位尺度，可设为该训练集残差的 RMS 附近；采样及 context inpainting 使用完全相同的缩放。
- target token：`MLP([x_target, noisy_residual, mu, diffusion_time_embedding])`。
- 所有 target conditions 先经过 4 层 self-attention，再以 target 为 query、context representations 为 key/value 做 cross-attention。
- 100-step cosine VP/DDPM forward process；`alpha_bar_T≈2.4e-7`，因此终点与采样所用的标准 Gaussian 一致。训练仍预测加入的 Gaussian noise。
- 同一 task 的整个 target residual vector 使用同一个 diffusion time 并联合 denoise，保留 Target Self-Attention 和 Context Cross-Attention。
- 残差反向扩散不裁剪，即使旧配置设置 `clip_denoised: true` 也会禁用。仅在 `mu + residual` 恢复为产率后裁剪到 `[0,1]`。
- 保留 `center_yields`：为 true 时，context、mean、残差目标使用旧配置的内部坐标 `z=2y-1`，残差为 `z-mu_z`，最终返回 `(mu_z+residual+1)/2`；为 false 时直接使用原始归一化产率，新示例采用 false。
- `inpaint_context: true` 且 `include_context_in_target: true` 时，将观测 context 留在采样的 self-attention set 内，但钳定的是已知残差 `y_context - mu_context` 的加噪轨迹。target 已含 context 时不重复添加；`include_context_in_target: false` 时采样也只处理剩余 target。
- `prediction_type: epsilon` 使用原始噪声 MSE，兼容已有 checkpoint。`prediction_type: v` 使用 `v = sqrt(alpha_bar)*eps - sqrt(1-alpha_bar)*residual` 的 MSE，采样时以 `residual_0 = sqrt(alpha_bar)*residual_t - sqrt(1-alpha_bar)*v_hat` 恢复残差，避免 epsilon 在 cosine 近零 SNR 终点的除法误差放大。这改变了去噪回归目标，不能只改 YAML 就把旧 epsilon 权重解释成 v；需要重训 denoiser。
- 联合损失为 `mean_loss_weight * mean_loss + diffusion_loss_weight * diffusion_loss`；最终产率为 `mu + residual_scale * residual_sample`，再恢复内部坐标并裁剪。旧的采样均值重定位及扩散采样后的 context residual shrinkage 已移除，旧 YAML 中对应字段不再生效。
- 采样支持完整 100 steps 或缩短的 stochastic DDIM/generalized DDPM schedule。`ddim_eta: 0.5` 保留随机性；多次函数采样给出 mean/std/empirical interval。
- `split_method: random` 时，train/val/test 各自包含一个 Global Task，使用相同的 task ID。context encoder、target self-attention 和 cross-attention 均参与训练与预测；context 和 target 只从当前 split 内抽取。

训练时先随机选 task batch，再从 `data.context_percentages` 选择 context 百分比。默认 target 包含整个 condition grid；可用 `include_context_in_target: false` 改为仅 denoise remaining points。`use_context: false` 会让训练和评估使用 K=0。所有划分方法统一使用 `data.task_batch_size`；random 的每个 split 只有一个任务，因此通常设为 1。已删除 `pointwise_mode` 和 `row_batch_size` 参数，旧配置中的这两个字段会被忽略。

### 显式 Context 残差适配：无需 fine-tuning

`configs/rdnp_context.yaml` 使用 `model.mean_mode: context_residual`。原配置和旧 checkpoint 默认使用 `attention`，可以继续训练/评估。新结构需先训练新的 mean checkpoint，不能直接将旧 checkpoint 当作新结构加载。

Mean Predictor 的逐点先验为 `p(x)`，Context 误差为 `e_i=y_i-p(x_i)`。新均值为：

```text
mu_j = p(x_j) + K/(K+lambda_global) * mean(e)
       + gain * K/(K+lambda_local) * sum_i attention(x_j,x_i) * (e_i-mean(e))
```

Attention 在可学习条件投影空间中计算，残差是其 scalar values；两个正收缩参数、温度、local gain 和条件投影通过训练任务的未观察点误差共同学习。均值头不做 Target Self-Attention，因此同一条件的基础预测不依赖查询集合或分块方式。ContextEncoder 和 Denoiser 的 Cross-Attention、Denoiser 的联合 Target Self-Attention 保留。K=0 时返回先验。适配发生在残差定义之前，全部样本共享此均值；采样没有优化器、参数更新或均值重定位。

`training.mean_loss_on_unobserved: true` 仅在未观察点监督均值；`prior_loss_weight` 为同一批未观察点的先验 MSE 权重。扩散仍可保留完整 condition grid 和 Context inpainting，避免将均值监督的划分与联合扩散的输入结构混为一谈。mean 阶段不训练 Denoiser；新结构的 residual 阶段固定 ConditionEncoder、先验及 Adapter，训练 ContextEncoder 和 Denoiser，因为 ContextEncoder 未通过新 mean 分支获得监督。

可选 `task_shift_std`、`task_scale_std` 为训练 episode 采样整个任务共用的产率偏移/正比例变换，Context 和 Target 同步变化并裁剪至 [0,1]。validation/test 不做该增强。新均值 checkpoint 按 `val/context_mse` 选择：多个 Context 比例在相同未观察点上的误差，避免只选择单一 Context 大小或去噪误差最小的模型。

```bash
# 以下以 suzuki_miyaura_perera / substrate 为例；无需先运行数据预处理命令。
python train.py --config configs/rdnp_context.yaml --stage mean --max-epochs 100 --gpu 0 --no-wandb
python train.py --config configs/rdnp_context.yaml --stage residual --max-epochs 100 \
  --init-checkpoint checkpoints/suzuki_miyaura_perera/substrate/mean/best.ckpt --gpu 0 --no-wandb
python evaluate.py \
  --config checkpoints/suzuki_miyaura_perera/substrate/residual/config.yaml --gpu 0
```

目录已有 checkpoint 时，Lightning 会使用 `best-v1.ckpt` 等版本名。以训练打印的 `Best checkpoint` 为准；`config.yaml` 指向最近完成的训练结果，每个最佳 checkpoint 还保存独立的 `best.yaml` / `best-v1.yaml`，保留当次数据比例、seed 和实际权重路径。可直接用对应 YAML 评估。再次运行 mean 后，residual 的 `--init-checkpoint` 使用该次实际选中的权重。

新配置开启 `evaluation.fixed_targets`：每次 repeat 在最大 Context 集以外固定评分点，使用同一完整查询集合和配对噪声比较各 Context 大小。原配置保持原评估方式，也可加 `--fixed-targets`。所有 MAE/RMSE/R²、标准差、区间和 NLL 仍来自同一组最终产率样本。

可复现消融（本地日志，不连接 W&B；只用 validation 选模型）：

```bash
python ablate_context.py --config configs/rdnp.yaml \
  --epochs 100 --seeds 42 43 --gpu 0
```

包含 overlap/heldout/disjoint、Mean Self-Attention、Y 放大、prior 辅助监督、全局/局部残差适配及任务增强的对照。每个模型保存最佳 mean checkpoint、训练曲线和 true/shuffle/mean-label/shift/global-offset 的固定 Target 对照。`diagnose_context.py` 同时支持两种均值结构，对新结构增加 adapter-off 和 global-only 通路干预。具体实测结果、训练预算和局限见 `outputs/rdnp_context_ablation/analysis.md`。

`configs/demo.yaml` 保留现有实验的 random/K=0 数据设置。`configs/rdnp.yaml` 用于 context-conditioned task-level 训练。研究新底物使用 `dataset: buchwald_hartwig_ahneman`（或 `suzuki_miyaura_perera`）、`split_method: substrate`。修改划分后训练会自动选择/更新缓存。random 划分评估全局任务内预测，验证新任务泛化使用 task-level 划分。显式的 `context_percentages: [0]` 始终对应 K=0，`min_context` 仅作用于非零百分比。

分阶段训练先 mean 再 residual，两个阶段共用同一数据缓存。以下以 Ahneman/substrate 为例：

```bash
python train.py --config configs/rdnp.yaml --stage mean --max-epochs 200 --no-wandb
python train.py --config configs/rdnp.yaml --stage residual --max-epochs 500 \
  --init-checkpoint checkpoints/buchwald_hartwig_ahneman/substrate/mean/best.ckpt --no-wandb
python evaluate.py --config checkpoints/buchwald_hartwig_ahneman/substrate/residual/config.yaml
```

`mean` 阶段只训练 Condition Encoder、Context Encoder 和 Mean Predictor；`residual` 阶段冻结这三个模块并关闭其中的 dropout，只训练 Denoiser；`joint` 同时训练，diffusion 不会通过残差目标或均值条件反传至 Mean Predictor。共享的 Condition/Context Encoder 在 joint 阶段仍接收 diffusion 条件分支的梯度。每个阶段使用独立优化器和独立的 best/last checkpoint，`--init-checkpoint` 只初始化权重，不恢复上阶段的优化器；要求相同模型结构、数据编码、yield scaling 和 diffusion schedule。

初始化时若 `prediction_type` 或 `residual_scale` 改变，会保留 Condition/Context/Mean 模块并重新初始化整个 Denoiser，避免相同形状的权重被错误解释。新增配置启用 v；旧 checkpoint 缺少该字段时仍按 epsilon 加载。

`training.validation_samples > 0` 时，每个 epoch 额外在 validation task 的 held-out targets 上采样，记录 `val/sample_mse`、`val/sample_mae`、`val/base_mae` 及撞边界比例，使用固定 context 和 RNG，并恢复训练 RNG。`checkpoint_monitor: auto` 在 mean 阶段监控 `val/mean_loss`，在启用采样的 diffusion 阶段监控 `val/sample_mse`；未启用采样时仍监控 `val/loss`。`validation_sampling_steps` 应与正式采样保持一致，避免 noise MSE 下降掩盖生成发散。

也可直接联合训练：

```bash
python train.py --config configs/rdnp.yaml --stage joint --no-wandb
python evaluate.py --config checkpoints/buchwald_hartwig_ahneman/substrate/joint/config.yaml
```

旧的直接产率扩散 checkpoint 无法作为完整 R-DNP checkpoint 加载，需重新训练。下面历史结果也不代表 R-DNP 的性能。

## 文件结构

```text
NDP/
├── configs/demo.yaml
├── src/
│   ├── data.py
│   ├── rxnfp_features.py
│   ├── model.py
│   ├── diffusion.py
│   ├── attention.py
│   ├── metrics.py
│   ├── bootstrap.py
│   └── utils.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Conda `test` 环境

推荐 Python 3.10。当前 `test` 环境所需核心包如下：

```bash
conda activate test
conda install -c conda-forge \
  pandas numpy scikit-learn rdkit openpyxl pyyaml matplotlib -y
pip install torch pytorch-lightning tensorboard transformers==4.25.1

# rxnfp 0.1.0 的旧依赖声明在新 pip 上有时会因 `sklearn` 包名失败；
# 上面已安装真正的 scikit-learn，因此可安全跳过其旧依赖解析。
pip install rxnfp==0.1.0 --no-deps
```

也可以在新环境中安装：

```bash
conda create -n ndp-hte python=3.10 -y
conda activate ndp-hte
conda install -c conda-forge rdkit -y
pip install -r requirements.txt
```

若使用 GPU，请根据机器 CUDA 版本从 PyTorch 官方源安装对应的 torch wheel。

## 运行

所有命令从项目目录执行：

```bash
cd /home/hongyuyang_cluster/project/NDP
```

1. 直接训练，自动准备数据：

首次使用 W&B 时先登录：

```bash
wandb login
```

```bash
python train.py --config configs/demo.yaml --gpu 0 --max-epochs 500
```

W&B 默认开启，会记录 train/validation loss、learning rate 和 YAML 超参数；本地 CSV 日志仍会同时保留。W&B 的 project、entity、run name、tags 以及 checkpoint artifact 上传策略均可在 `logging.wandb` 中配置。

无网络时可记录为本地 W&B run，之后再使用 `wandb sync` 上传：

```bash
python train.py --config configs/demo.yaml --wandb-mode offline
```

如需完全关闭 W&B：

```bash
python train.py --config configs/demo.yaml --no-wandb
```

也可通过 `--wandb-name my-run` 为当前 run 指定名称。

默认 `training.cuda_visible_devices: "0"` 会在导入 PyTorch 前只暴露物理 GPU 0，规避共享节点上某张 GPU 不可访问导致的 CUDA lazy-initialization 错误。选择其他卡或强制 CPU：

```bash
python train.py --config configs/demo.yaml --gpu 3
python train.py --config configs/demo.yaml --cpu
```

命令行 `--gpu`/`--cpu` 优先级最高；已有的调度器 `CUDA_VISIBLE_DEVICES` 环境变量优先于 YAML 默认值，因此不会覆盖 Slurm 分配。

先检查一轮前向/反向和 validation loop：

```bash
python train.py --config configs/demo.yaml --fast-dev-run
```

训练使用 AdamW；学习率、最大 epoch 和 validation 周期由 YAML/CLI 控制，保存 best/last checkpoints。当前没有启用 early stopping。

正常训练无需预处理命令。需要强制重新计算 RXNFP 时才加 `--rebuild-data`：

```bash
python train.py --config configs/rdnp_context.yaml --stage joint --gpu 0 --rebuild-data
```

仍保留可选的数据检查入口，使用相同的自动缓存逻辑：

```bash
python -m src.data --config configs/rdnp_context.yaml
python -m src.rxnfp_features --config configs/rdnp_context.yaml
```

两个入口默认复用有效缓存；`--overwrite` 强制重算向量。`src.data --require-embeddings` 仅保留命令兼容。`rxnfp.force_cpu` 控制首次/缺失向量的计算设备。

2. 用训练保存的配置评估：

```bash
python evaluate.py --config checkpoints/suzuki_miyaura_perera/substrate/joint/config.yaml
```

task-level checkpoint 执行 unseen-task few-shot evaluation；random checkpoint 在 test split 的 Global Task 内按 `evaluation.context_percentages` 和 `evaluation.repeats` 抽取已观测 context，预测其余行。默认不更新模型参数。两种划分均可用 `--finetune` 在 context 上启用 adaptation：

训练保存的 `config.yaml` 包含实际权重路径；版本化的 `best-v1.yaml` 等配置也可直接用于评估。模型结构从 checkpoint 恢复，评估结果默认位于 `outputs/<dataset>/<split_method>/evaluation/<实际 stage>/`。`--checkpoint`、`--checkpoint-dir`、`--output-dir` 仍支持显式指定文件/目录；旧权重无需搬迁。

```bash
python evaluate.py \
  --config checkpoints/suzuki_miyaura_perera/substrate/joint/config.yaml \
  --output-dir outputs/suzuki_miyaura_perera/substrate/evaluation/joint_finetune \
  --finetune \
  --finetune-steps 100 \
  --finetune-lr 1e-3
```

`--finetune` 仅作为可选对照实验保留。它对每个 `task × context repeat × context percentage` 独立优化 `mean_predictor.output`，仅用 context yields；随后以适配后的 mu 为条件，重新运行完整残差扩散，并由同一组最终产率样本计算所有指标。采样完成后恢复 output 权重及 requires_grad 状态，不会污染其他任务。这里不再做采样均值重定位。

CLI 参数：

- `--finetune`：启用可选 mean output head 的 test-time adaptation；
- `--finetune-steps`：梯度更新次数，默认 100；
- `--finetune-lr`：Adam 学习率，默认 `1e-3`。

`context=0%` 时跳过 adaptation。默认不传 `--finetune`，直接由 context 计算基础均值、采样残差并相加，MAE、RMSE、R²、std、分位数、NLL 和 coverage 全部来自这同一组最终产率样本。可选 `finetune_steps` 和 `finetune_lr` 应只在 validation split 上选择。

评估支持相同的 `--gpu 3` 或 `--cpu` 选项，并默认使用 `evaluation.cuda_visible_devices: "0"`。

快速采样链路检查可覆盖样本数和采样步数：

```bash
python evaluate.py \
  --config checkpoints/suzuki_miyaura_perera/substrate/joint/config.yaml \
  --output-dir outputs/suzuki_miyaura_perera/substrate/evaluation/smoke \
  --num-samples 2 \
  --sampling-steps 5
```

## Evaluation outputs

task-level 输出包含：

- `contexts.csv`：每个 test task/context percentage 实际暴露给模型的 observation；
- `predictions.csv`：每个 context repeat 中各 target condition 的 true、prediction mean/std 和 empirical interval，保留 `context_repeat`；
- 额外的 `base_prediction_mean`、`base_mae/base_rmse/base_r2` 用于对照同一 context 下的 Mean Predictor；`sample_boundary_fraction` 记录最终样本落在 0/1 边界的比例，主指标仍全部使用完整生成分布；
- `evaluation_metadata.json`：实际 checkpoint 的绝对路径、SHA256、训练阶段、prediction type、residual scale、配置及采样设置，便于追溯结果来源；
- `metrics_by_task_context.csv`：task/context-percentage/repeat 级 MAE、RMSE、R²、Gaussian plug-in NLL、coverage、interval width，以及 reaction-feasibility AUC-ROC、accuracy、precision、recall 和 F1；
- `metrics_summary.csv`：按 test task 和 context percentage 汇总所有 repeat 的预测记录；Reaxys 按 context percentage 汇总全部 test tasks。每个 repeat 的均值、标准差与分位数保持配套，不跨 context 直接平均 std/quantile；`target_points` 为总评估记录数，同一 condition 可在多个 repeat 中出现；
- `predicted_vs_true.png`；
- `feasibility_roc_auc.png`：以 `evaluation.feasibility_yield_threshold` 为可行反应阈值，按 task 和 context percentage 分面的 ROC 曲线及分类指标；
- `context_size_vs_error.png`；
- `example_task_landscape.png`；
- `uncertainty_vs_context_size.png`。

`reaxys_multicondi_yield` 的 task-level 评估采用 pooled 模式：预测仍覆盖每个测试 task，逐点结果和逐 task 指标仍分别写入 `predictions.csv` 与 `metrics_by_task_context.csv`，但绘图和 `metrics_summary.csv` 会合并全部测试 task。`predicted_vs_true.png` 的每个 context 面板使用所有 task 的预测点，不再创建数千行 task 子图，也不生成单独的 `example_task_landscape.png`。

random 使用相同的输出格式，task 标记为 `Global Task`；`contexts.csv` 记录实际使用的 context，`metrics_summary.csv` 按 context percentage 汇总，支持比较不同少样本数量下的预测效果。

这里的 NLL 使用采样均值/方差形成的 Gaussian plug-in approximation，并设置 variance floor；coverage 使用采样的 empirical quantiles。它们适合 baseline 诊断，但不能替代严格 likelihood evaluation。

## 旧 NDP 固定 split 的历史结果（非 R-DNP）

`checkpoints/improved_v2/best.ckpt` 在 5 个独立、嵌套的 context repeats 上得到以下 task-disjoint 汇总；`context_mean_shrinkage=0` 是两个 validation tasks 选择的值：

| K | MAE | RMSE | R² | coverage | predictive std |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.1252 | 0.1674 | 0.6385 | 0.9116 | 0.1510 |
| 10 | 0.1248 | 0.1672 | 0.6390 | 0.9112 | 0.1493 |
| 20 | 0.1252 | 0.1675 | 0.6380 | 0.9096 | 0.1476 |
| 40 | 0.1250 | 0.1673 | 0.6394 | 0.8994 | 0.1440 |

结果保存在 `outputs/improved_v2_strict/`。较容易的 I/trifluoroborate test task 达到约 0.08 MAE；Br/boronic-acid task 约 0.17 MAE，所以总体尚未达到 0.08。只有 11 个 train substrate tasks 时，不应把总体 MAE <0.08 当作可由单次超参调整保证的结果。

这些 test yields 从未进入梯度更新或 checkpoint selection，因而没有行级/task 级训练泄漏；但本轮架构修复是在查看旧 test 指标后完成的，所以这里应视为 development benchmark，而不是论文级 untouched-test 结论。正式报告前应冻结当前代码/超参，换一个新 task split 完整重训并只评估一次。

PyTorch 的 `enable_nested_tensor ... norm_first was True` 是 pre-norm Transformer 未走 nested-tensor fast path 的性能提示，不是数值错误，也不会解释原先的低 R²；当前每个 task 都是无 padding 的固定 set，保留 pre-norm 更利于训练稳定。

## 关键实验解释

在 task-level 模式中，test task IDs 在 embedding 预计算时会有 RXNFP（reaction structure 是可用输入），但它们的任何 yield 都不会进入训练。评估按 test task 样本数的 0%/2.5%/5%/10%/20% 选取 context yields，并预测其余 conditions。这正是要验证的“unseen task + few-shot function recovery”。random 则在同一个 Global Task 的 test 行中进行相同的 context/target 抽样，测试全局任务内的少样本预测；train/val/test 行划分仍保持原有隔离规则。

15 个 tasks 的统计规模很小，2-task test split 的方差会较大。正式结论建议更换多个固定 split seeds 分别训练并汇总，但每个 run 内仍必须严格 task-disjoint；不要把多个 split 的 test tasks 泄漏到同一个模型的训练中。

## 后续扩展

保持当前数据接口后，可逐步扩展：

```text
DDPM baseline
  → improved equivariant attention Neural Diffusion Process
  → Conditional Flow Matching
  → richer Set-conditioned Diffusion
  → uncertainty-aware active experiment selection
```

当前版本刻意不加入 GNN、reaction Transformer finetuning、flow matching 或 active learning，以先验证最核心的 unseen-task few-shot landscape recovery。
