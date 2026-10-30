# Multi-dataset HTE Neural Diffusion Process baseline

这是一个 PyTorch / PyTorch Lightning 的 Neural Diffusion Process（NDP）baseline。task-level 划分用于对训练中从未出现过的 substrate pair 或 reagent task，仅给 K 条 context reactions 后，联合生成其余 condition space 的完整 yield function；`random` 划分则将所有数据视为一个 Global Task，按行划分后在各 split 内进行 context-conditioned few-shot prediction。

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

其他可选标签为 `buchwald_hartwig_rinehart`、`deoxyfluorination_nielsen`、`suzuki_miyaura_perera` 和 `reaxys_multicondi_yield`。Ahneman 的 task-level 方法还支持 `ligand` 和 `base`；所有数据集都支持 `random`。非默认划分方法会使用独立的 `data/<dataset>/<split_method>/`、`checkpoints/<dataset>/<split_method>/` 和 `outputs/<dataset>/<split_method>/`，也可在 YAML 中用 `paths:` 显式覆盖默认值。旧配置中的 `task_axis` 仍可读取，但新配置应使用 `split_method`。

`split_ratios` 顺序为 train/val/test。正常情况下三者是不重叠且和为 1 的划分；当 val 比例为 0 时，先按 train/test 比例完成划分，再从 train 中固定随机抽取 10% 作为重叠的 validation，train 本身保持不变。因此 `[0.7, 0.0, 0.3]` 会得到名义比例 `[0.7, 0.07, 0.3]`，三者相加为 107% 是预期行为。`random` 方法按 reaction row 抽取；task-level 方法按完整 task 抽取，避免拆散 task。

Perera 原始 Excel 含 substrate 标签和 ligand/base/solvent/yield；processed TSV 含完整 reaction SMILES、归一化 yield 和原 Excel 的零基行号。加载器会自动按数据集注册的列 aliases 识别并把两者一对一合并。当前两张表没有 temperature/time，因此连续 condition 向量长度为 0；以后表中出现对应字段时会自动启用，并只用 train tasks 拟合 standardization statistics。

偶联数据的 reaction core 严格构造成：

```text
electrophile_smiles.nucleophile_smiles>>product_smiles
```

底物任务使用偶联 reaction core 生成 task-level RXNFP；添加剂/配体/碱任务使用对应试剂 SMILES 的 identity reaction 生成 task-level RXNFP，从而让测试任务结构可用而 yield 不泄漏。每次运行预计算都会根据当前 `split_method`、`split_ratios` 和 seed 重新划分，并分别覆盖 `rxnfp_embeddings_train.pt`、`rxnfp_embeddings_val.pt`、`rxnfp_embeddings_test.pt`。三个文件自身保存划分成员及元数据，因此不再需要 `task_split.json`。同一次预计算还会从原始数据表直接截取对应行，保存为同目录下的 `train.csv`、`val.csv`、`test.csv`，方便人工核对；CSV 保留原始列并按原文件行序排列。训练和评估只读取 embedding 缓存，绝不会在 epoch 内调用 Transformer。

缺失 ligand/base 被显式编码为 `__NONE__`，不是丢行。yield 被转换并截断到 `[0,1]`。

## 模型

- `x = RXNFP + 当前任务轴下启用的 categorical condition embeddings + standardized continuous conditions`；普通 task 共享一个 RXNFP，Global Task 则为每行保留对应的 RXNFP。
- context token：`MLP([x_context, y_context])`，随后使用 4 层、无位置编码的 Transformer encoder，因此对 context 排列保持 equivariance，cross-attention 聚合对排列保持 invariant。
- target token：`MLP([x_target, noisy_y_target, diffusion_time_embedding])`。
- 所有 target conditions 先经过 4 层 self-attention，再以 target 为 query、context representations 为 key/value 做 cross-attention。
- 100-step cosine VP/DDPM forward process；`alpha_bar_T≈2.4e-7`，因此终点与采样所用的标准 Gaussian 一致。训练仍预测加入的 Gaussian noise。
- 同一 task 的整个 target yield vector 使用同一个 diffusion time 并联合 denoise；模型不是独立的逐点 diffusion regressor。
- yield 在 diffusion 内部从 `[0,1]` 中心化到 `[-1,1]`；reverse diffusion 把观测 context 作为 known points inpaint，并让它们留在 target self-attention set 内。
- 一个共享 context encoder 的 deterministic conditional-mean head 用监督 MSE 锚定预测均值，diffusion samples 围绕该 mean 提供 uncertainty。
- 采样支持完整 100 steps 或缩短的 stochastic DDIM/generalized DDPM schedule。`ddim_eta: 0.5` 保留随机性；多次函数采样给出 mean/std/empirical interval。
- `split_method: random` 时，train/val/test 各自包含一个 Global Task，使用相同的 task ID。context encoder、target self-attention 和 cross-attention 均参与训练与预测；context 和 target 只从当前 split 内抽取。

训练时先随机选 task batch，再从 `data.context_percentages` 选择 context 百分比。默认 target 包含整个 condition grid；可用 `include_context_in_target: false` 改为仅 denoise remaining points。`use_context: false` 会让训练和评估使用 K=0。所有划分方法统一使用 `data.task_batch_size`；random 的每个 split 只有一个任务，因此通常设为 1。已删除 `pointwise_mode` 和 `row_batch_size` 参数，旧配置中的这两个字段会被忽略。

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

1. 重新生成 RXNFP embedding、划分 CSV 并检查数据：

```bash
python -m src.data --config configs/demo.yaml
```

每次运行都会按照当前 `split_method`、`split_ratios`、seed 重新划分并覆盖三份
embedding cache 和 `train.csv`/`val.csv`/`test.csv`，随后重新加载缓存进行一致性检查。
旧命令中的 `--require-embeddings` 可以继续使用，但现在只是兼容参数：

```bash
python -m src.data --config configs/demo.yaml --require-embeddings
```

也可以单独运行 RXNFP 预计算入口，行为相同：

```bash
python -m src.rxnfp_features --config configs/demo.yaml
```

添加剂任务只需编码 22 条 task cores，因此 `rxnfp.force_cpu: true`；需要时可在 YAML 改为 `false`。该命令总是重新生成并覆盖三个 split cache；`--overwrite` 仅为兼容旧命令而保留，不再是必需参数。

2. 训练：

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

正式默认使用 AdamW、`lr=5e-4`、最多 500 epochs、early stopping 和 best/last checkpoints。

3. 评估：

```bash
python evaluate.py \
  --config configs/demo.yaml \
  --checkpoint checkpoints/buchwald_hartwig_ahneman/additive/best.ckpt
```

task-level checkpoint 执行 unseen-task few-shot evaluation；random checkpoint 在 test split 的 Global Task 内按 `evaluation.context_percentages` 和 `evaluation.repeats` 抽取已观测 context，预测其余行。默认不更新模型参数。两种划分均可用 `--finetune` 在 context 上启用 adaptation：

```bash
python evaluate.py \
  --config configs/demo.yaml \
  --checkpoint checkpoints/improved_v2/best.ckpt \
  --finetune \
  --finetune-steps 100 \
  --finetune-lr 1e-3
```

few-shot fine-tuning 对每个 `task × context repeat × context percentage` 独立执行：

1. 用 K 个已观测 `(x_context, y_context)` 生成 context representation；
2. 冻结 condition encoder、context encoder、attention blocks、diffusion denoiser 以及 mean head 的前置层；
3. 对 `context + target` conditions 联合计算一次固定 attention features，保证 context 拟合和 target 预测使用一致的 set representation；
4. 仅优化 `mean_predictor.output` 最后的 `Linear(128, 1)`，最小化 context yields 上的 MSE；
5. 用适配后的最后一层预测 target mean，再将 diffusion samples 整体平移到该 adapted mean；
6. 重新计算 mean/std/quantiles/NLL/coverage，然后恢复最后一层的 checkpoint 权重，避免不同 task、repeat 或 context percentage 之间相互污染。

用公式表示，最后一层的 test-time 目标为：

```text
W*, b* = argmin mean((W h_context + b - y_context)^2)
mu_target_adapted = W* h_target + b*
samples_adapted = clip(samples - mean(samples) + mu_target_adapted, 0, 1)
```

CLI 参数：

- `--finetune`：启用最后一层 test-time adaptation；
- `--finetune-steps`：梯度更新次数，默认 100；
- `--finetune-lr`：Adam 学习率，默认 `1e-3`。

`context=0%` 时没有可用于微调的 yield，因此自动跳过 adaptation，等价于普通 zero-shot 推理。该流程只调整确定性 mean predictor；diffusion denoiser 本身不微调，预测不确定性的形状仍来自原 diffusion samples。`finetune_steps` 和 `finetune_lr` 应只在 validation split 上选择，不应根据 test metrics 调参。

评估支持相同的 `--gpu 3` 或 `--cpu` 选项，并默认使用 `evaluation.cuda_visible_devices: "0"`。

快速采样链路检查可覆盖样本数和采样步数：

```bash
python evaluate.py \
  --config configs/demo.yaml \
  --checkpoint checkpoints/improved_v2/best.ckpt \
  --num-samples 2 \
  --sampling-steps 5
```

## Evaluation outputs

task-level 输出包含：

- `contexts.csv`：每个 test task/context percentage 实际暴露给模型的 observation；
- `predictions.csv`：其余每个 condition 的 true、prediction mean/std 和 empirical interval；
- `metrics_by_task_context.csv`：task/context-percentage/repeat 级 MAE、RMSE、R²、Gaussian plug-in NLL、coverage、interval width，以及 reaction-feasibility AUC-ROC、accuracy、precision、recall 和 F1；
- `metrics_summary.csv`：按 test task 和 context percentage 汇总跨 repeat 后的回归、不确定性和 reaction-feasibility 分类指标；Reaxys 因 task 数量很大，改为按 context percentage 汇总全部 test tasks；
- `predicted_vs_true.png`；
- `feasibility_roc_auc.png`：以 `evaluation.feasibility_yield_threshold` 为可行反应阈值，按 task 和 context percentage 分面的 ROC 曲线及分类指标；
- `context_size_vs_error.png`；
- `example_task_landscape.png`；
- `uncertainty_vs_context_size.png`。

`reaxys_multicondi_yield` 的 task-level 评估采用 pooled 模式：预测仍覆盖每个测试 task，逐点结果和逐 task 指标仍分别写入 `predictions.csv` 与 `metrics_by_task_context.csv`，但绘图和 `metrics_summary.csv` 会合并全部测试 task。`predicted_vs_true.png` 的每个 context 面板使用所有 task 的预测点，不再创建数千行 task 子图，也不生成单独的 `example_task_landscape.png`。

random 使用相同的输出格式，task 标记为 `Global Task`；`contexts.csv` 记录实际使用的 context，`metrics_summary.csv` 按 context percentage 汇总，支持比较不同少样本数量下的预测效果。

这里的 NLL 使用采样均值/方差形成的 Gaussian plug-in approximation，并设置 variance floor；coverage 使用采样的 empirical quantiles。它们适合 baseline 诊断，但不能替代严格 likelihood evaluation。

## 当前固定 split 的实测结果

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
