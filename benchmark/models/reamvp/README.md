# ReaMVP：Buchwald–Hartwig 产率 benchmark

使用官方二阶段预训练的完整 `rnn_geo` 模型：SMILES 序列编码器、SchNet、
分子序列编码器及已预训练的产率回归头。每次新划分都重新加载同一预训练检查点，
微调全部分支，并在独立测试集输出 R² / MAE / RMSE。

来源：[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10895839/)、
[官方仓库](https://github.com/Meteor-han/ReaMVP)，固定版本
`35db27af76f313f8a3aabf05d84cb528689262e3`，MIT 许可。
权重来自仓库的
`checkpoint/rnn_geo/stage2_256_0.001_cos_mse_1.0_1.0_1_best.pt`，
是先自监督、再在 USPTO/CJHIF 产率数据上监督预训练的模型。
没有使用已在 BH 上微调的权重。

## 准备与运行

在项目根目录，使用现有 `test` conda 环境：

```bash
python -m benchmark.models.reamvp.yield_prediction prepare
```

该命令下载固定版本源码、许可、预训练权重、词表、BH 数据和原始构象缓存，
提取无标签的分子图数据，并生成六个划分 JSON。
准备、训练及预测均无需安装 DGL、ASE，也不需要重新生成三维构象。
依赖与现有 benchmark 相同，RNN 初始化另外使用已由 scikit-learn 依赖安装的 SciPy。

全部 30 次划分：

```bash
python -m benchmark.yield_prediction_benchmark \
  --model reamvp --mode train-eval \
  --checkpoint benchmark/models/reamvp/pretrained/rnn_geo \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --checkpoint-dir benchmark/models/reamvp/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/reamvp/random_splits
```

单比例将通配符换成 `split_70_30_random_5.json`，可再加
`--runs 70_30_Random1` 只运行一折。`--gpu` 可换其他卡，或改为 `--cpu`。
支持通用的 `--epochs`、`--learning-rate`、`--train-batch-size`、`--batch-size`、`--seed`。

训练后重新评估：

```bash
python -m benchmark.yield_prediction_benchmark \
  --model reamvp --mode evaluate \
  --checkpoint 'benchmark/models/reamvp/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --output-dir outputs/benchmark/yield_prediction/reamvp/reevaluated
```

## 数据与实现

- 使用固定工作簿 `FullCV_01` 的完整 3955 行。70/30、50/50、30/70、20/80、10/90、
  5/95 各一个 `split_<比例>_random_5.json`，每个文件包含种子 42–46 的 5 次划分。
  训练样本数依次为 2768、1977、1186、791、395、197。
  所有行索引及划分 identity 与 YieldBERT、UA-GNN、T5Chem 相同。
- 通用输入仍是六个反应物／条件组分加 `>>product`。模型内部按官方顺序分成
  `aryl.amine`、`precatalyst.ligand.base.additive`、`product`，使用
  `BOS + 反应物 + SEP + 条件 + SEP + 产物 + EOS` 编码；最长 512 token。
  全部 3955 条 token ID 已与官方缓存逐条核对，最长 299，无截断。
- 保留官方 142 项词表和 tokenizer，包括旧 tokenizer 的元素拆分规则与 UNK 行为。
  官方词表不包含金属键 `~`，BH 每条反应中的该 token 均映射为 UNK。
  原始 collator 的 padding 值为 **0**，虽然词表的 `PAD` ID 为 **4**；
  SMILES RNN 通过真实长度进行 pack，本实现保持相同规则。
- 从官方 `BH_index_dgl_dict.pt` 提取 51 个分子的原始坐标、133 维原子特征、半径图边
  和自环。写入的 `molecule_graphs.npz` 不包含产率标签或划分信息。
  提取器只读取固定格式 pickle 中的 Python 状态和张量，不创建 DGL 图对象。
- 序列和分子级 RNN 使用未经修改的官方 `source/rnn.py`。
  **公开权重实际为双向 LSTM**，可由 `weight_ih_l0` 的四门维度确认；
  尽管论文实验描述写的是 GRU，本实现按实际发布的源码／权重结构加载。
- SchNet 使用等价原生 PyTorch 实现，保留 DGL GraphConv 的双侧度归一化、
  向量边权、平均池化、全部参数名称及共享参数关系。
  同批重复分子只进行一次图编码，再按原始顺序和重复次数送入分子级 LSTM；
  训练中每个 optimizer step 都重新计算图表示，不冻结图网络。
  推理可缓存分子的 SchNet 表示。
- 二阶段预训练的四组参数均完整加载，包括 `predictor_state_dict`，不随机重建回归头。
  下游检查点同时保存词表、无标签分子图缓存、配置和 split identity，可独立重载。

## 固定 benchmark 训练设置

| 参数 | 默认值 |
|---|---|
| epochs / train batch / prediction batch | 50 / 128 / 128 |
| 学习率 / 优化器 | 1e-3 / PyTorch Adam，默认 betas、epsilon=1e-8 |
| weight decay / 梯度裁剪 | 0 / 不裁剪 |
| 学习率调度 | MultiStepLR，milestone=100、gamma=0.3，每轮末更新 |
| 序列／分子 RNN dropout | 0.3 |
| 回归头 | 两层 MLP，dropout=0.1，无 BatchNorm |
| 标签 | 百分数除以 100，MSE，不做额外均值／方差归一化 |
| 训练精度／默认模型种子 | FP32 / 42 |

这些固定参数取自官方 fine-tuning 命令示例，应用于本项目的新随机划分。
官方没有为这 30 次新划分提供专门的最优参数；本实现没有进行基于测试集的调参。
原脚本按每轮测试损失选择最佳模型，本 benchmark 固定使用最后一轮，
训练函数只接收当前划分的训练行，测试标签不参与训练或选模。
这与论文的超参数搜索／最佳轮次报告方式有所区别。

模型输出先乘以 100 转回百分点；统一入口默认将预测裁剪到 [0,100]，
同时保留未裁剪值。逐次结果保存在 `<输出目录>/<run>/`，
`metrics.csv` 汇总每次 R²/MAE/RMSE，`metrics_summary.csv` 按比例汇总均值与总体标准差。
MAE/RMSE 的单位为百分点。

## 资源与验证

- `source/`：固定版本代码、许可及派生的轻量 tokenizer。
- `pretrained/upstream_stage2_rnn_geo.pt`：官方原始预训练检查点。
- `pretrained/rnn_geo/`：保留全部模型张量、去除 optimizer 状态后的统一加载目录。
- `benchmark/data/Buchwald-Hartwig_Ahneman/`：所有模型共享的原始工作簿、冻结 SMILES 参考和六个划分 JSON；官方图归档与无标签图缓存放在其中的 `reamvp/` 子目录。
- `provenance.json`：下载来源、版本、SHA256、数据与 token 对齐检查。

```bash
python -m unittest discover -s tests -p 'test_reamvp_benchmark.py' -v
```

测试覆盖完整参数加载、多划分实际训练／重评估、输入 token 与 padding、
分数／百分点转换、模型保存重载和 30 次索引一致性。
两个可选的参考测试需要 DGL 1.1.3，仅用于核对全部官方图数据及原版模型的输出与参数梯度；
benchmark 本身不依赖 DGL。

本次运行全部 35 项 benchmark 回归测试通过，无失败或跳过；记录保存在
`outputs/validation/reamvp_benchmark_tests.json`。

已使用官方二阶段预训练权重，实际完成 `70_30_Random1` 的默认 50 轮训练与测试：

| 训练数 / 测试数 | R² | MAE（百分点） | RMSE（百分点） |
|---|---|---|---|
| 2768 / 1187 | 0.93858985 | 4.43707442 | 6.65070379 |

结果保存在 `outputs/benchmark/yield_prediction/reamvp/verification/`，
权重保存在 `benchmark/models/reamvp/checkpoints/verification/70_30_Random1/`。
通过通用 `--mode evaluate` 重载后的逐样本预测与首次评估完全一致。
这是一折实现验证，其余 29 折尚未运行；正式命令使用独立的 `random_splits` 目录。
