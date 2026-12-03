# AlignReact：Buchwald–Hartwig 产率 benchmark

已接入统一入口 `python -m benchmark.yield_prediction_benchmark --model alignreact`。
采用官方支持的 **预训练条件 GIN + independent condition adapters** 版本。
每个新划分随机初始化反应主网络，加载官方分子 masking 预训练条件编码器，
随后全参数训练。无需重新做分子预训练，也不复用官方 BH 微调权重。

- [论文](https://doi.org/10.1186/s13321-026-01201-w)
- [官方代码](https://github.com/zengkaipeng/AlignReact-Release)，固定 revision
  `0c6dc17615c42836cc779687b3400d6be73e0e9b`。
- 条件预训练权重来自该 revision 的 `condition_config/masking.pth`（约 7.1 MiB）；
  SHA256 `77dd7f4eeeb16200be1d001411972d0edb04bd406023ca8ab4eaa18f772aa9e4`。
  所有 54 个条件 GIN 参数/缓冲张量完整加载；只忽略最后一层 BN 被官方实现替换为
  LayerNorm 后不用的 `running_mean/running_var/num_batches_tracked`。
- 官方另有从头训练条件 GAT 的配置和
  [各原始划分的 BH 微调权重](https://drive.google.com/drive/folders/1OwBjdyKmtq660md7-OqpkDhSMqQ4Pm5M?usp=sharing)。
  本接口固定为上述预训练 GIN 版本，便于明确初始化来源。

## 准备与运行

在 NDP 根目录、已有 benchmark Python 环境中执行。当前 `test` 环境已验证
PyTorch 2.8.0+cu128、PyG 2.7.0；原仓库使用 PyTorch 2.2.2 / PyG 2.5.2。
如缺少 PyG，先安装本模型的额外依赖：

```bash
python -m pip install -r benchmark/models/alignreact/requirements.txt
python -m benchmark.models.alignreact.yield_prediction prepare
```

准备命令会下载固定版本源码、条件预训练权重、BH 原始工作簿，生成不含标签的图缓存及
6 个比例 JSON。现有目录已完成准备，正式训练可以直接执行：

```bash
cd /home/hongyuyang_cluster/project/NDP
python -m benchmark.yield_prediction_benchmark \
  --model alignreact --mode train-eval \
  --checkpoint benchmark/models/alignreact/pretrained/condition_gin \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --epochs 200 --train-batch-size 128 --batch-size 128 --learning-rate 5e-4 \
  --checkpoint-dir benchmark/models/alignreact/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/alignreact/random_splits
```

此命令顺序执行全部 30 次独立训练和测试。只运行 70/30 的 5 次时，把通配符替换为
`split_70_30_random_5.json`；只运行其中一次再添加 `--runs 70_30_Random1`。
`--gpu` 指物理 GPU 编号，入口在导入 PyTorch 前配置可见设备；也支持 `--cpu`。
已存在且非空的训练输出目录会报错，防止覆盖；训练后的权重直接使用 evaluate 模式：

```bash
python -m benchmark.yield_prediction_benchmark \
  --model alignreact --mode evaluate \
  --checkpoint 'benchmark/models/alignreact/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --output-dir outputs/benchmark/yield_prediction/alignreact/random_splits_reload
```

默认参数已经是上述 200 轮、训练/推理 batch 128、Adam 学习率 5e-4，可以省略。
不需要 `benchmark.json` 作为任务输入；各训练权重旁的同名文件用于记录实际训练参数和
划分标识，evaluate 会检查该权重确实对应当前划分。

## 模型和输入

运行代码保留官方图编码、条件适配、原子对应融合和池化运算，仅修改 namespace imports。
OGB 1.3.6 的两个原子/键特征及 embedding 模块随许可证一并保存，避免引入完整 OGB
数据集依赖。PyG 使用其原生 PyTorch scatter 后端，无需单独安装 torch-scatter。

1. 原子映射使用官方 BH 反应模板及 `generate_rxn_infos`，不需要 RXNMapper 权重。
   共 15 种底物反应骨架；反应物保留原子按产物映射顺序重排，离去原子放在后面。
2. 主网络为 3 层、128 维、8 头 AlignReact GAT。每层分别做图内消息传递、
   反应物/产物对应原子融合、条件交叉注意力，前两层更新边特征。
3. 条件 GIN 为 5 层、300 维；ligand/base/additive/catalyst 顺序和官方 collator 一致。
   条件适配默认只作用于反应物图。配体等条件保留工作簿原始 SMILES，固定 Pd 催化剂
   使用官方带形式电荷的写法。统一反应文本的旧版 `~` 金属表示只用于输入身份匹配。
4. 8 个池化头中 4 个聚焦反应中心及离去基团，另 4 个做全局池化。
   两维输出使用 `KL([yield,100-yield]/100 || softmax(logits))`，`reduction=batchmean`；
   最终预测为 `softmax(logits)[:,0] * 100`，单位为百分比。

缓存只保存 60 个分子/对齐图的离散输入特征，不含产率、学习后的 embedding 或模型输出。
每条样本仍独立送入条件 GIN，保留官方训练时条件分子的重复次数、BatchNorm 和 dropout
语义。训练不跨样本去重条件 GIN 的前向计算。
接口当前限定为已准备的 BH 分子组合；其他数据集需要相应的原子映射及图输入准备。

## 划分和训练协议

使用 `FullCV_01` 的全部 3955 行。六个 JSON 分别包含 5 次随机划分，种子 42–46，
与 YieldBERT、UA-GNN、T5Chem、ReaMVP、HiCLR 的行索引和身份校验完全相同。
同次重复在各比例复用同一行排列，因此小训练集是大训练集的子集。

| 训练/测试比例 | 训练行数 | 测试行数 | JSON |
| --- | ---: | ---: | --- |
| 70/30 | 2768 | 1187 | `split_70_30_random_5.json` |
| 50/50 | 1977 | 1978 | `split_50_50_random_5.json` |
| 30/70 | 1186 | 2769 | `split_30_70_random_5.json` |
| 20/80 | 791 | 3164 | `split_20_80_random_5.json` |
| 10/90 | 395 | 3560 | `split_10_90_random_5.json` |
| 5/95 | 197 | 3758 | `split_05_95_random_5.json` |

官方预处理会从训练部分再抽 10% 验证集，训练脚本按验证指标选择 checkpoint。
这里遵循本项目所有模型的统一协议：使用 JSON 的完整训练部分，固定训练 200 轮，
评估最后一轮；无验证集、不使用测试标签进行训练或选轮。因此是新随机划分 benchmark，
不宣称严格复现论文原始划分结果。

默认训练种子按本项目统一为 42（官方脚本默认 2025），Adam betas=(0.9,0.999)、
eps=1e-8、weight_decay=0，dropout=0.1，
不裁剪梯度、不 warmup、无学习率衰减。官方 ExponentialLR 默认 gamma=1，等价于常数学习率。
使用 FP32，关闭 TF32。最终保存完整模型及图输入资产，可将 checkpoint 目录整体搬移后重载。

## 目录和输出

- `source/`：可运行的官方必要模块、OGB 模块及许可证；`upstream/` 保留未修改源码对照。
- `pretrained/condition_gin/`：条件预训练权重、初始化 config、输入参考、图缓存。
- `benchmark/data/Buchwald-Hartwig_Ahneman/`：所有模型共享的原始工作簿、冻结 SMILES 参考与 6 个索引 JSON；没有各次划分文件夹。
- `provenance.json`：官方版本、下载地址、SHA256、输入统计及适配说明。
- `checkpoints/random_splits/<run>/`：正式训练的完整模型和划分元数据。
- `outputs/benchmark/yield_prediction/alignreact/random_splits/`：每次划分的
  `predictions.csv`、`metrics.json`、`metadata.json`；总表 `metrics.csv` 和按比例的
  `metrics_summary.csv`（5 次 R2/MAE/RMSE 均值及总体标准差）。MAE/RMSE 单位为百分点。

新增测试：`tests/test_alignreact_benchmark.py`。完整默认参数单划分验证保存于
`checkpoints/verification/` 和 `outputs/benchmark/yield_prediction/alignreact/verification/`，
与正式 30 次运行目录分开；验证结果以该目录的实际 JSON 为准。

已完成 `70_30_Random1` 的默认 200 轮验证：R2=0.904704、MAE=5.878700、
RMSE=8.284850。训练末段 KL loss 从约 0.0024 上升到第 200 轮的 0.0160；
仍按预定规则评估最后一轮，没有利用测试指标重新选轮或调整超参数。
保存后重载的 GPU 预测最大绝对差异为 0.0000153 个百分点，符合 FP32 scatter
舍入误差范围；CPU 小模型重载测试要求逐值完全相同。

本次 benchmark 回归检查共 50 项全部通过（0 失败、0 跳过），包含新增的 8 项
AlignReact 检查。ReaMVP / UA-GNN 的官方 DGL 对照使用临时验证依赖；正式运行
AlignReact 无需 DGL。检查结果保存在上述验证目录的 `tests.json`。
