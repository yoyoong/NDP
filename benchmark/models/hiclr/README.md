# HiCLR：Buchwald–Hartwig 产率 benchmark

本项目接入的是经用户确认的 **`full_finetuning_conditions_in_smiles`** 版本：
完整加载官方 HiCLR 预训练的 Transformer 编码器和解码器，将反应物、添加剂、
配体、碱及溶剂合并为 SMILES，重新训练产率 MLP 并微调全部骨干参数。
**它与论文使用 ECFP 和 condition-adapter 的产率版本有区别，结果不应标为该版本的严格复现。**

来源：[论文](https://doi.org/10.1021/jacsau.5c00289)、
[官方代码](https://github.com/wujialu/HiCLR)，固定版本
`ff6d6e773f280cbb01bc34b886380ff9f0cae8bc`；
[官方数据和预训练权重](https://zenodo.org/records/11169946)。
官方公开代码存在 `YieldNet`、`test_yield`、`cond=`、`vocab_size_prompt` 等接口缺失或不一致，
没有发布可直接执行的论文 condition-adapter 流程。本实现调用公开的完整骨干和 MLP，
在单独适配器中实现当前 benchmark 的数据加载和训练流程。

## 运行

在项目根目录，使用现有 `test` conda 环境。已准备好资源时可以直接运行 benchmark。
如需重新下载和生成资源：

```bash
python -m benchmark.models.hiclr.yield_prediction prepare
```

全部六种比例、每种五次，共 30 次独立微调和测试：

```bash
python -m benchmark.yield_prediction_benchmark \
  --model hiclr --mode train-eval \
  --checkpoint benchmark/models/hiclr/pretrained/hiclr \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --checkpoint-dir benchmark/models/hiclr/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/hiclr/random_splits
```

只运行 70/30 的五次划分，将通配符替换为 `split_70_30_random_5.json`；
再加 `--runs 70_30_Random1` 可只运行其中一折。
`--gpu` 可换其他卡，或改用 `--cpu`。
支持统一的 `--epochs`、`--learning-rate`、`--train-batch-size`、`--batch-size`、`--seed`。

训练完成后重新评估：

```bash
python -m benchmark.yield_prediction_benchmark \
  --model hiclr --mode evaluate \
  --checkpoint 'benchmark/models/hiclr/checkpoints/random_splits/{run}' \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --output-dir outputs/benchmark/yield_prediction/hiclr/reevaluated
```

`metrics.csv` 记录每次 R² / MAE / RMSE，`metrics_summary.csv` 按比例记录均值和总体标准差。
MAE / RMSE 单位为百分点。逐次目录还保存预测 CSV、指标和包含明确模型版本的元数据。
默认将预测裁剪到 [0,100]，同时保留未裁剪预测。检查点保存 split identity，
重评估必须匹配相同划分。非空训练目录不会被覆盖。

## 数据和模型

- 使用与其他模型相同的 `FullCV_01` 完整 3955 行。70/30、50/50、30/70、20/80、
  10/90、5/95 各一个 JSON，包含种子 42–46 的五次划分。
  训练样本数依次为 2768、1977、1186、791、395、197。
  全部 30 次行索引及 identity 与 YieldBERT、UA-GNN、T5Chem、ReaMVP 一致。
- 官方 `data.zip` 中的 BH 数据顺序不同，按分子身份逐条对齐，核对全部标签，
  最大标签差为 0.000005 个百分点，来自官方 CSV 小数舍入。训练和评分仍使用共同工作簿的原始标签。
  官方输入的配体不含共同工作簿中的立体标记，因此身份匹配忽略立体标记，
  模型输入保留作者提供的表示；映射必须一对一，重复或不一致都会报错。
- 保留官方 BH 输入的固定 DMSO、省略固定 Pd 预催化剂。反应物和条件共同规范化、
  按 `(SMILES 长度, SMILES 字典序)` 排序后送入解码器。
  约 3 KB 的冻结分子输入参考只包含分子字符串，不包含产率或划分信息。
- 产品送入编码器：`<UNK> + product`；反应物与条件送入解码器：
  `<sos> + merged_precursors + <eos>`。使用官方 364 项共享词表、SMILES 正则分词器，
  padding ID 为 1，未知 token ID 为 0。
  对全部 3955 条输入，已核对与直接处理官方反应得到的 token ID 完全一致；
  产品最长 31 token，解码器输入最长 203 token，零未知 token、零截断。
- 使用官方 4 层编码器、4 层解码器，d_model=256、8 heads、FFN=2048。
  产品和前体表示是排除 padding 的 **sum pooling**，拼接成 512 维表示，
  回归 MLP 为 512→512→256→1，无 sigmoid。
- 完整加载公开检查点中 178 项模型张量，包括编码器、解码器、共享嵌入和生成头。
  丢弃预训练专用对比投影头、优化器和确定性 buffer；不使用 BH 微调权重初始化。
  预训练 step 为 98200。
- 模型计算使用官方源码，包括以样本标准差计算的自定义 LayerNorm、
  解码器 causal mask、`tgt[:-1]` 和 sum pooling。只调整 namespace imports 和确定性 mask 大小。
  官方 downstream 位置嵌入长度 512，预训练位置 buffer 长度 1000；前 512 项完全相同。
  5000×5000 的 mask 改为等价的 512×512 前缀，减少存储。
  新版源码增加的 prompt embedding 在公开权重中不存在，本版本不使用 prompt。
- 保留官方批处理的 `tgt[:-1]` 行为：同批较短序列的 EOS 会参与表示池化。
  因此预测批大小可能影响结果；复评时应保留原来的 `--batch-size`。
  默认训练和预测批大小均为 32。

## 固定训练协议

| 参数 | 默认值 |
|---|---|
| 训练轮数 | 200 |
| 训练 / 预测 batch size | 32 / 32 |
| MLP / 骨干学习率 | 1e-3 / 1e-4 |
| 优化器 | PyTorch Adam，默认 betas，epsilon=1e-8 |
| weight decay / 学习率调度 / 梯度裁剪 | 0 / 无 / 无 |
| Transformer 和 MLP dropout | 0，取官方参数默认值 |
| 嵌入层 dropout | 0.1，保留官方 Embedding 内部默认值 |
| 标签 / 损失 | 百分数除以 100 / MSE |
| 精度 / 模型种子 | FP32 / 42 |
| 选模 | 固定最后一轮，不使用测试标签选轮次 |

轮数、批大小及 dropout 取官方参数默认值，MLP 隐藏层和骨干的较小学习率取官方
full fine-tuning 示例。官方 MLP 也在输出层施加 dropout；本版本保留其语义，
默认 dropout=0。以上是新划分下的固定配置，没有基于测试集进行超参数搜索。
`--learning-rate` 控制 MLP 学习率，骨干始终为它的 0.1 倍。
训练函数只接收当前划分的训练行。

## 文件和依赖

- `source/upstream_models/`、`source/upstream_*.py`：固定版本原始参考源码。
- `source/transformer/`：调整导入路径及 mask 大小后的运行源码。
- `source/smiles.py`：从原始文件抽取的未改变语义的 canonicalizer 和 tokenizer。
- `pretrained/checkpoint.zip`：通过 Zenodo MD5 校验的原始权重归档。
- `pretrained/model_pretrain_best_mAP.pt`：官方原始预训练检查点。
- `pretrained/hiclr/`：统一加载目录，包含模型张量、词表、输入参考和配置。
- `benchmark/data/Buchwald-Hartwig_Ahneman/`：所有模型共享的工作簿、冻结 SMILES 参考和六个划分 JSON；官方原始输入 CSV 与通过 MD5 校验的 `data.zip` 放在其中的 `hiclr/` 子目录。
- `provenance.json`：下载链接、固定版本、SHA256、输入对齐和适配记录。

仅使用已有 PyTorch、NumPy、pandas、RDKit 和 openpyxl；无需安装旧版 OpenNMT、
lmdb 或 transformers 4.30.2。项目中不新增 `__init__.py` 或 `__main__.py`。
官方 GitHub 快照没有提供独立 LICENSE 文件；Zenodo 资源页面标注 CC BY 4.0，
来源及区别记录在 `source/NOTICE.md`。

测试命令：

```bash
python -m unittest discover -s tests -p 'test_hiclr_benchmark.py' -v
```

本次全部 42 项 benchmark 回归测试通过，无失败或跳过；包括 7 项 HiCLR 专项测试，
覆盖全部预训练张量及确定性 buffer、输入 token、causal attention、sum pooling、
实际微调与保存重载、统一入口多划分运行，以及全部 30 次划分与其他模型的一致性。
测试记录保存在 `outputs/validation/hiclr_benchmark_tests.json` 和同名 `.log`。

另已使用官方预训练初始化，实际完成 `70_30_Random1` 的默认 200 轮微调与测试：

| 训练数 / 测试数 | R² | MAE（百分点） | RMSE（百分点） |
|---|---|---|---|
| 2768 / 1187 | 0.94867396 | 4.11794586 | 6.08017941 |

权重保存在 `benchmark/models/hiclr/checkpoints/verification/70_30_Random1/`，
结果及验证记录保存在 `outputs/benchmark/yield_prediction/hiclr/verification/`。
通过统一 `--mode evaluate` 重载后，全部测试样本的未裁剪预测完全一致，最大绝对差为 0。
这是一折实现验证，其余 29 折尚未运行；正式命令使用独立的 `random_splits` 目录。
