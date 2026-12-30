# Direct / Joint Neural Diffusion Processes for reaction yields

本目录已改为直接产率扩散，并支持混合类型的条件—产率联合扩散。原始项目 /home/hongyuyang_cluster/project/NDP 保持不变。

## 目录与入口

```text
train.py                         训练命令行入口
src/
  general_yield_prediction.py     random / OOD 划分的不微调产率预测
  finetune_yield_prediction.py    不同已知样本量下的产率微调评估
  reaction_condition_recommendation.py  联合扩散的离线反应条件推荐评估
  scripts/run_yield_prediction.py    多比例随机划分的独立训练、评估及统计
  recommend.py                   条件生成与推荐入口
  features/                      RXNFP、DRFP、Morgan 和特征缓存
  models/                        模型、注意力、扩散及 Context 微调
  data/
    prepare_data.py              批量划分数据并生成三种特征的独立入口
    prepared.py                  读取已准备 CSV、特征及行对应关系
    dataset.py                   原始数据适配、任务构建与 DataModule
    uspto.py                     USPTO grams/subgrams 的分词 SMILES 和产率适配
  metrics/
    regression.py                R²、误差及不确定性指标
    reporting.py                 重复预测汇总和评估图片
  util/                          配置读写、随机种子、路径、文件命名和 CUDA 启动配置
  workflow.py                    配置/数据/模型加载、训练 epoch、验证和采样评估
benchmark/
  util.py                        通用数据、资源下载、模型分发和结果汇总
  yield_prediction_benchmark.py   统一产率 benchmark 任务入口
  models/<model>/
    yield_prediction.py          各外部模型的资源准备、训练及产率预测适配
    source/                      官方必要源码和许可证
    pretrained/                  预训练权重（如适用）
    checkpoints/                 各划分训练权重
  data/Buchwald-Hartwig_Ahneman/
    Dreher_and_Doyle_input_data.xlsx  所有模型共用的工作簿
    bh_smiles_reference.json     所有模型共用的反应参考
    split_*_random_5.json         六个比例各 5 次的公共划分索引
    <model>/                     模型专用预处理数据、图或构象缓存
```

原 runtime.py、training.py、evaluation.py 和 workflow.py 的公共流程已合并至 `src/workflow.py`；它同时服务训练和推理。根目录保留训练入口，评估入口按任务放在 `src/`，指标与绘图实现在 `src/metrics`。公共流程不导入命令行脚本，训练验证与独立评估共享采样协议及重复预测汇总。

`src/workflow.py` 不全是训练代码：`configuration`、`prepare`、`build_model`、`load_run` 负责公共配置、数据和模型准备；`train_epoch`、检查点路径、日志、进度条和早停服务训练；`evaluate_task`、`evaluate`、`run_yield_prediction`、`validation` 和设备搬移负责共享采样与评分。三个任务评估入口和 `src/recommend.py` 也依赖其中的函数。可以把训练专用函数移入 `train.py`，但整份合并会让评估和推荐反向依赖训练入口及其 CUDA 启动行为，因此保留公共模块更合适。

项目使用 Python 命名空间包，不创建 `__init__.py` 或 `__main__.py`；导入直接指向具体模块，例如 `src.data.dataset`、`src.models.model`。CUDA 启动设置先于 PyTorch 导入执行，后续目录约定记录在 `AGENTS.md`。

其他模型的代码和权重保存在 `benchmark/models/<model>/`，数据统一保存在 `benchmark/data/<反应类型>_<来源作者>/`。目前所有模型共用 `Buchwald-Hartwig_Ahneman` 的工作簿、反应参考与划分索引；模型专用缓存放在该数据集目录的模型子目录中。后续数据集沿用同一命名格式，例如 `Suzuki-Miyaura_Perera`。YieldBERT BH 使用 70/30、50/50、30/70、20/80、10/90、5/95 六种比例，每种 5 次随机划分。准备及 benchmark 命令如下（使用 `test` conda 环境；`--gpu` 可换为 `--cpu`）：

```bash
python -m benchmark.models.yieldbert.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model yieldbert --mode train-eval \
  --checkpoint benchmark/models/yieldbert/pretrained/bert_pretrained \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --epochs 10 --train-batch-size 16 --batch-size 32 --gpu 6 \
  --output-dir outputs/benchmark/yield_prediction/yieldbert/random_splits
```

Benchmark 的通用逻辑保留在 `benchmark/util.py`，统一任务入口为 `benchmark/yield_prediction_benchmark.py`。每个模型的资源准备、训练和预测适配集中在 `benchmark/models/<model>/yield_prediction.py`，任务入口通过统一的 `train_predictor(...)` / `create_predictor(...)` 接口调用模型。新增模型只需实现对应模块并在 `util.MODEL_MODULES` 注册。

UA-GNN 使用同一任务入口和相同的 BH 随机划分索引，从头训练，每次默认 500 轮、训练批大小 128，预测取 30 次 MC dropout 的均值。官方图特征已固定保存，运行无需额外安装 DGL。资源准备及全部 30 次划分的命令：

```bash
python -m benchmark.models.ua_gnn.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model ua_gnn --mode train-eval \
  --checkpoint benchmark/models/ua_gnn \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 \
  --checkpoint-dir benchmark/models/ua_gnn/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/ua_gnn/random_splits
```

单比例可将通配符改为 `split_70_30_random_5.json`。`--checkpoint benchmark/models/ua_gnn` 指向初始化配置和图特征目录，无需预训练权重。训练后可使用 `--mode evaluate --checkpoint 'benchmark/models/ua_gnn/checkpoints/random_splits/{run}'` 重新评估。详见 [UA-GNN 说明](benchmark/models/ua_gnn/README.md)。

T5Chem 使用官方 PubChem 预训练权重，默认独立微调 100 轮、训练批大小 32；采用 `Yield:` 前缀、字符级分词和论文时期的 soft-label KL 回归头。BH 输入使用官方反应物/试剂表示，划分索引与其他模型相同：

```bash
python -m benchmark.models.t5chem.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model t5chem --mode train-eval \
  --checkpoint benchmark/models/t5chem/pretrained/simple \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 6 \
  --checkpoint-dir benchmark/models/t5chem/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/t5chem/random_splits
```

支持相同的 `--runs`、`--epochs`、`--learning-rate`、`--mode evaluate` 参数和指标输出。无需安装旧 torchtext；预训练权重保存在 `benchmark/models/t5chem/`，原始数据与输入映射保存在共享的 `benchmark/data/Buchwald-Hartwig_Ahneman/`。详见 [T5Chem 说明](benchmark/models/t5chem/README.md)。

ReaMVP 使用官方二阶段预训练的完整 `rnn_geo` 模型及回归头，保留官方 BH 三维构象；
同样使用六个比例各五次的索引划分。默认微调 50 轮、批大小 128、学习率 1e-3，
统一入口输出相同指标，运行无需 DGL 或 ASE：

```bash
python -m benchmark.models.reamvp.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model reamvp --mode train-eval \
  --checkpoint benchmark/models/reamvp/pretrained/rnn_geo \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --checkpoint-dir benchmark/models/reamvp/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/reamvp/random_splits
```

训练协议、官方权重结构与论文 GRU 描述的差异、重评估命令见 [ReaMVP 说明](benchmark/models/reamvp/README.md)。

HiCLR 使用官方预训练 Transformer 骨干，采用已确认的全参数微调方案，将反应条件合并到
SMILES 输入。此版本与论文 condition-adapter 产率版本有区别；默认 200 轮、batch size 32，
MLP / 骨干学习率分别为 1e-3 / 1e-4。六个比例的 30 次划分与其他模型一致：

```bash
python -m benchmark.models.hiclr.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model hiclr --mode train-eval \
  --checkpoint benchmark/models/hiclr/pretrained/hiclr \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --checkpoint-dir benchmark/models/hiclr/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/hiclr/random_splits
```

输入对齐、固定训练参数、版本区别和重评估命令见 [HiCLR 说明](benchmark/models/hiclr/README.md)。

AlignReact 使用官方原子对齐图网络及 masking 预训练条件 GIN，各新划分独立训练。
默认 200 轮、batch size 128、Adam 学习率 5e-4；BH 原子映射使用官方规则，无需 RXNMapper：

```bash
python -m benchmark.models.alignreact.yield_prediction prepare
python -m benchmark.yield_prediction_benchmark --model alignreact --mode train-eval \
  --checkpoint benchmark/models/alignreact/pretrained/condition_gin \
  --split-json benchmark/data/Buchwald-Hartwig_Ahneman/split_*_random_5.json \
  --gpu 0 \
  --checkpoint-dir benchmark/models/alignreact/checkpoints/random_splits \
  --output-dir outputs/benchmark/yield_prediction/alignreact/random_splits
```

权重来源、图输入、训练协议和重评估命令见 [AlignReact 说明](benchmark/models/alignreact/README.md)。

统一入口直接读取 `--split-json`，每种比例一个 JSON，例如 `benchmark/data/Buchwald-Hartwig_Ahneman/split_70_30_random_5.json` 包含 5 次 70/30 随机划分，六个文件共 30 次。JSON 共享记录原始数据来源和比例，`splits` 列表保存各次划分的零基索引、随机种子及校验值，所有模型使用同一格式。输入一个文件即可执行其中全部 5 次，支持多个文件和 `--runs` 筛选。对于 YieldBERT，每个划分从官方 MLM 预训练 BERT 独立微调 10 轮，再评估测试集，不使用测试集选择模型。权重保存在 `benchmark/models/yieldbert/checkpoints/random_splits/<run>/`；`--mode evaluate` 可重新评估匹配该划分的已训练权重。六种比例分别汇总 5 次 R2/MAE/RMSE 的均值与标准差；MAE/RMSE 单位为百分点。详见 [YieldBERT 说明](benchmark/models/yieldbert/README.md)。

六个外部模型也可通过同一 `--split-json` 参数读取 NDP 已准备的 OOD 划分，例如 `data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json`。接口核对 CSV 校验值与原实验行，沿用 NDP 的训练/测试成员及标签，并转换为各模型支持的官方 BH 反应表示；无需读取 NDP 的特征张量。OOD 的 `val=test` 别名会记录在元数据中，训练只使用训练行，按固定轮次评估。六个模型的 OOD 命令见 [benchmark 说明](benchmark/README.md#ndp-ood-training-and-evaluation)。

推荐入口支持 `python src/recommend.py` 和 `python -m src.recommend` 两种方式。数据准备入口为 `python -m src.data.prepare_data --config configs/data.yaml`，也支持直接运行 `python src/data/prepare_data.py`；`python -m src.data.dataset` 转发到同一准备流程。数据文件使用下文的统一目录规则。下文提及的旧诊断工具和 `docs/` 补充文档未包含在当前目录中。

## 两种模式

| 配置 | 扩散对象 | 划分与查询 |
|---|---|---|
| configs/ndp_yield_random.yaml | 产率 y | 随机划分；给定完整条件 x，生成产率样本，关闭 Context |
| configs/ndp_yield_finetune.yaml | 产率 y | OOD 预训练；按条数或百分比评估不同已知样本量下的微调效果 |
| configs/ndp_joint.yaml | 类别条件、连续条件、产率 | 仅OOD 划分；前向预测、给定目标产率生成条件、联合生成 (x,y) |

configs/data.yaml 统一保存数据集列表、划分规则及完整 features 设置；三个模型 YAML 通过 data.data_dir 选择划分，通过 data.representation 选择特征。训练保存的 config.yaml 自动记录所选数据的元数据和实际特征参数。

两个 OOD 配置默认选择 Halide_Br，可在准备配置中设置 ood_type: catalyst 等字段及具体值，再将 data.data_dir 指向生成的目录；联合扩散的新训练会拒绝 random 划分，包括命令行 --mode joint 覆盖。已保存的历史 joint/random 模型仍可读取和评价。

旧的 mean/residual/joint 训练阶段已移除；这里的 joint 指 x、y 联合扩散。

没有独立均值预测器，没有 y-mu 残差构造，也没有采样结束后的均值重居中。默认输出头直接估计干净的标准化产率/连续条件（x0 参数化），经反向扩散恢复样本；也支持 epsilon 和 v 参数化。最终产率样本的均值是点预测。

## 环境及训练

当前机器可直接使用：

    conda activate test
    cd /home/hongyuyang_cluster/project/NDP

依赖见 requirements.txt。先运行独立的数据准备脚本，再训练：

    python -m src.data.prepare_data --config configs/data.yaml --cpu

为每个划分生成 RXNFP、DRFP、Role-aware Morgan 三种特征。data.dataset 可写单个名称或列表，支持 Perera、Ahneman、Neves、Rinehart、Nielsen；data.split_method 只能使用 random、ood 或 [random, ood]。当前默认准备 Ahneman 的 Halide Br 外推划分，测试集包含配置中指定的五个 Br 底物。

Ahneman 原工作簿的预设划分使用专用脚本，可同时指定多个 split_name：

    python -m src.data.prepare_buchwald_hartwig_ahneman --split-name Test1 Test2 Plate2_new --cpu
    python -m src.data.prepare_buchwald_hartwig_ahneman --split-name Plates1-3 Pyridyl Nonpyridyl --cpu
    python -m src.data.prepare_buchwald_hartwig_ahneman --split-name all --check-only --cpu
    python src/data/prepare_buchwald_hartwig_ahneman.py --split-name all --cpu

支持 FullCV_01–FullCV_10、Test1–Test4、Plate1–Plate3、Plate2_new、Halide_Br/Cl/I、Pyridyl、Nonpyridyl，共 23 份划分。Plates1-3 是同一个 tab 的三种留板方案，自动展开为 Plate1、Plate2、Plate3。FullCV 严格复现 [Yield-BERT 原脚本](https://github.com/rxn4chemistry/rxn_yields/blob/master/training_scripts/launch_buchwald_hartwig_training.py) 的实际切点：前 2767 条训练，后 1188 条测试；这与 ReaMVP 随机实验的 2768/1187 相差一条。Test1–Test4 和各 Plate 划分按 [ReaMVP 的固定行号](https://github.com/Meteor-han/ReaMVP/blob/main/downstream/training.py) 切分，五种底物外推按完整底物集合留出，名称指测试组。

专用脚本只从 --config（默认 configs/data.yaml）读取 features、preparation.cpu_threads 和可选的 paths 根目录；数据集、tab 和划分由 --split-name 决定，不受通用 YAML 的 data.split_method/ood_values 影响。--workbook 可覆盖原工作簿。写入前验证每个 tab 的 3955 条实验与 FullCV_01 的组分及产率一致、划分无交叉，并检查 OOD 留出组分不进入训练集；--check-only 只校验、不写文件。

每次严格只处理 --split-name 指定的划分，重复名称去重；启动时打印本次名单和数量。只有单独指定 --split-name all 才处理全部 23 份，all 不能与其他名称混用。已有但未选中的划分保留，不自动生成或删除；需要详细 JSON 日志时添加 --json。

专用脚本按下表显式写入 `split.json` 的 `task_fields`，与通用入口的 `ood_type` 分组规则一致；不采用通用配置中手工填写的任务字段。random/FullCV 保留结构字段用于元数据，训练和评估时每个集合合并为一个全局任务。

| 数据划分 | 任务分组依据 | 训练/测试任务数 |
|---|---|---|
| Test1–Test4 | additive | 17 / 5 |
| Plate1 | additive | 16 / 6 |
| Plate2、Plate3、Plate2_new | additive | 14 / 8 |
| Halide_Br、Halide_Cl、Halide_I | electrophile + nucleophile | 10 / 5 |
| Pyridyl | electrophile + nucleophile | 9 / 6 |
| Nonpyridyl | electrophile + nucleophile | 6 / 9 |
| random（包括 FullCV） | 每个集合一个全局任务 | 1 / 1 |

输出直接放在 data/buchwald_hartwig_ahneman/<split_name>/，包含 train.csv、test.csv、split.json 和 rxnfp/、drfp/、role_aware_morgan/ 下的 train.pt、test.pt。CSV 仅保存反应物、产物、条件和产率；已有 CSV 和有效特征复用，--rebuild-features 仅重建特征。FullCV 不设独立验证集。OOD 产率预测在运行时从训练任务中随机留出 10% 的完整任务用于验证，无需生成 val.csv 或 val.pt。训练和评估将 data.data_dir 指向该目录，并用 data.representation 选择特征即可，例如：

    python train.py --config configs/ndp_yield_finetune.yaml --data-dir data/buchwald_hartwig_ahneman/Test1 --representation drfp --gpu 2

训练时用 `data.data_dir` 指定划分，用 `data.representation` 选择指纹。特征输入设置来自划分元数据。当前 `configs/data.yaml` 启用 `include_conditions: true`，Random 产率预测的 RXNFP、DRFP 和 Role-aware Morgan 均使用可解析的反应条件。旧检查点需要匹配原划分和特征设置。

Random 产率预测使用独立验证行选模。可在 `data_summary.json` 中检查 `train_validation_overlap_rows` 是否为 0。OOD 产率训练按 `min_task_size` 过滤后，随机留出 10% 的完整训练任务（向上取整）用于选模。联合扩散保留原有验证策略。

    python train.py --config configs/ndp_yield_random.yaml --gpu 2 --run-name my-yield-random
    python train.py --config configs/ndp_yield_finetune.yaml --gpu 2
    python train.py --config configs/ndp_joint.yaml --gpu 2

`--data-dir` 覆盖配置中的 data.data_dir，目录停在 Random1 或 ood_tag 所在层；`--representation` 选择该目录下已生成的 rxnfp、drfp 或 role_aware_morgan。一次训练命令只训练明确选择的一份划分，例如：

    python train.py --config configs/ndp_yield_random.yaml \
      --data-dir data/buchwald_hartwig_neves/Random_split_70_30/Random2 --representation drfp \
      --gpu 2 --run-name neves-random2

training.max_epochs 控制训练总轮数，training.check_val_every_n_epoch 控制每隔多少轮验证，与原项目同名；最后一轮总会验证。默认产率配置最多训练 1000 轮，每 10 轮验证一次。旧配置中的 validate_every_n_epochs 仍可读取。

进度条参考 ReactBridge 使用的 Lightning 默认行为：训练始终复用同一行，切换 epoch 时重置本轮 batch 进度并更新 epoch 编号，显示 train/loss 和累计 step。验证时在下一行临时显示独立进度条，以验证任务数为总量；验证结束后清除该行，并把 val/r2 和最佳 R² 更新到训练条上。训练结束后保留最终一行。training.enable_progress_bar: false 可关闭两类进度条。training.patience 按验证次数计算早停，默认 50；null 关闭早停。模型选择仍使用 EMA 模型的验证 R²。

日志沿用原项目的 logging.wandb 配置，默认 enabled: false；关闭时不生成本地训练日志文件。需要 W&B 时设为 true，可设置 project、name、mode 等字段；--no-wandb 强制关闭。training.log_every_n_steps 控制记录频率。

random 的一个 epoch 会打乱并遍历所有训练行，按 max_target_points 分块；OOD 的一个 epoch 会打乱并遍历所有训练任务，每个任务随机抽取一次互斥的 Context/Target episode。task_batch_size 控制一次更新累积多少个行块或任务 episode；尾批保留。任务中的 Target 仍限制为 max_target_points，并非每轮遍历该任务的全部实验。

--max-epochs（也可写 --epochs）覆盖训练总轮数；--cpu 使用 CPU。--fast-dev-run 只运行一个截断的 epoch，最多两次更新后验证，并关闭 W&B。准备脚本的 --rebuild-features 强制重新生成特征；--init-checkpoint 使用兼容的直接扩散权重初始化新运行。diffusion.steps 是扩散时间步数，与训练 epoch 独立。

恢复时传入对应运行保存的配置；--max-epochs 包含已经完成的轮数：

    python train.py --config checkpoints/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/config-joint.yaml \
      --resume --max-epochs 2000 --gpu 2

OOD 产率和 joint 配置可以在顶层设置 experiment_name。例如：

```yaml
experiment_name: yield_ood
```

数据划分仍位于 data/<dataset>/<split_group>/<ood_tag>/，可供不同实验共享。权重和训练配置保存在 checkpoints/<dataset>/<split_group>/<ood_tag>/，命名为 best-<experiment_name>.ckpt、last-<experiment_name>.ckpt、config-<experiment_name>.yaml、best-<experiment_name>.yaml。训练摘要、预处理及少样本产率评估结果统一保存在 outputs/<dataset>/<split_group>/<ood_tag>/<experiment_name>/，不再追加命令名或 test/val 层。

experiment_name 是非空的单个文件名/目录标签，不能包含路径分隔符。相同数据划分下再次运行同名实验时，从头训练并直接覆盖同名配置、权重和结果文件，不自动生成 v1/v2；需要继续训练时，使用保存的 config-<experiment_name>.yaml 配合 --resume。覆盖前检查已保存实验的数据划分，拒绝覆盖其他划分的同名实验。--run-name 可覆盖 experiment_name，同时改变文件后缀和输出子目录；保存配置记录最终生效名称。--output-dir 和 --checkpoint-dir 仍可指定完整目录，恢复和评估沿用保存的路径。

没有 experiment_name 的历史配置和 random 模板保留原命名及版本规则；显式 --run-name 同样支持相同划分的同名实验覆盖。产率评估和推荐 CSV 使用各实验目录内的固定结果文件名，新结果覆盖同一实验内的同名文件。

每次验证保存 last 权重，分数提高时保存 EMA best 权重。last 记录 epoch、累计 step、优化器、EMA、随机状态、早停计数和启用时的 W&B run ID，恢复后继续计数。数据摘要和 preprocessing 元数据保存在输出目录，默认不写 history.json 或 CSV 训练日志。旧目录式运行仍可使用保存的配置和 --resume 恢复，也支持 --resume /path/to/last.ckpt 显式路径。历史 step 配置仍可评价，继续训练需改用 epoch 字段；旧直接扩散 checkpoint 没有 epoch 记录时保留累计 step，从 epoch 0 开始新阶段计数。旧残差权重不能用于当前模型。

所有 CLI 的 checkpoint、输出及特征缓存写入路径必须位于本项目目录。原始数据集只读。

## 数据划分与少量 Context

独立准备脚本导出 train/val/test CSV，并生成三种特征。训练和评估只读这些文件，保留原始测试集成员，无需读取原始表格或重新提取特征；文件缺失或不兼容时提示先运行准备脚本。
已有的划分 CSV 保留，只补齐缺失的阶段文件；三份 CSV 都存在时跳过 CSV 构造和写入。
同一数据集先按方法和比例分组，再保存编号划分；不同 seed、比例或任务定义使用不同目录，相同定义再次运行时复用原目录。
random 编号按首次保存顺序分配，例如 Random1、Random2；OOD 使用 data.ood_tag 作为末级目录名，例如 Halide_Br；目录内的 split.json 记录划分定义、实验行归属、任务信息及共享特征配置；CSV 的校验和保证其与特征行顺序一致。
数据目录统一为以下布局；`val` 表示 validation：

```text
data/<dataset>/
  Random_split_70_30/
    Random1/
      split.json
      train.csv
      val.csv
      test.csv
      drfp/train.pt
      drfp/val.pt
      drfp/test.pt
      rxnfp/<stage>.pt
      role_aware_morgan/<stage>.pt
    Random2/...  # through Random5
  Random_split_50_50/Random1/...
  Random_split_30_70/Random1/...
  Random_split_20_80/Random1/...
  Random_split_10_90/Random1/...
  Random_split_5_95/Random1/...
  OOD_split_reactants/
    Halide_Br/  # data.ood_tag
      split.json
      train.csv
      test.csv
      drfp/train.pt
      drfp/test.pt
      rxnfp/{train,test}.pt
      role_aware_morgan/{train,test}.pt
    Halide_Cl/...  # another ood_tag and value selection
```

CSV 仅保存 `reactants`、`product`、数据中已有的条件列以及归一化到 [0,1] 的 `yield`。
条件包括 reagent、catalyst、ligand、base、solvent、additive，以及已有的 temperature、time 等连续条件；
没有独立角色标注的其他反应助剂保存在可选的 `agents` 列。反应物和产物使用 SMILES。
原始编号、来源、预计算特征、任务编号、聚类和划分标记不会写入这些 CSV；行对应关系保存在特征文件内部。

每种特征目录保存该编号划分的三份 embedding，文件内部校验特征设置、划分方法、随机种子和实验行对应关系。
准备时有效缓存直接复用，不重新编码或覆盖文件；仅补齐缺失、损坏或不兼容的特征。--rebuild-features 显式重建特征，仍保留已有 CSV。不同编号划分之间复用兼容向量。

`random_split_ratios` 支持一个 `[train, val, test]` 三元组或多个三元组的列表。三个比例之和必须为 1，train 和 test 必须非零。`random_split_num` 控制每个比例下的划分份数，种子从 `seed` 依次递增。每组从 Random1 编号。

- `configs/data_random.yaml` 启用 `random_validation_from_train: true`，要求中间比例为 0。先按原种子划分训练池和测试集，再用该种子加 1 随机抽取训练池约 10% 的行（四舍五入，至少 2 行）作为验证集，从训练集中移除。目录名沿用外层比例，例如 `Random_split_70_30` 实际约为 63% 训练、7% 验证、30% 测试。条件类别词表只从最终训练行建立。
- 未启用此选项时，直接按三个比例分配互斥的实验行，例如 `Random_split_70_15_15`。中间比例为 0 时 `val.csv` 和 `val.pt` 为空，训练不早停，保存最后一轮 EMA。

OOD 不使用 random_split_ratios 或 random_split_num。它按 ood_type 和 ood_values 的指定值确定成员，训练集和测试集为补集，缓存清单中的 val 兼容旧格式，指向 test，无单独 val.csv 或 val.pt。产率模型加载后从训练任务中留出完整任务作为验证集，使用对应的训练特征。目录按字段分组，例如 OOD_split_reactants/Halide_Br、OOD_split_catalyst/<ood_tag>。修改随机种子只影响内部抽样和训练采样，外层 OOD 划分保持不变；ood_tag 必填，作为 data、checkpoints、outputs 的末级目录名。修改所选值时需要换一个标签；已有标签对应不同划分时会报错，防止误用缓存。相同标签和配置复用原目录，不覆盖已有 CSV 或特征。标签必须是单个非空文件夹名，不能包含路径分隔符或使用 .、..。历史没有标签字段的 OOD 清单仍可通过 data_dir 加载，标签取现有目录名。

旧 random 划分仍可由 data_dir 读取，保留已保存的成员和历史 validation 策略；新规则使用独立的划分身份，不改写历史数据。如果同一随机种子同时存在新旧版本，批量训练脚本优先选择新版本。旧的 substrate/catalyst 等任务比例划分需要通过 ood_type 和 ood_values 重新准备。USPTO 继续使用源文件固定的 train/val/test，random_split_num 必须为 1。
准备保留全部任务，训练的 min_task_size 只过滤加载的任务，不改变保存的划分及特征。特征向量在同一数据集的不同比例、种子和 OOD 划分之间复用。

训练与推理使用同一个目录选择参数：

```yaml
data:
  data_dir: /home/hongyuyang_cluster/project/NDP/data/buchwald_hartwig_neves/Random_split_70_30/Random2
  representation: drfp
  min_task_size: 1
  use_context: false
  context_type: count
  context_num: [0]
  min_context: 0
  train_only_categorical_vocab: true
  task_batch_size: 1
  num_workers: 0
```

程序从 split.json 恢复数据集、划分方法、划分种子、任务字段和特征设置；顶层 seed 独立控制模型/推理随机性。evaluation.embedding_dir 已删除。推理还会核对检查点与所选划分是否匹配；推荐使用训练保存的 config.yaml。

evaluation.repeats 保留：它控制同一模型、同一测试集上的 Context 重抽样和扩散采样重复，与准备阶段的 random_split_num 独立。随机无 Context 模板设 repeats: 1，OOD/joint 模板保留 5 次 Context 重复。

### USPTO grams / subgrams

支持 `data.dataset: uspto_grams` 和 `data.dataset: uspto_subgrams`，也接受 `USPTO (grams)`、`USPTO (subgrams)` 名称。在 configs/data.yaml 中选择对应名称并准备数据，然后将 random 模型配置的 data.data_dir 指向生成的编号目录。

原始预划分文件保存在 `/home/hongyuyang_cluster/dataset/USPTO_yields/` 下，与可清理的项目 `data/` 目录分开：

| 数据集 | 原始目录（USPTO_yields 下） | 产率列（原值为百分数） | train / val / test 行数 |
|---|---|---|---|
| uspto_grams | uspto_grams | calc_yield_above | 118571 / 39524 / 39524 |
| uspto_subgrams | uspto_subgrams | calc_yield_below | 181224 / 60408 / 60408 |

两个数据集均沿用原项目的预划分文件加载流程，直接使用各自目录的 `train.csv`、`val.csv`、`test.csv`，不会再次随机划分。`split_method` 使用 `random`，关闭 Context 和微调；`random_split_ratios` 在这两个数据集上不起作用，即使 validation 配为 0，也使用已有的独立 `val.csv`。文件内的 `random_split`、`time_split` 列属于元数据，不覆盖文件划分。需要替换来源时可显式设置 `paths.predefined_split_files` 的 train、val、test 路径。

适配器去掉 `tokenized_reactants_inputs` 中的分词空格，与 `products`（缺少该列时使用 `tokenized_products_inputs`）组成完整反应 SMILES。产率始终除以 100，例如 0.8% 对应 0.008；`mass_norm_above/below`、另一列产率和专利元数据不进入模型。原始字符串编号保存在 `source_id`，内部使用跨三个文件唯一的整数 `source_row`。

原始表中存在少量 RDKit 无法解析的 SMILES。默认 `data.invalid_smiles: drop`，跳过对应实验、发出提示，并在训练输出的 `data_summary.json` 中通过 `source_preprocessing` 记录分集合数量和全部被排除的原始编号；不修改原始 CSV，不重新编号其余实验，也不改动它们的集合归属。设置 `data.invalid_smiles: error` 可在发现坏样本时立即报错。上表为原始行数，实际训练行数以数据摘要为准。

这些表没有单独标注催化剂、碱、溶剂、温度等条件字段；反应物混合物作为已观测的分子输入保留。目前支持直接扩散预测产率，不支持用这两个表直接训练条件联合生成或按催化剂等字段划分，需先补齐相应的条件标注。RXNFP、DRFP 和 Morgan 沿用公共特征流程；训练前先用准备脚本生成所需的三个划分 CSV 和特征缓存。

可运行 `python -m tests.validate_uspto` 检查全部原始行的标签、编号、划分和 SMILES，并从每个文件抽取少量真实样本验证特征生成、梯度更新、检查点加载和推理。输出位于 `outputs/validation/uspto`；该检查仅验证流程，不代表模型预测性能，完整训练仍通过 `train.py` 启动。

### Neves / JNJ Buchwald–Hartwig

`data.dataset: buchwald_hartwig_neves`（别名 `neves`、`jnj_hte_2024`）读取
`/home/hongyuyang_cluster/dataset/HTE/BH_HTE_Curated_Dataset/BH_HTE_Curated_Dataset_v20260219.csv`，
严格选择 `Source == JNJ HTE 2024` 的 11,328 条记录，排除其余来源。
数据来自 [Neves 等人的论文配套仓库](https://github.com/schwallergroup/bh-hte-ood)。
默认使用同目录的 `reagent_dictionary.csv`，可通过 `paths.raw_data`、`paths.reagent_dictionary` 覆盖路径。

底物和产物使用表中的 SMILES；类别条件为 catalyst、base、solvent，不额外拆分催化剂中的配体。
试剂字典按 Role/Name 核对结构并补全空白 SMILES；字典未收录的试剂沿用表中完整结构。
表中没有温度、时间字段，因此没有连续条件。使用数值 `Yield`，按百分数转为 [0,1]；
其中 52 条高于 100% 的测量沿用公共流程截断到 1，并在 `source_preprocessing` 中记录。
不读取原表的 labels、DRFP、QM、聚类或 train_test 列作为模型输入或划分依据。

Neves 同样通过统一的 ood_type（例如 reactants、catalyst、base、solvent）和 ood_values 指定留出的值。准备脚本保留 Source=JNJ HTE 2024 的全部 11,328 条数据；min_task_size: 1 保留全部 888 个底物对任务，较大的阈值仅在模型加载时过滤小任务。CSV 仅包含反应物、产物、已观察条件及产率。

### 按值指定 OOD 划分

所有数据集使用相同含义的字段名；原始表格列名由适配器映射到这些名称。底物统一写 reactants，催化剂写 catalyst，其他包括 ligand、base、solvent、additive、reagent、product、reaction、temperature、time；某字段未被数据集标注时会明确报错。

reactants 表示任意反应物分子命中所列 SMILES 即选中，不要求指定完整反应物对；SMILES 规范化后匹配，不做子结构搜索。其他字段匹配完整值，支持结构 SMILES 或源表已有类别标签。每个指定值必须在该数据集中出现。

```yaml
data:
  dataset: buchwald_hartwig_ahneman
  split_method: ood
  ood_type: reactants
  ood_tag: Halide_Br
  ood_values:
    train: null
    test:
      - BrC1=NC=CC=C1
      - BrC1=CN=CC=C1
      - BrC1=CC=C(CC)C=C1
      - BrC1=CC=C(OC)C=C1
      - BrC1=CC=C(C(F)(F)F)C=C1
```

train 和 test 必须恰有一侧是非空列表，另一侧省略、null 或 []。指定 test 时，其余所有反应进入 train；指定 train 时相反。两边同时填写、值不存在、分出空集合均报错。

按催化剂划分时只需设置 ood_type: catalyst，并把所需催化剂值填入同一个 ood_values.train 或 test 中。random 的多数据集列表也适用于 OOD，但指定字段和值必须在每个数据集中都存在。

准备后，训练和评估都设置 data.data_dir: /home/hongyuyang_cluster/project/NDP/data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br，再设置所需 representation。分组方式不改变模型要预测的条件列或逐行分子结构输入。默认启用 Context，也可显式关闭。

data.context_type 可选 count 和 percentages；data.context_num 是一个任务内的已知实验量列表。count 使用整数条数，例如 [1, 2, 4, 8, 16]；percentages 使用百分比，例如 [1.25, 2.5, 5, 10, 20]，5 表示 5%。百分比换算为最接近的整数，正比例至少取一条。训练 episode 先抽取 (x_C,y_C)，再预测与其互斥的 Target；验证和测试也只向模型提供所选 Context 的真实产率，不读取未知 Target 的产率。可以直接通过 model.sample_task(task, context_indices, target_indices, ...) 指定少量已有实验。
同一催化剂任务可以包含多个不同底物/产物；这些实验各自保留完整的固定反应结构。

### 推理时用 Context 做 finetune

`src.general_yield_prediction` 负责 random 和 OOD 划分的不微调预测，始终使用零 Context，关闭微调，忽略配置中的微调开关。`src.finetune_yield_prediction` 只负责正样本量下的微调评估，始终开启临时产率头适应，不再需要 `--finetune`，也不接受 `--no-finetune`。零样本基线请使用 general 入口。

微调样本量从 `data.context_type` / `data.context_num` 读取，可以分别用 `--context-type` / `--context-num` 覆盖。每个反应任务内独立抽样；count 必须是正整数，percentages 必须在 (0,100) 内。条数不会静默截断，每个任务必须在最大微调样本量之外保留至少两条 Target，否则开始预测前报错。

`data.use_context` 只控制预训练是否使用 Context episode。即使检查点按 `use_context: false` 训练，仍可在微调入口使用已知样本适应产率头。`training.validation_context_num` 控制训练期验证的样本量，单位与 data.context_type 一致；新模板默认 [0]，先按零样本验证选择预训练检查点，再比较正样本量的微调效果。训练期验证及 src/recommend.py 继续读取 evaluation.finetune。

新配置使用 model.yield_head: mlp，产率头为 Linear(hidden,hidden) → GELU → Linear(hidden,1)。hidden=128 时，与原 RDNP 的适应 MLP 一样有 16,641 个参数。它直接预测扩散状态中的产率分量，与连续条件/类别输出头独立，没有额外均值或残差分支。流程为：

1. 每个任务、每组 Context 单独复制模型，冻结结构编码器、注意力、连续条件输出和类别输出。
2. 只读取 Context 的真实产率，按 finetune_objective 缓存冻结特征，再用检查点对应的 x0 / epsilon / v 目标更新整个两层产率 MLP。denoising 使用 16 个分层时间的 q(y_C) 特征；trajectory 使用从随机噪声对 Context 条件运行反向扩散得到的各步特征；prediction 只使用该轨迹最后一步的特征。后两种不会把真实 Context 产率作为查询的初始带噪输入。
3. 用这个临时模型对未知 Target 做完整反向扩散；整组 Context 只适应一次，再分批生成样本。原始权重、梯度、训练模式和随机状态不因适应而改变。Context 为空时直接跳过。

可以选择朝预训练 MLP 参数的 L2 约束，损失加上 `finetune_prior_strength * (hidden_dim + 1) / context_size * ||head - pretrained_head||²`，0 关闭。本次 Perera OOD 配置经过独立验证，选用以下设置；joint 保留 100 步、0.001 学习率、0 先验的 trajectory 设置，需要单独验证。

```yaml
evaluation:
  finetune: true
  finetune_steps: 100
  finetune_lr: 0.001
  finetune_prior_strength: 0.001
  finetune_objective: denoising
```

这里的 finetune_steps 是推理时局部优化器的更新次数，与 training.max_epochs 独立。训练验证和微调入口均读取这些超参数，EMA 权重被冻结时也可以适应；Target 标签只在预测结束后计算指标。training.validation_draws 控制验证的 Context 抽样次数，当前 OOD 为 5。此功能适用于 yield 和 joint 模型的前向产率查询。src/recommend.py 也使用适应后的产率头给候选条件评分；连续条件和类别输出头保持冻结。

旧线性头检查点仍可加载，缺少 model.yield_head 时按旧结构恢复，保留其原线性适应方式；它不会自动获得新 MLP。新 MLP 和完整反应特征需要重训。微调评估可指定样本量和独立输出目录，保留已有结果：

    python -m src.finetune_yield_prediction \
      --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml \
      --context-type count --context-num 1 2 4 8 --finetune-steps 100 --finetune-lr 0.001 \
      --output-dir outputs/suzuki_miyaura_perera/substrate/finetune-eval --gpu 2

微调入口始终开启适应；`--finetune-prior-strength` 可覆盖约束强度；`--finetune-objective denoising` 使用传统 q(y_true) 去噪适应做对照。src/recommend.py 保留自己的 --finetune / --no-finetune 开关，Context 仍通过 --context-rows 指定已观测实验行。
直接调用时传入 `model.sample_task(task, context_indices, target_indices, num_samples=32, finetune=True)`。
未显式传入的微调步数、学习率、先验和目标从检查点 evaluation_cfg 恢复；命令行参数或 API 显式参数可覆盖。

本次已重训并导出的 Perera OOD 模型使用以下保存配置；线性头的历史配置和检查点仍保留：

    python -m src.finetune_yield_prediction \
      --config checkpoints/suzuki_miyaura_perera/substrate/ablation/config.yaml \
      --context-type count --context-num 1 2 4 8 --gpu 2

该运行的产率头有 16,641 个可适应参数，纯产率模式关闭带噪辅助 Context，以保持 Context 与 Target 查询特征的批次行为一致。训练每任务最多监督 384 条 Target、Context 上限 16；该上限仅控制训练 episode，不限制推理时的 Context 数量。训练对照还支持 training.terminal_yield_loss_weight，在同一个去噪器上额外加权最高噪声步的产率损失，默认 0；本次选中模型未启用此项。它不创建独立均值或残差分支。

finetune 不能保证每个任务和每次 Context 抽样均改善，也不能单独解决预测区间过窄的问题。应根据独立验证集决定是否开启及约束强度。

新训练的 OOD 产率模型使用 `training_task_holdout_10_percent`。旧的 `training_holdout_10_percent` 检查点评估时仍按原种子恢复行级划分。续训要求选模协议和留出任务、行索引一致，切换协议须重新训练。

## 评估输出与图片

评估按是否微调拆成两个命令，同时支持 `python -m src.<命令名>` 和 `python src/<命令名>.py`。两者均支持 random、OOD 划分和 yield/joint 模型的前向产率查询；需要使用与检查点匹配的保存配置。

不微调预测，无论 random 还是 OOD，都使用普通入口：

    python -m src.general_yield_prediction \
      --config checkpoints/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_I/config.yaml --gpu 2

按每个任务内的已知实验条数微调：

    python -m src.finetune_yield_prediction \
      --config checkpoints/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_I/config.yaml \
      --context-type count --context-num 1 2 4 8 16 --gpu 2

按百分比微调：

    python -m src.finetune_yield_prediction \
      --config checkpoints/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_I/config.yaml \
      --context-type percentages --context-num 1.25 2.5 5 10 20 --gpu 2

配置示例：

```yaml
data:
  use_context: false  # 预训练不提供 Context；微调入口仍可使用下面的样本量。
  context_type: count
  context_num: [1, 2, 4, 8, 16]
training:
  validation_context_num: [0]
evaluation:
  finetune: true
```

默认输出分别为运行输出目录下的 `general_yield_prediction/<test或val>/` 和 `finetune_yield_prediction/<test或val>/`。`--output-dir` 指定完整结果目录。两种模式使用独立目录，文件名固定，重新运行覆盖同名文件。

| 输出 | 不微调预测（random / OOD） | 不同样本量的微调预测 |
|---|---|---|
| predictions.csv | 全部评估行的真实值、预测均值、标准差、区间及重复数；无任务/Context 列 | 按任务和 context_num 档位保存预测信息、context_type、实际 context_size 和 actual_context_percentage |
| metrics.csv | 全部评估行的单行总体指标 | 不生成 |
| metrics_by_task.csv | 不生成 | 合并重复预测后的逐任务、逐样本量指标 |
| metrics_summary.csv | 不生成 | 每个 context_num 档位合并所有任务的测试目标，统一计算 R²、MAE、RMSE 及不确定性指标 |
| contexts.csv | 不生成 | 每次重复实际用于适应的实验行号、条件、产率和样本量 |
| evaluation_metadata.json | 检查点哈希、配置、采样及聚合口径 | 另外记录实际 context_type、context_num 和临时微调参数 |
| predicted_vs_true.png / .pdf | random 和 OOD 均为一张全部测试点的整体图，不分 task | 每行一个任务、每列一个样本量；每八个任务分页，末页追加全部测试目标的汇总行 |
| 样本量对比图 | 不生成 | finetune_samples_vs_r2、finetune_samples_vs_error、uncertainty_vs_finetune_samples，各保存 PNG/PDF；仅一个档位时省略曲线 |

两类预测均先按任务、样本量和实验 row_id 合并各次重复的预测样本，再计算指标。微调汇总按样本量统一计算整体 R²，不对任务 R² 取平均。`--repeats` 覆盖 evaluation.repeats。

同一次微调重复内，各档位共用最大微调样本集合的补集作为 Target，微调时只读取选中样本的标签，不读取 Target 标签。不同重复的 Target 可以不同，n_repeats 记录每行实际参与合并的次数。标准差和区间来自实际重复中扩散样本的经验混合分布，包含扩散和已知样本选择之间的变化。

历史保存配置中的 data.context_percentages、training.validation_context_percentages 和检查点仍可读取，加载时转换为新字段。历史零样本配置用于微调时，需要通过 --context-type / --context-num 指定正样本量。旧命令 src.fewshot_yield_prediction 和模板 ndp_yield_ood.yaml 已分别更名，不再作为入口提供。已有历史结果不会自动改写或清理。

## NDP 批量划分实验

使用 `configs/data_random.yaml` 准备五个数据集的 Random 缓存，特征参数沿用 `configs/data.yaml`。批量脚本通过 `--data-config` 读取六种外层比例（70/30、50/50、30/70、20/80、10/90、5/95）和起始种子。每种比例使用种子 42–46 的五份划分。以下训练命令使用训练模板指定的数据集和指纹，共训练 30 个模型。

```bash
python -m src.data.prepare_data --config configs/data_random.yaml --cpu
python -m src.scripts.run_yield_prediction --data-config configs/data_random.yaml --gpu 2 --dry-run
python -m src.scripts.run_yield_prediction --data-config configs/data_random.yaml --gpu 2

# 选择数据集、特征或部分比例；也支持直接运行 python src/scripts/run_yield_prediction.py
python -m src.scripts.run_yield_prediction \
  --dataset buchwald_hartwig_neves --representation drfp \
  --ratios 70:30 50:50 5:95 --gpu 2

# 仅重新计算完整实验的汇总表，不重新训练
python -m src.scripts.run_yield_prediction --data-config configs/data_random.yaml --aggregate-only
```

脚本按 `split.json` 中的种子选择划分，运行前检查全部划分及所选特征是否准备齐全；不会在训练时生成新划分。每次训练、验证采样和评估均使用对应划分的种子，模型独立初始化；根据验证集选择 best 检查点，再用该次保存的配置调用 `src.general_yield_prediction` 评估 test。`--runs` 默认 5，区别于 `--evaluation-repeats`（同一个模型的扩散采样重复次数）。训练轮数和采样预算沿用配置，可用 `--max-epochs`、`--num-samples`、`--sampling-steps` 覆盖；`--start-seed` 指定已准备划分中的首个种子。

默认输出为 `outputs/ndp_random_splits/<dataset>/<representation>/`，可用 `--output-dir` 修改。每种比例、每次运行分别保存配置、检查点和评估图表；根目录 `metrics.csv` 保存各次 R²/MAE/RMSE，`summary.csv` 保存按比例等权计算的 `r2_mean/std`、`mae_mean/std`、`rmse_mean/std`。标准差使用总体标准差（`ddof=0`），MAE/RMSE 与普通产率评估一致，单位为 0–1 产率；换算为百分点时，均值和标准差都乘 100。运行过程中逐次更新统计，`n_runs`、`expected_runs` 和 `complete` 标明是否完成 5 次；完成后每组为 `n_runs=5`。

每次普通运行都清理该输出目录内脚本生成的旧运行目录、检查点、评估结果和汇总表，然后按当前配置从头训练全部任务，直接覆盖实验记录；不会检查新旧配置是否一致，也不会跳过已完成任务或自动续训。改变比例或运行次数时，旧任务的结果也会清理。`--resume` 仅作为兼容参数保留，行为同样是覆盖重跑。`--dry-run` 不修改已有结果，`--aggregate-only` 只读取完整任务并重新计算汇总。

同一输出目录一次只允许一个批量任务运行，锁覆盖清理、训练、评估和汇总；重复启动会在清理前报错。并行使用不同 GPU 时，请分别指定不同的 `--output-dir`；GPU 编号不会自动改变默认输出目录。

同一个脚本也支持 13 种 Ahneman 命名划分：Halide_Br、Halide_Cl、Halide_I、Pyridyl、Nonpyridyl、Test1–Test4、Plate1–Plate3、Plate2_new。使用 `--splits`（也可写 `--split-name`）选择，与 `--ratios` 互斥；`all` 单独使用时展开为这 13 种划分。名称不区分大小写，`"Halide Br"` 与 `Halide_Br` 等价，重复名称只运行一次。

```bash
# 检查全部 13 种划分及 DRFP 特征，然后批量训练并预测
python -m src.scripts.run_yield_prediction --splits all --representation drfp --gpu 3 --dry-run
python -m src.scripts.run_yield_prediction --splits all --representation drfp --gpu 3

# 只运行选中的划分，每个划分独立训练一次
python -m src.scripts.run_yield_prediction \
  --splits "Halide Br" Halide_Cl Halide_I Pyridyl Nonpyridyl \
  Test1 Test2 Test3 Test4 Plate1 Plate2 Plate3 Plate2_new \
  --representation drfp --runs 1 --gpu 3

# 从完整命名划分实验重新汇总
python -m src.scripts.run_yield_prediction --splits all --representation drfp --aggregate-only
```

命名划分优先读取 `data/buchwald_hartwig_ahneman/<split_name>/`，五种底物划分也兼容旧的 `OOD_split_reactants/<split_name>/`。运行前检查所有选中划分的元数据、train/test CSV 和所选特征，不要求单独的 val 文件。缺失时先使用 `python -m src.data.prepare_buchwald_hartwig_ahneman --split-name <名称>` 准备；不会在批量训练过程中生成数据。

每个命名划分直接使用已准备的实验行，默认只训练和预测 1 次；因此 `--splits all` 默认输出 13 个模型。`--start-seed` 可覆盖训练种子，默认来自数据准备配置（当前为 42）。只有显式设置 `--runs` 大于 1 时才使用连续的训练和采样种子重复运行，同一命名划分的外层测试成员保持不变。每次保留验证集 R² 最高的 EMA 权重，预测入口始终不微调。默认输出为 `outputs/ndp_named_splits/buchwald_hartwig_ahneman/<representation>/`，各划分分别保存配置、权重和预测结果；`metrics.csv` 和 `summary.csv` 使用 `split` 列记录划分名称，并按划分统计 R²/MAE/RMSE 的均值和总体标准差，单次运行时标准差为 0。

### OOD 产率模型选模与消融

先按 `min_task_size` 过滤，再用 `seed` 从外层训练集的 N 个任务中无放回随机抽取 `ceil(N / 10)` 个完整任务。每个留出任务的全部实验行只进入验证集，外层测试成员不变。任务大小不同时，验证行数不一定占 10%。Test1 按添加剂分组，从 17 个训练任务中留出 2 个。Halide_Br 按反应物组合分组，从 10 个训练任务中留出 1 个。至少需要 2 个训练任务。只留出 1 个任务时，该任务至少要有 2 行以计算 R²。

仅用剩余训练任务拟合条件词表、连续条件统计量和模型参数。把所有验证任务的预测汇总后计算整体 R²，保留分数最高的 EMA 权重。训练目录下的 `training_holdout.json` 记录行索引，`data_summary.json` 记录种子、各集合的任务数、验证任务 ID 及训练和验证之间的任务重叠数。

以下实验使用 Ahneman 的 10 个命名划分，排除 Halide_Cl、Nonpyridyl、Plate2，保留 Plate2_new。固定种子 2026，使用已缓存的 role_aware_morgan，无 Context。每个划分内固定留出任务，各划分 R² 等权平均。

```bash
python tests/run_holdout_ablation.py --cpu-workers 80 --evaluate-screen
# 或在空闲 GPU 上运行，指定单独的输出目录
python tests/run_holdout_ablation.py --gpus 0 1 --output outputs/ablation/holdout_gpu --evaluate-screen
```

脚本先对基线和单因素变体各训练 200 轮，再对基线、验证排名前五的变体和至多三个正向改动的组合执行完整训练。以完整训练的平均验证 R² 确定配置，写入 `frozen.json` 和 `best_config.yaml` 后才评估测试集。`--evaluate-screen` 会额外输出短训练的测试指标。默认输出目录为 `outputs/ablation/ahneman_task_holdout10_2026`，其中 `summary.csv` 为完整训练的配置对比，`test.csv` 为逐划分结果，`screen/` 保存短训练结果。

### 原始 NDP 的三因素消融

[独立实验脚本](tests/run_ndp_factorial.py) 比较原始维度与训练集 SVD、可学习 Embedding 与固定 One-hot、纯 NDP 与自适应 Ridge 融合。复用 [原始 NDP 配置](configs/yield_predict.yaml) 和模型类，使用 CPU 多进程。常规 train.py 和通用预测入口无需加载消融脚本。

```bash
# 小规模流程检查
python tests/run_ndp_factorial.py --smoke --workers 4

# 完整复现 41 个划分，再从逐行预测复算所有指标
python tests/run_ndp_factorial.py --workers 8
python tests/summarize_ndp_factorial.py
```

可用 `--phase select` 和 `--phase evaluate` 分开执行。默认目录为 `outputs/ablation/ndp_factorial`，短流程使用独立的 `smoke` 子目录。若只跑部分划分，可加 `--splits Halide_I Test1 --output outputs/ablation/ndp_subset`，汇总时传入相同的 `--output`。重复运行前请注意指定独立目录。

- **输入**　实验仅从 CSV 中读取反应物、分子条件和监督目标。保留 role-aware Morgan 的 12,294 维布局，产物块置零，重新计算差分和计数。常规训练使用的缓存不变。SVD 仅在本次训练行上拟合，中心化后最多保留 256 个非零主方向。无 SVD 组保留原始特征，训练时跳过恒零列的计算，在预测时补回这些列对第一层的贡献。
- **条件**　两组都只从训练集建词表，未见类别映射到缺失类别。One-hot 组用冻结单位矩阵，补零至 64 维，保留原输入层尺寸。Embedding 组学习同宽的向量。
- **划分**　Ahneman 的 13 个命名划分和 4 个配体划分按反应物分任务。另从 Rinehart、Neves、Nielsen 的 Random1 还原实验表，去掉重复行号，按分子身份留出催化剂、芳基、胺或碱，得到 24 个划分。这 24 个划分沿用原随机数据的整表打乱分批训练。所有测试集均按目标角色分子留出。每个划分按全部测试行计算一次 R²，最后对 41 项等权平均。
- **选择与评估**　每个外层训练集按目标分子身份做固定种子的分组留出，取最多五折中的第一折验证。早停只用内部验证 R²。选中轮次后，在内部训练行上用相同的指纹和独热条件拟合 Ridge，验证集上在 0.03、0.3、3、30 中选正则系数，并按最小平方误差计算限制在 [0,1] 的融合权重。全部组合冻结后用完整训练集重新拟合预处理、NDP 和 Ridge，测试预测不读取测试标签。消融脚本不使用原始 OOD 的 val=test 别名。
- **输出**　`selection.csv` 记录每个输入方案的训练轮次、Ridge 正则及权重。`factorial_means.csv` 给出八组指标，`paired_changes.csv` 给出固定其他因素的配对比较，`validation_selected.csv` 给出各划分仅根据内部验证所选的结果。子目录保存逐行的 NDP、Ridge 和融合预测。复现实验会重新训练，不保存模型权重。

## Perera/substrate 消融实验

tests/ablate.py 对 features、model、diffusion 和 training 做单因素筛选。实验配置保存在 outputs/suzuki_miyaura_perera/substrate/ablation 下，configs 包含数据准备配置和三个公共模型模板。每种方案使用独立目录，目录中的结果、图片和日志使用固定名称。

    python tests/ablate.py --phase screen --gpu 2 --workers 2
    python tests/ablate.py --phase refine --gpu 2 --workers 2

初筛为 28 组、每组 200 epoch，使用两次 Context 抽样、四个扩散样本选择 EMA 检查点；入选方案延长到 600 epoch，改用五次抽样、32 个扩散样本进行检查点选择和完整验证。切换评估预算时会重新评价已有检查点，避免混用两种口径的分数。中断后重跑命令会读取各方案的 last.ckpt、优化器和随机状态继续，已经完成且任务设置相同的方案会复用结果。

主指标是在 validation 上，将每个实验的可用重复预测先平均，再分别计算各底物任务、各 Context 档位的 R²，最后对任务和六档 Context 等权平均。档位为 [0, 1.25, 2.5, 5, 10, 20]，包含零 Context。Pooled R² 不参与选型。各方案固定相同的数据划分和 Context 种子；只在配置锁定后评价 test。

training.seed 可独立控制训练初始化和随机状态，不改变用于数据划分的顶层 seed。普通 train.py 的 val/r2 会在每个 Context 档位合并全部验证任务的实验行，统一计算 R²，不再平均任务 R²；多个 Context 档位的整体 R² 再等权平均。training.validation_aggregation 默认为 predictions，先按实验行合并重复预测，与独立评估一致；显式设置 metrics 时，先计算每次重复的整体 R²，再平均重复分数。进度条、早停、最佳检查点及 best_validation_r2 均使用这一口径。续训旧口径检查点时重置历史最佳分数和早停计数，从续训后的验证重新选择；历史检查点不会自动按新口径重新选型。

本次共比较 37 种训练配置，并对入选检查点增加 30 组采样/微调设置，完整验证排行榜包含 53 个候选（含历史参考和关闭微调对照）。最佳验证集平均 R² 为 0.6386，采用 DRFP-2048、hidden=128、5 层去噪器、cosine/x0、100 个扩散时间步、训练 Context 上限 16，以及推理时 2 步反向采样。公共 OOD 模板已更新；全局权重、冻结的选型记录及逐项结果见：

- `checkpoints/suzuki_miyaura_perera/substrate/ablation/config.yaml` 和 `best.ckpt`：已选模型及完整推理配置。
- `outputs/suzuki_miyaura_perera/substrate/ablation/REPORT.md`：实验设计、逐 Context 验证/独立测试结果及限制。
- `outputs/suzuki_miyaura_perera/substrate/ablation/leaderboard_full.csv`：同一完整评估口径的排序。

锁定后的独立测试六档平均 R² 从 0.7512 提高到 0.7554，主要收益来自零 Context；1.25%、2.5%、5% 档位下降。若只统计非零 Context，平均从 0.8012 降为 0.7712，不能将此结果解读为少量 Context 适应能力全面提高。选型只使用验证集，测试结果不再用于调参。

结构对照新增 model.context_y_scale（默认 1）和 model.context_layers（默认 0）：前者缩放干净 Context token 的产率输入，后者在其进入交叉注意力前增加 Context 自注意力编码层。默认设置的初始化、参数键和前向结果与修改前逐位一致。training.task_shift_std（默认 0）在非空 Context 的训练 episode 中，为 Context 和 Target 同时加一个高斯产率偏移并裁剪到 [0,1]，原始数据和评价标签保持不变。这些结构和增强对照均未超过选中的默认 Context 编码方案。

evaluation.matmul_precision 保存并恢复 PyTorch 的 float32 矩阵乘精度；本次消融和导出配置统一为 high。旧配置未设置该字段时保留原行为。复制其他配置复现实验时，应同时保持 Context 抽样、重复数、样本数、分批方式和数值精度一致。

design.json、protocol.json 记录实验设计，screen/leaderboard.csv 和 refine/leaderboard.csv 记录各阶段排序；trials/<方案>/seed_<训练种子>/ 下保存配置、检查点、训练曲线和逐 Context 验证指标。不同阶段的 Monte Carlo 预算不同，比较优劣时应使用同阶段表格。自定义组合、重复训练和参数复核可复用保存的 jobs.json：

    python tests/ablate.py --phase custom --jobs-file /path/to/jobs.json --gpu 2 --workers 2

## 已训练结果与复现

以下是配置整理前已完成的历史随机划分基准：Ahneman 的 3955 条可用实验，train/val/test=2769/593/593，seed=42。三个集合行号互不重叠；同一底物反应可以出现在不同集合。因此这是已知反应中新条件的评价，不代表新底物泛化性能。它们不是当前 OOD 配置的性能结果；复现评价需使用各运行保存的配置。

| 模型 | 独立测试 R² | MAE（产率百分点） | RMSE（产率百分点） |
|---|---:|---:|---:|
| 直接 y 扩散 | 0.9620 | 3.24 | 5.23 |
| x、y 联合扩散的前向查询 | 0.9532 | 3.77 | 5.81 |

    python -m src.general_yield_prediction --config checkpoints/buchwald_hartwig_ahneman/random/direct-y-benchmark/config.yaml --gpu 2
    python -m src.general_yield_prediction --config checkpoints/buchwald_hartwig_ahneman/random/joint-xy-benchmark/config.yaml --gpu 2

评价来自实际反向扩散的样本均值。各 Context 比例单独评价，禁止将不同信息量的查询混合成一个分数。产率统一为 [0,1]；显示为百分比时乘 100。

完整指标、选中条件及限制见 outputs/validation/REPORT.md。

## 生成反应条件

指定目标产率 90%，生成并排序候选：

    python -m src.recommend \
      --config checkpoints/buchwald_hartwig_ahneman/random/joint-xy-benchmark/config.yaml \
      --split test --task-index 0 --target-y 0.9 --num-candidates 512 --top-k 5 --gpu 2

random 拆分每个集合是一个全局任务，用 --core-row-id 指定该集合中某个实验的 source row ID，从而指定固定底物/产物。未指定时使用第一行的反应结构。不会读取该行的真实条件或真实产率作为生成依据。

省略 --target-y，可联合生成 (x,y)。--fixed 接受 JSON，例如固定某种 base，或在有连续变量的数据集中固定 temperature。类别名称必须与保存的词表一致。生成范围为训练中出现的类别；连续变量超出训练范围的候选会从 CLI 推荐中剔除。训练范围检查不代表已经验证化学兼容性。

输出严格区分：

- requested_yield：用户请求的目标产率，是条件约束。
- joint_sampled_yield：不指定目标时，联合模型生成的产率样本。
- predicted_yield / predicted_std：对生成的条件另做前向扩散得到的均值/标准差。

requested_yield 不能当作预测值或实际达到的产率。排序使用重新预测的产率，不读取实验标签。

--context-rows 可指定所选任务中已观测的实验行号；按催化剂等分组时允许 Context 来自同任务的不同底物反应。random 模式仍要求 Context 属于固定查询反应。当前已训练 random 模型仅使用 K=0；需要实验反馈适应时，应使用 OOD 配置重新训练带 Context 的模型。

## 逆向生成评价

`src/reaction_condition_recommendation.py` 对每个固定反应任务独立推荐和统计，默认写入 `outputs/reaction_condition_recommendation/`。每张图一列代表一个任务，列标题和表格使用反应物/固定条件的化学名称，不对不同反应任务取平均。置信区间来自同一任务内的 Context/生成重复 bootstrap。

    python -m src.reaction_condition_recommendation \
      --config checkpoints/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/config-joint.yaml --gpu 2

    python -m src.reaction_condition_recommendation \
      --replot --output-dir outputs/reaction_condition_recommendation

也支持直接运行 `python src/reaction_condition_recommendation.py`。`--task-names names.json` 可覆盖任务名称。保留候选池、观测、生成候选、推荐明细、按 episode/任务统计、带置信区间的汇总和随机基线统计；`evaluation_config.json` 单独记录参数和来源，移除了重复打包配置及汇总表的 metrics.json。

七组 PNG/PDF 分别比较实测产率、成功率、Hit@K、Best yield@K、Context 消融、目标产率控制和生成质量。Random、CDNP-Joint 与 Oracle 使用相同实验预算。推荐排序确定后才查阅隐藏产率；类别条件精确匹配，连续条件按训练统计标准化后在给定容差内投影到实测网格。匹配覆盖率和未填满预算一起报告；离线指标评估的是匹配到的实测条件，不能据此宣布未测条件已达到目标产率。

## 检查与连续条件实验

    python -m unittest discover -s tests -v
    python tests/validate_synthetic.py --device cuda

单元测试覆盖扩散公式、精确类别后验、已知字段保持、目标标签隔离、Context 顺序、随机状态保持、固定指纹的条件隔离，以及 checkpoint 恢复和原目录写入保护。

合成实验对训练/验证/测试使用独立的连续条件与类别条件，并用解析函数评价新生成条件。高目标生成的真实函数均值为 94.8%，无条件生成为 40.9%；它验证连续条件反推能力，不能替代真实化学实验。

目前产率样本的区间覆盖率偏低，不能把输出标准差解释为已校准的实验置信度。

## 论文和实现关系

- NDP：采用直接对产率去噪、共享联合去噪网络及目标产率条件生成的思路，参照第 6.3 节和附录图 8。
- DANP：借鉴干净 Context、带噪辅助 Context 及任务掩码；辅助 Context 在训练和推理时都仅从当前带噪状态构建。
- 类别条件采用离散扩散，连续变量采用高斯扩散。这是针对化学条件的改造，并非两篇论文的逐项复现，也不宣称满足完整的随机过程边缘一致性。

详细公式、来源代码链接及差异见 docs/MODEL_NOTES.md。
