# Direct / Joint Neural Diffusion Processes for reaction yields

本目录已改为直接产率扩散，并支持混合类型的条件—产率联合扩散。原始项目 /home/hongyuyang_cluster/project/NDP 保持不变。

## 目录与入口

```text
train.py                         训练命令行入口
evaluate.py                      评估、导出指标和图片的入口
evaluate_joint.py                联合扩散的离线条件发现评估入口
src/
  recommend.py                   条件生成与推荐入口
  features/                      RXNFP、DRFP、Morgan 和特征缓存
  models/                        模型、注意力、扩散及 Context 微调
  data/
    dataset.py                   数据读取、预处理、任务划分与 DataModule
    uspto.py                     USPTO grams/subgrams 的分词 SMILES 和产率适配
  metrics/
    regression.py                R²、误差及不确定性指标
    reporting.py                 重复预测汇总和评估图片
  util/                          配置读写、随机种子、路径、文件命名和 CUDA 启动配置
  workflow.py                    配置/数据/模型加载、训练 epoch、验证和采样评估
```

原 runtime.py、training.py、evaluation.py 和 workflow.py 的公共流程已合并至 `src/workflow.py`；它同时服务训练和推理。根目录保留三个命令行入口，指标与绘图实现在 `src/metrics`。公共流程不导入命令行脚本，训练验证与独立评估共享采样协议及重复预测汇总。

项目使用 Python 命名空间包，不创建 `__init__.py` 或 `__main__.py`；导入直接指向具体模块，例如 `src.data.dataset`、`src.models.model`。CUDA 启动设置先于 PyTorch 导入执行，后续目录约定记录在 `AGENTS.md`。

推荐入口支持 `python src/recommend.py` 和 `python -m src.recommend` 两种方式。数据检查入口为 `python -m src.data.dataset --config configs/ndp_yield_task.yaml`，同样会生成所需划分和特征。数据文件使用下文的统一目录规则。下文提及的旧诊断工具和 `docs/` 补充文档未包含在当前目录中。

## 两种模式

| 配置 | 扩散对象 | 划分与查询 |
|---|---|---|
| configs/ndp_yield_random.yaml | 产率 y | 随机划分；给定完整条件 x，生成产率样本，关闭 Context |
| configs/ndp_yield_task.yaml | 产率 y | 任务划分；使用同一任务的少量 Context 实验预测产率 |
| configs/ndp_joint.yaml | 类别条件、连续条件、产率 | 仅任务划分；前向预测、给定目标产率生成条件、联合生成 (x,y) |

configs 目录仅保留这三个 YAML。每个配置包含完整的 features 设置，无需加载独立特征配置文件；列表统一写为行内形式，例如 split_ratios: [0.7, 0.15, 0.15]。训练保存的 config.yaml 也使用相同列表格式。

两个 task 配置默认按底物划分，可修改 data.split_method 为 catalyst 等任务分组；联合扩散的新训练会拒绝 random 划分，包括命令行 --mode joint 覆盖。已保存的历史 joint/random 模型仍可读取和评价。

旧的 mean/residual/joint 训练阶段已移除；这里的 joint 指 x、y 联合扩散。

没有独立均值预测器，没有 y-mu 残差构造，也没有采样结束后的均值重居中。默认输出头直接估计干净的标准化产率/连续条件（x0 参数化），经反向扩散恢复样本；也支持 epsilon 和 v 参数化。最终产率样本的均值是点预测。

## 环境及训练

当前机器可直接使用：

    conda activate test
    cd /home/hongyuyang_cluster/project/NDP

依赖见 requirements.txt。data.representation 可选 RXNFP、DRFP、Role-aware Morgan；当前三个模板都使用 DRFP，task 产率配置经 Perera/substrate 消融选择，使用完整反应特征（include_conditions: true）。joint 必须设置 features.inputs.include_conditions: false，不能让待生成条件进入固定指纹。yield 模式的 x 全部已观测，可以合法使用完整反应指纹；修改特征设置后需要重新训练并使用新的特征缓存，不能直接配合旧检查点推理。

训练从 train 数据更新参数，按 val 选择 EMA checkpoint；validation 比例非零时 val 独立划分，为零时按下述规则复用训练子集。不使用 test 选模型：

    python train.py --config configs/ndp_yield_random.yaml --gpu 2 --run-name my-yield-random
    python train.py --config configs/ndp_yield_task.yaml --gpu 2 --run-name my-yield-task
    python train.py --config configs/ndp_joint.yaml --gpu 2 --run-name my-joint

training.max_epochs 控制训练总轮数，training.check_val_every_n_epoch 控制每隔多少轮验证，与原项目同名；最后一轮总会验证。当前分别为：random 产率 500 轮/每 25 轮验证，task 产率 100 轮/每 100 轮验证，joint 1500 轮/每 50 轮验证。task 的 100 轮来自本次最多 600 轮训练中的验证集选择，不能直接推广为其他数据集的最佳轮数。旧配置中的 validate_every_n_epochs 仍可读取。

训练与验证在同一行动态刷新进度条，显示 epoch、当前批次、train/loss、val/r2 和最佳 R²，不逐轮打印日志。training.enable_progress_bar: false 可关闭进度条。training.patience 按验证次数计算早停，默认 50；null 关闭早停。模型选择仍使用 EMA 模型的验证 R²。

日志沿用原项目的 logging.wandb 配置，默认 enabled: false；关闭时不生成本地训练日志文件。需要 W&B 时设为 true，可设置 project、name、mode 等字段；--no-wandb 强制关闭。training.log_every_n_steps 控制记录频率。

random 的一个 epoch 会打乱并遍历所有训练行，按 max_target_points 分块；task 的一个 epoch 会打乱并遍历所有训练任务，每个任务随机抽取一次互斥的 Context/Target episode。task_batch_size 控制一次更新累积多少个行块或任务 episode；尾批保留。任务中的 Target 仍限制为 max_target_points，并非每轮遍历该任务的全部实验。

--max-epochs（也可写 --epochs）覆盖训练总轮数；--cpu 使用 CPU。--fast-dev-run 只运行一个截断的 epoch，最多两次更新后验证，并关闭 W&B。--rebuild-features 强制重新生成特征；--init-checkpoint 使用兼容的直接扩散权重初始化新运行。diffusion.steps 是扩散时间步数，与训练 epoch 独立。

恢复时传入对应运行保存的配置；--max-epochs 包含已经完成的轮数：

    python train.py --config checkpoints/buchwald_hartwig_ahneman/substrate/config-my-joint.yaml \
      --resume --max-epochs 2000 --gpu 2

权重直接保存在 checkpoints/<dataset>/<split_method>/，--run-name my-joint 对应 best-my-joint.ckpt、last-my-joint.ckpt、config-my-joint.yaml、best-my-joint.yaml。无名称时使用 best.ckpt 等基础名称，已占用则自动使用 -v1、-v2；显式同名运行禁止覆盖。--output-dir 和 --checkpoint-dir 可覆盖各自目录。评估结果、推荐结果和数据摘要使用固定名称，新结果直接覆盖同一输出目录中的同名文件；检查点和训练配置仍保留版本管理。

每次验证保存 last 权重，分数提高时保存 EMA best 权重。last 记录 epoch、累计 step、优化器、EMA、随机状态、早停计数和启用时的 W&B run ID，恢复后继续计数。数据摘要和 preprocessing 元数据保存在输出目录，默认不写 history.json 或 CSV 训练日志。旧目录式运行仍可使用保存的配置和 --resume 恢复，也支持 --resume /path/to/last.ckpt 显式路径。历史 step 配置仍可评价，继续训练需改用 epoch 字段；旧直接扩散 checkpoint 没有 epoch 记录时保留累计 step，从 epoch 0 开始新阶段计数。旧残差权重不能用于当前模型。

所有 CLI 的 checkpoint、输出及特征缓存写入路径必须位于本项目目录。原始数据集只读。

## 数据划分与少量 Context

所有已注册数据集都在训练、评估或数据检查首次加载时自动导出所需的 train/val/test CSV，并按需生成特征。
已有的划分 CSV 保留，只补齐缺失的阶段文件；三份 CSV 都存在时跳过 CSV 构造和写入。
需要重新导出或改变同一种 split_method 的 seed、划分比例等设置时，请先删除对应的三份 CSV。
数据目录统一为以下布局；`val` 表示 validation：

```text
data/<dataset>/
  <split_method>_train.csv
  <split_method>_val.csv
  <split_method>_test.csv
  drfp/drfp_embeddings_train.pt
  drfp/drfp_embeddings_val.pt
  drfp/drfp_embeddings_test.pt
  rxnfp/rxnfp_embeddings_<stage>.pt
  role_aware_morgan/role_aware_morgan_embeddings_<stage>.pt
```

CSV 仅保存 `reactants`、`product`、数据中已有的条件列以及归一化到 [0,1] 的 `yield`。
条件包括 reagent、catalyst、ligand、base、solvent、additive，以及已有的 temperature、time 等连续条件；
没有独立角色标注的其他反应助剂保存在可选的 `agents` 列。反应物和产物使用 SMILES。
原始编号、来源、预计算特征、任务编号、聚类和划分标记不会写入这些 CSV；行对应关系保存在特征文件内部。

每种特征目录保存当前使用划分的三份 embedding，文件内部校验特征设置、划分方法、随机种子和实验行对应关系。
有效缓存直接复用，不重新编码或覆盖文件；缺失、损坏、不兼容或显式指定 `--rebuild-features` 时才更新。
切换划分或 seed 时重新组织已有向量；修改特征设置或分子输入时重新生成不兼容的向量，避免同名文件误用旧数据。
删除 `data/` 下的文件后，下次加载会从原始数据重新生成，不需要提前生成所有数据集或特征。

### USPTO grams / subgrams

支持 `data.dataset: uspto_grams` 和 `data.dataset: uspto_subgrams`，也接受 `USPTO (grams)`、`USPTO (subgrams)` 名称。使用 `configs/ndp_yield_random.yaml`，只需把其中的 `data.dataset` 改成对应名称，其余特征与训练设置仍可自行调整，无需增加配置模板。

原始预划分文件保存在 `/home/hongyuyang_cluster/dataset/USPTO_yields/` 下，与可清理的项目 `data/` 目录分开：

| 数据集 | 原始目录（USPTO_yields 下） | 产率列（原值为百分数） | train / val / test 行数 |
|---|---|---|---|
| uspto_grams | uspto_grams | calc_yield_above | 118571 / 39524 / 39524 |
| uspto_subgrams | uspto_subgrams | calc_yield_below | 181224 / 60408 / 60408 |

两个数据集均沿用原项目的预划分文件加载流程，直接使用各自目录的 `train.csv`、`val.csv`、`test.csv`，不会再次随机划分。`split_method` 使用 `random`，关闭 Context 和微调；`split_ratios` 在这两个数据集上不起作用，即使 validation 配为 0，也使用已有的独立 `val.csv`。文件内的 `random_split`、`time_split` 列属于元数据，不覆盖文件划分。需要替换来源时可显式设置 `paths.predefined_split_files` 的 train、val、test 路径。

适配器去掉 `tokenized_reactants_inputs` 中的分词空格，与 `products`（缺少该列时使用 `tokenized_products_inputs`）组成完整反应 SMILES。产率始终除以 100，例如 0.8% 对应 0.008；`mass_norm_above/below`、另一列产率和专利元数据不进入模型。原始字符串编号保存在 `source_id`，内部使用跨三个文件唯一的整数 `source_row`。

原始表中存在少量 RDKit 无法解析的 SMILES。默认 `data.invalid_smiles: drop`，跳过对应实验、发出提示，并在训练输出的 `data_summary.json` 中通过 `source_preprocessing` 记录分集合数量和全部被排除的原始编号；不修改原始 CSV，不重新编号其余实验，也不改动它们的集合归属。设置 `data.invalid_smiles: error` 可在发现坏样本时立即报错。上表为原始行数，实际训练行数以数据摘要为准。

这些表没有单独标注催化剂、碱、溶剂、温度等条件字段；反应物混合物作为已观测的分子输入保留。目前支持直接扩散预测产率，不支持用这两个表直接训练条件联合生成或按催化剂等字段划分，需先补齐相应的条件标注。RXNFP、DRFP 和 Morgan 沿用公共特征流程；第一次训练会自动生成所需的三个划分 CSV 和特征缓存。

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

可从三个公共模板生成配置；以下设置保留全部 888 个底物对任务，包括不足 10 条的任务：

```bash
python - <<'PY'
from pathlib import Path
import yaml
from src.util.utils import save_config

config = yaml.safe_load(Path("configs/ndp_yield_task.yaml").read_text())
config["data"].update(dataset="buchwald_hartwig_neves", min_task_size=1)
config["logging"]["wandb"]["name"] = "buchwald_hartwig_neves.substrate.yield"
path = Path("outputs/buchwald_hartwig_neves/config-yield-task.yaml")
save_config(config, path)
PY
python -m src.data.dataset --config outputs/buchwald_hartwig_neves/config-yield-task.yaml --cpu
python train.py --config outputs/buchwald_hartwig_neves/config-yield-task.yaml --gpu 2 --run-name neves-yield
```

`data.representation` 可选 `drfp`、`rxnfp`、`role_aware_morgan`，训练自动生成相应特征缓存。
`data.split_method` 可选 `substrate`、`reaction`、`catalyst`、`base`、`solvent`、`random` 或自定义 `task`；
固定 seed 下生成可复用的 train/val/test，原始 CSV 行号在筛选后保持不变。
划分导出位于 `data/buchwald_hartwig_neves/<split_method>_{train,val,test}.csv`，
仅包含 JNJ 数据的 `reactants`、`product`、`catalyst`、`base`、`solvent` 和 `yield`。
特征位于 `data/buchwald_hartwig_neves/<representation>/<representation>_embeddings_<stage>.pt`。
默认比例 [0.7,0.15,0.15] 按完整任务划分，实验行比例随任务大小变化。
在 seed=42、substrate、min_task_size=1 时，train/val/test 分别为 622/133/133 个任务，
对应 7,958/1,475/1,895 条实验，三个集合互不重叠。
显式保留模板中的 `min_task_size: 10` 会进一步过滤小任务；需要全部记录时设为 1。
联合条件/产率训练使用 `configs/ndp_joint.yaml` 作模板，同样修改 dataset 和 min_task_size；
保持 `features.inputs.include_conditions: false`。随机产率训练使用 random 模板。

适配和文件布局回归检查：`python -m unittest discover -s tests -p 'test_*.py'`。
文件布局检查使用临时小样本覆盖全部数据集和三种特征，不生成全量数据。

### 常规任务划分

data.split_method 支持 random、substrate、reaction、catalyst、ligand、base、solvent、additive、reagent、task。
所选分组列必须存在于数据中。分组方式不再改变模型要预测的条件列，也不改变逐行分子结构输入。

- random：按实验行划分，始终关闭 Context。
- 其他方式：按完整任务划分；正常 train/val/test 的任务互不重叠。默认启用 Context，也可以显式设置 use_context: false。
- task：按 data.task_fields 指定的一列或多列组合分组，例如 task_fields: [catalyst, base]。

按催化剂划分时，修改 configs/ndp_yield_task.yaml 或 configs/ndp_joint.yaml 中相应字段：

    data:
      dataset: buchwald_hartwig_rinehart
      split_method: catalyst
      split_ratios: [0.7, 0.0, 0.3]
      use_context: true
      context_percentages: [0, 5, 10, 20]
      min_context: 1

    training:
      validation_context_percentages: [0, 5, 10, 20]

context_percentages 是一个任务内作为已观测监督的实验比例。训练 episode 先抽取 (x_C,y_C)，再预测与其互斥的 Target；验证和测试也只向模型提供所选 Context 的真实产率，不读取未知 Target 的产率。可以直接通过 model.sample_task(task, context_indices, target_indices, ...) 指定少量已有实验。
同一催化剂任务可以包含多个不同底物/产物；这些实验各自保留完整的固定反应结构。

### 推理时用 Context 做 finetune

task 产率配置和 joint 配置默认开启 evaluation.finetune；random 和 use_context: false 强制关闭。
新配置使用 model.yield_head: mlp，产率头为 Linear(hidden,hidden) → GELU → Linear(hidden,1)。hidden=128 时，与原 RDNP 的适应 MLP 一样有 16,641 个参数。它直接预测扩散状态中的产率分量，与连续条件/类别输出头独立，没有额外均值或残差分支。流程为：

1. 每个任务、每组 Context 单独复制模型，冻结结构编码器、注意力、连续条件输出和类别输出。
2. 只读取 Context 的真实产率，按 finetune_objective 缓存冻结特征，再用检查点对应的 x0 / epsilon / v 目标更新整个两层产率 MLP。denoising 使用 16 个分层时间的 q(y_C) 特征；trajectory 使用从随机噪声对 Context 条件运行反向扩散得到的各步特征；prediction 只使用该轨迹最后一步的特征。后两种不会把真实 Context 产率作为查询的初始带噪输入。
3. 用这个临时模型对未知 Target 做完整反向扩散；整组 Context 只适应一次，再分批生成样本。原始权重、梯度、训练模式和随机状态不因适应而改变。Context 为空时直接跳过。

可以选择朝预训练 MLP 参数的 L2 约束，损失加上 `finetune_prior_strength * (hidden_dim + 1) / context_size * ||head - pretrained_head||²`，0 关闭。本次 Perera task 配置经过独立验证，选用以下设置；joint 保留 100 步、0.001 学习率、0 先验的 trajectory 设置，需要单独验证。

```yaml
evaluation:
  finetune: true
  finetune_steps: 100
  finetune_lr: 0.001
  finetune_prior_strength: 0.001
  finetune_objective: denoising
```

这里的 finetune_steps 是推理时局部优化器的更新次数，与 training.max_epochs 独立。训练验证和独立测试均读取这些参数，EMA 权重被冻结时也可以适应；Target 标签只在预测结束后计算指标。training.validation_draws 控制验证的 Context 抽样次数，当前 task 为 5。此功能适用于 yield 和 joint 模型的前向产率查询。src/recommend.py 也使用适应后的产率头给候选条件评分；连续条件和类别输出头保持冻结。

旧线性头检查点仍可加载，缺少 model.yield_head 时按旧结构恢复，保留其原线性适应方式；它不会自动获得新 MLP。新 MLP 和完整反应特征需要重训。旧运行配置没有 finetune 字段时保持关闭，可显式开启并指定独立输出目录，保留已有结果：

    python evaluate.py \
      --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml \
      --finetune --finetune-steps 100 --finetune-lr 0.001 \
      --output-dir outputs/suzuki_miyaura_perera/substrate/finetune-eval --gpu 2

`--no-finetune` 关闭适应；`--finetune-prior-strength` 可覆盖约束强度；`--finetune-objective denoising` 使用传统 q(y_true) 去噪适应做对照。src/recommend.py 支持相同参数，Context 仍通过 --context-rows 指定已观测实验行。
直接调用时传入 `model.sample_task(task, context_indices, target_indices, num_samples=32, finetune=True)`。
未显式传入的微调步数、学习率、先验和目标从检查点 evaluation_cfg 恢复；命令行参数或 API 显式参数可覆盖。

本次已重训并导出的 Perera task 模型使用以下保存配置；线性头的历史配置和检查点仍保留：

    python evaluate.py \
      --config checkpoints/suzuki_miyaura_perera/substrate/ablation/config.yaml --gpu 2

该运行的产率头有 16,641 个可适应参数，纯产率模式关闭带噪辅助 Context，以保持 Context 与 Target 查询特征的批次行为一致。训练每任务最多监督 384 条 Target、Context 上限 16；该上限仅控制训练 episode，不限制推理时的 Context 数量。训练对照还支持 training.terminal_yield_loss_weight，在同一个去噪器上额外加权最高噪声步的产率损失，默认 0；本次选中模型未启用此项。它不创建独立均值或残差分支。

可用 tests/benchmark_finetune.py 在相同检查点、相同 Context/Target 划分及采样种子下做开关对照；先用 val 选择参数，再固定参数评价 test。例如：

    python tests/benchmark_finetune.py \
      --config checkpoints/suzuki_miyaura_perera/substrate/config.yaml \
      --split val --repeats 3 --output-dir outputs/validation/finetune/val-new --gpu 2

finetune 不能保证每个任务和每次 Context 抽样均改善，也不能单独解决预测区间过窄的问题。应根据独立验证集决定是否开启及约束强度。

split_ratios 的 validation 为 0 时：

1. 先按给定比例划分 train 和 test，训练集合保留不变。
2. random 模式从训练行中随机抽取 10% 作 validation；任务模式从训练任务中随机抽取 10%，保留完整任务。
3. 数量按 round 取整，至少一个抽样单位；任务大小不同时，验证实验行数不一定恰好等于训练行数的 10%。抽样由 seed 固定。
4. validation 与 train 重叠，test 仍独立。验证分数不是独立泛化评价；需要独立验证时设置非零 validation 比例。

例如 [0.7,0,0.3] 的名义比例记录为 train=0.7、validation=0.07、test=0.3，三者相加超过 1 是因为复用了训练数据。
data_summary.json 会记录 validation_source、validation_sampling_unit、实际行数及集合重叠行数。

## 评估输出与图片

evaluate.py 按原项目的口径输出：先按任务、Context 比例和实验 row_id 合并各次重复的预测，对可用重复的预测均值再取平均，然后重新计算 R²、MAE、RMSE 等指标。不会直接把 n 次的 R² 取平均作为主结果。每次重复内部的 Context 抽样、固定 Target、随机种子、微调和反向扩散保持原流程。

    python evaluate.py \
      --config checkpoints/suzuki_miyaura_perera/substrate/ablation/config.yaml \
      --repeats 5 --gpu 2

`--repeats` 覆盖 evaluation.repeats；不指定时读取配置。当前消融导出配置的 repeats 为 5、num_samples 为 32。不同重复的 Target 可以不同，因此每个实验只合并它实际作为 Target 时得到的预测；predictions.csv 的 n_repeats 记录实际合并次数。所有 Context 档位在同一次重复内仍共享最大 Context 的补集作为 Target。

评估文件名不附加运行名或 -v1、-v2 后缀，例如所有运行均写 metrics_summary.csv，并直接覆盖同一输出目录中的旧文件。验证集评估放在 val 子目录。文件包括：

- metrics_by_task_context.csv：逐任务、逐 Context、逐次重复的原始指标。
- metrics_summary.csv：合并重复预测后重新计算的每任务、每 Context 指标，也是终端最后展示的主结果。
- predictions.csv：合并后的实验级真实值、预测均值、标准差、区间和实际重复数。
- contexts.csv：每次重复实际使用的 Context 实验行号、条件与观测产率。
- evaluation_metadata.json：检查点、配置、随机种子、聚合口径、聚合后指标和逐次指标均值。
- predicted_vs_true.png：每行一个任务、每列一个 Context 比例的真实值—预测值散点图，标注 R² 和 MAE；超过八个任务时继续分页。
- context_size_vs_error.png：各任务的 MAE、RMSE 随 Context 比例变化的曲线。
- uncertainty_vs_context_size.png：预测标准差随 Context 比例变化的曲线。

标准差和区间按原项目使用各次扩散样本的经验混合分布计算，包含单次扩散和 Context 选择之间的变化，区间水平读取 evaluation.interval_level。metrics.csv、metrics.json 和 yield_predictions.png 保留为对应新汇总表、元数据和首张散点图的兼容输出。这里只调整评价汇总和展示，没有引入均值预测器、残差扩散或采样后的均值校正。

## Perera/substrate 消融实验

tests/ablate.py 对 features、model、diffusion 和 training 做单因素筛选。实验配置保存在 outputs/suzuki_miyaura_perera/substrate/ablation 下，configs 仍只保留三个公共模板。每种方案使用独立目录，目录中的结果、图片和日志使用固定名称。

    python tests/ablate.py --phase screen --gpu 2 --workers 2
    python tests/ablate.py --phase refine --gpu 2 --workers 2

初筛为 28 组、每组 200 epoch，使用两次 Context 抽样、四个扩散样本选择 EMA 检查点；入选方案延长到 600 epoch，改用五次抽样、32 个扩散样本进行检查点选择和完整验证。切换评估预算时会重新评价已有检查点，避免混用两种口径的分数。中断后重跑命令会读取各方案的 last.ckpt、优化器和随机状态继续，已经完成且任务设置相同的方案会复用结果。

主指标是在 validation 上，将每个实验的可用重复预测先平均，再分别计算各底物任务、各 Context 档位的 R²，最后对任务和六档 Context 等权平均。档位为 [0, 1.25, 2.5, 5, 10, 20]，包含零 Context。Pooled R² 不参与选型。各方案固定相同的数据划分和 Context 种子；只在配置锁定后评价 test。

training.seed 可独立控制训练初始化和随机状态，不改变用于数据划分的顶层 seed。training.validation_aggregation: predictions 使普通 train.py 的验证也采用先合并重复预测再评分的口径；不配置时保留原先的逐次指标均值。

本次共比较 37 种训练配置，并对入选检查点增加 30 组采样/微调设置，完整验证排行榜包含 53 个候选（含历史参考和关闭微调对照）。最佳验证集平均 R² 为 0.6386，采用 DRFP-2048、hidden=128、5 层去噪器、cosine/x0、100 个扩散时间步、训练 Context 上限 16，以及推理时 2 步反向采样。公共 task 模板已更新；全局权重、冻结的选型记录及逐项结果见：

- `checkpoints/suzuki_miyaura_perera/substrate/ablation/config.yaml` 和 `best.ckpt`：已选模型及完整推理配置。
- `outputs/suzuki_miyaura_perera/substrate/ablation/REPORT.md`：实验设计、逐 Context 验证/独立测试结果及限制。
- `outputs/suzuki_miyaura_perera/substrate/ablation/leaderboard_full.csv`：同一完整评估口径的排序。

锁定后的独立测试六档平均 R² 从 0.7512 提高到 0.7554，主要收益来自零 Context；1.25%、2.5%、5% 档位下降。若只统计非零 Context，平均从 0.8012 降为 0.7712，不能将此结果解读为少量 Context 适应能力全面提高。选型只使用验证集，测试结果不再用于调参。

结构对照新增 model.context_y_scale（默认 1）和 model.context_layers（默认 0）：前者缩放干净 Context token 的产率输入，后者在其进入交叉注意力前增加 Context 自注意力编码层。默认设置的初始化、参数键和前向结果与修改前逐位一致。training.task_shift_std（默认 0）在非空 Context 的训练 episode 中，为 Context 和 Target 同时加一个高斯产率偏移并裁剪到 [0,1]，原始数据和评价标签保持不变。这些结构和增强对照均未超过选中的默认 Context 编码方案。

evaluation.matmul_precision 保存并恢复 PyTorch 的 float32 矩阵乘精度；本次消融和导出配置统一为 high。旧配置未设置该字段时保留原行为。复制其他配置复现实验时，应同时保持 Context 抽样、重复数、样本数、分批方式和数值精度一致。

design.json、protocol.json 记录实验设计，screen/leaderboard.csv 和 refine/leaderboard.csv 记录各阶段排序；trials/<方案>/seed_<训练种子>/ 下保存配置、检查点、训练曲线和逐 Context 验证指标。不同阶段的 Monte Carlo 预算不同，比较优劣时应使用同阶段表格。自定义组合、重复训练和参数复核可复用保存的 jobs.json：

    python tests/ablate.py --phase custom --jobs-file /path/to/jobs.json --gpu 2 --workers 2

## 已训练结果与复现

以下是配置整理前已完成的历史随机划分基准：Ahneman 的 3955 条可用实验，train/val/test=2769/593/593，seed=42。三个集合行号互不重叠；同一底物反应可以出现在不同集合。因此这是已知反应中新条件的评价，不代表新底物泛化性能。它们不是当前 task 配置的性能结果；复现评价需使用各运行保存的配置。

| 模型 | 独立测试 R² | MAE（产率百分点） | RMSE（产率百分点） |
|---|---:|---:|---:|
| 直接 y 扩散 | 0.9620 | 3.24 | 5.23 |
| x、y 联合扩散的前向查询 | 0.9532 | 3.77 | 5.81 |

    python evaluate.py --config checkpoints/buchwald_hartwig_ahneman/random/direct-y-benchmark/config.yaml --gpu 2
    python evaluate.py --config checkpoints/buchwald_hartwig_ahneman/random/joint-xy-benchmark/config.yaml --gpu 2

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

--context-rows 可指定所选任务中已观测的实验行号；按催化剂等分组时允许 Context 来自同任务的不同底物反应。random 模式仍要求 Context 属于固定查询反应。当前已训练 random 模型仅使用 K=0；需要实验反馈适应时，应使用 task 配置重新训练带 Context 的模型。

## 逆向生成评价

`evaluate_joint.py` 对每个固定反应任务独立推荐和统计，全部 CSV/JSON 与七组 PNG/PDF 集中保存在 `outputs/joint_evaluation/`。每张图一列代表一个任务，列标题和表格使用反应物/固定任务条件的化学名称，不对不同任务取平均。置信区间来自同一任务内的 Context/生成重复 bootstrap。已有结果可用 `--replot --output-dir outputs/joint_evaluation` 直接重绘，无需重新采样；`--task-names names.json` 可覆盖任务名称。完整示例见 [docs/EVALUATE_JOINT.md](docs/EVALUATE_JOINT.md)。

    python tests/benchmark_inverse.py \
      --config checkpoints/buchwald_hartwig_ahneman/random/joint-xy-benchmark/config.yaml \
      --draws 512 --repeats 3 --assert-quality --gpu 2

每个反应进行三次生成，每次生成 512 组条件；最多选择 5 个与测试池精确匹配的不同组合。候选按独立前向预测排序，选完后才查阅实测产率。随机基线使用相同实验预算，重复抽样 2000 次。

该脚本同时报告高目标、低目标和无条件生成的实测产率，帮助区分逆向生成的贡献和后续排序的贡献。数据集外组合没有真实产率，不能离线宣布成功；精确匹配覆盖率会一起记录。此脚本只适用于全类别条件；连续条件需使用实验或可信仿真作为评价 oracle。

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
