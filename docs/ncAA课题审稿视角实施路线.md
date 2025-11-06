# 🧪 ncAA课题审稿视角实施路线评估

**角色假设**: 独立审稿人（NeurIPS/ICLR等级）在收到项目材料时，对研究动机、数据有效性、方法创新与实证力度的综合要求与评估意见。

---

## 1. 审稿人首要关注
- **问题定义清晰**: 需明确目标为“非标准氨基酸肽的性质预测（如渗透性/亲和力）”，并说明该任务在药物设计中的价值。
- **数据可靠性**: 标签来源、清洗流程、训练/验证/测试划分需可复现，且剔除相同分子在不同拆分中的泄漏。
- **与SOTA对比**: 基线模型（RF、XGBoost、ChemBERTa、GNN）必须齐全，同时呈现统计显著性分析。
- **方法创新实证**: 仅有概念描述不足，需展示蒸馏—适配—微调全流程的实测提升，并给出特征贡献与误差分析。
- **可解释性与稳健性**: 对关键决策（某类修饰、官能团）给出模型解释；对小样本与噪声场景表现进行验证。

---

## 2. 数据与证据准备
- **data/eval 清单**: 该目录包含全部下游验证用的原始数据与可视化产物，详情与划分策略见下文《data/eval 数据清单与划分建议》。
- **标签修复与质检**: 基于 `nc-CPP.csv`、`c-binding.csv` 等原始文件回填标签，输出 `fix_labels.py`、`validate_split.py`，附上缺失率、异常值报告。
- **配对语料构建**: 为标准氨基酸肽生成“序列 ↔ SMILES”映射，形成蒸馏阶段的联合语料（记录失败率与过滤规则）。
- **ncAA 知识整理**: 从 `entries.csv` 提取修饰类别、功能注释、实验环境，形成结构化特征；必要时补充手工整理的修饰词典。
- **数据文档化**: 在 `docs/` 中提供数据来源、处理脚本、统计摘要表，以防审稿人质疑数据质量。

---

## 3. 方法路线建议
### 3.1 基线打底（Phase 0）
**目标**: 面向最新清洗后的 13,261 条高质量样本（ncAA 主任务 7,620，标准 AA 辅助 5,641），构建统一、可复现、指标全面的基线评估体系，为后续蒸馏与多模态模型提供可靠对照。

- **目录与代码框架**: 所有基线相关 artefact 统一归档至 `/root/private_data/aa_peptide/student/teacher/base/`，推荐结构如下：
  - `scripts/`
    - `prepare_features.py`：读入 `teacher/data/splits/`，生成并缓存特征。
    - `train_baselines.py`：统一训练入口，支持多模型、多任务自动调度。
    - `evaluate_baselines.py`：汇总测试集表现、显著性检验、可视化导出。
    - `models/` 子目录：包含 `base_model.py`（定义 `BaseBaselineModel` 接口）及 `rf.py`、`xgboost.py`、`lightgbm.py`、`mlp.py`、`gin.py`、`kernel_ridge.py` 等具体实现。
  - `configs/`：Hydra/TOML 配置文件，覆盖任务（regression/classification）、特征集合、模型超参、随机种子、评估指标等。
  - `cache/`：特征矩阵、标准化器、PyG 图数据缓存。
  - `artifacts/`：训练后模型权重、超参快照（按模型/种子分目录）。
  - `results/metrics/`、`results/figures/`、`results/diagnostics/`：指标表、图像、误差分析。
  - `logs/`：所有运行日志与 manifest（记录时间、git hash、conda/pip 依赖）。

- **特征工程与缓存**:
  - 严格使用 `/root/private_data/aa_peptide/student/teacher/data/splits/` 中的 train/val/test 文件；特征拟合仅基于训练集，保存 scaler/encoder 至 `base/artifacts/preprocessors/`。
  - 输出：
    - `/root/private_data/aa_peptide/student/teacher/base/cache/ncaa_features_{split}.parquet`
    - `/root/private_data/aa_peptide/student/teacher/base/cache/aa_features_{split}.parquet`
    - 图模型用 PyG 数据：`base/cache/pyg/ncaa_{split}.pt` 等。
  - 特征类型：
    - RDKit 理化 descriptors、Morgan 指纹（PCA/UMAP 降维）、拓扑统计量。
    - 修饰类别 one-hot、序列长度/电荷、实验来源标签。
    - 选配嵌入：ProtBERT/ESM 序列 embedding、ChemBERTa SMILES embedding（需预先离线缓存，避免重复计算）。
  - `prepare_features.py` 在运行时自动记录缺失、异常样本到 `/root/private_data/aa_peptide/student/teacher/base/logs/feature_warnings.json`，并引用 `teacher/data/logs/invalid_smiles_dropped.csv`。

- **统一模型接口与任务划分**:
  - `BaseBaselineModel` 需实现 `fit`, `predict`, `predict_proba` (分类), `save`, `load`, `feature_importance` 六个核心方法，确保后续可插拔。
  - 支持模型：
    1. `RandomForestRegressor` / `RandomForestClassifier`
    2. `XGBoostRegressor` / `XGBoostClassifier`
    3. `LightGBMRegressor` / `LightGBMClassifier`
    4. `MLPRegressor` / `MLPClassifier`（两层隐藏 + dropout + batchnorm）
    5. `GINRegressor` / `GINClassifier`（三层 GINConv + global add pooling）
    6. `KernelRidgeRegressor`（RBF + polynomial kernel, grid search）
    7. （可选）`CatBoostRegressor` / `CatBoostClassifier`（处理缺失值与类别特征）
  - 统一随机种子集合：`[42, 202, 404, 777, 1314]`。训练脚本自动循环跑完所有模型-种子组合，并将运行配置写入 `base/logs/baseline_run_manifest.json`。

- **评估指标体系**:
  - 回归任务（ncAA 渗透性/亲和力）：`MAE`, `RMSE`, `R2`, `Spearman ρ`, `Pearson r`, `MAPE`, `MedianAE`, `ExplainedVariance`。
  - 分类任务（c-CPP/c-Sol）：`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`, `MCC`, `BalancedAccuracy`。
  - `train_baselines.py` 在验证集上基于主指标（回归默认 RMSE，分类默认 PR-AUC）挑选最佳超参/模型；`evaluate_baselines.py` 在测试集输出全量指标，并使用 bootstrap（1,000 次）给出 95% 置信区间。

- **结果与可视化输出**:
  - 指标文件：
    - `/root/private_data/aa_peptide/student/teacher/base/results/metrics/baseline_metrics_seed_{seed}.csv`
    - `/root/private_data/aa_peptide/student/teacher/base/results/metrics/baseline_metrics_summary.csv`
    - `/root/private_data/aa_peptide/student/teacher/base/results/metrics/baseline_stats.json`（含均值±标准差、配对 t 检验、Wilcoxon 检验、效应量 Cohen’s d / Cliff’s delta）。
  - 图表集中在 `results/figures/`：性能对比条形图、误差分布、实际 vs 预测散点、特征重要性（SHAP/Permutation）、学习曲线、ROC/PR 曲线。命名示例：`regression_rmse_comparison.png`, `classification_pr_curve_seed42.png`。
  - 误差诊断输出至 `results/diagnostics/`：
    - `top_errors_ncaa.csv`（含 SMILES、修饰、预测/真实值、所属集合）
    - `error_report.md`（汇总失败模式，如特定修饰、长度区间、实验来源）
    - 若启用 SHAP，保存 `shap_summary_plot.png`、`shap_values_seed42.npy` 等。

- **日志与追踪**:
  - 每次运行生成 `base/logs/{model}_seed{seed}.log`，包含数据行数、特征维度、训练耗时、内存峰值。
  - 生成 `base/logs/environment.yaml`（conda env 导出）与 `baseline_changelog.md`（记录重要修改）。

- **与主流程衔接**:
  - 所有特征与词表均引用 `teacher/data/` 中的最新版本，禁止重新扫描验证/测试集；脚本启动时需校验 `VOCABULARY_USAGE_GUIDE.md` 中的版本号。
  - 形成 `/root/private_data/aa_peptide/student/teacher/base/results/baseline_overview.md`，总览指标、最佳模型、可视化摘要，供论文和蒸馏阶段引用。

### 3.2 双教师知识蒸馏（Phase 1）
- **教师模型组织**:
  - 权重路径：ESM2-150M → `/root/group_data/qiuleyu/esm2_t30_150M_UR50D`；ChemBERTa-v2 → `/root/private_data/dd_model/chemberta-v2-finetuned-uspto-50k-classification`。
  - 代码目录：`/root/private_data/aa_peptide/student/teacher/teacher/`
    - `base.py` （`BaseTeacherExtractor` 抽象类，定义 `encode_batch`, `encode_single`, `save_config`）
    - `esm2_extractor.py`（`ESM2FeatureExtractor`，处理序列 tokenization/CLS pooling）
    - `chemberta_extractor.py`（`ChemBERTaFeatureExtractor`，处理 SMILES tokenization/[CLS] 提取）
    - `registry.py`（`build_teacher(name: str, cfg)`，集中注册，可方便替换其它教师）
  - 加载配置写入 `teacher/teacher/teacher_config.yaml`，记录模型版本、hidden_dim、tokenizer 信息。
- **学生模型代码结构**:
  - 目录：`/root/private_data/aa_peptide/student/teacher/model/`
    - `base_student.py`：`BaseStudentModel` (`forward`, `forward_with_heads`, `save_pretrained`)
    - `modules/`：`smiles_encoder.py`, `sequence_encoder.py`, `graph_encoder.py`, `physchem_encoder.py`, `fusion.py`, `projection.py`
    - `student_model.py`：`DualTeacherStudent` 组合模块并暴露统一接口
    - `heads.py`：回归/分类头
  - 架构：
    - SMILES 分支：6 层 Transformer（embed=512, heads=8, dropout=0.1），支持 random SMILES；可切换为 GNN 实现同一接口。
    - 序列分支：6 层 Transformer（embed=512, heads=8, dropout=0.1），使用 uniref50 词表。
    - 理化/图分支（可选启用）：RDKit 特征 → `MLP(→256→128)`；图分支 3 层 GIN/MPNN。
    - 融合：门控拼接（拼接维度 896），线性 896→512→256，提供 `get_gate_weights()` 输出可解释性。
    - 投影头：`seq_proj`(256→1280)、`smiles_proj`(256→768)、`fused_proj`(256→768) 供蒸馏损失使用。
    - 下游头：回归 `MLP(256→128→1)`；分类 `MLP(256→128→num_classes)`。
- **数据与词表**:
  - 序列语料：`teacher/data/uniref50/{train,val,test}_sequences.csv`
  - SMILES 语料：`teacher/data/splits/` 中 `ncaa_*`, `aa_*`
  - 词表：`uniref50/vocab_sequence_std.txt`、`splits/vocab_smiles.txt`
  - 可选配对：`uniref50/paired_sequence_smiles.csv`
- **训练流程**:
  - 主脚本：`/root/private_data/aa_peptide/student/scripts/phase1_distill/train_distill.py`
    1. 读取配置 `/root/private_data/aa_peptide/student/config/phase1/20241101_distill_base.yaml`
    2. 使用 `registry.build_teacher` 加载教师模型
    3. `data_modules.py` 生成序列/SMILES/混合 batch（支持比例配置）
    4. 前向：教师输出 `seq_teacher`, `smiles_teacher`；学生输出 `seq_repr`, `smiles_repr`, `fused_repr`
    5. `distill_losses.py::compute_all_losses` 计算各项损失并返回字典 `{loss_name: value}` + 总损失
    6. AdamW (lr=3e-4, weight decay=0.01) + CosineAnnealing，warmup 5k step
    7. 每 N step 在验证集上统计蒸馏指标（Spearman、CKA、验证损失）与下游主指标
    8. 保存 checkpoint、记录日志
- **损失函数** (`teacher/model/distill_losses.py`):
  - 总损失：`L = α·L_seq + β·L_smiles + γ·L_cross + δ·L_self + ε·L_task`
    - `L_seq`: MSE + NT-Xent（学生序列 vs ESM2）
    - `L_smiles`: MSE + CosineEmbedding（学生 SMILES vs ChemBERTa）
    - `L_cross`: 跨模态对齐（MSE 或 InfoNCE，将 `seq_repr` 与 `smiles_repr` 对齐）
    - `L_self`: 自监督任务（序列 MLM、SMILES masking、对比学习，可配置）
    - `L_task`: 下游任务监督（渗透性 MAE、CPP CrossEntropy 等）
  - 默认权重：`α=0.3, β=0.3, γ=0.2, δ=0.1, ε=0.1`，可在配置中调整或启用 GradNorm 动态调整。
  - `compute_all_losses` 返回 `{"total": L, "seq": ..., "smiles": ..., "cross": ...}`，便于日志记录。
- **日志与产出**:
  - 训练日志：`/root/private_data/aa_peptide/student/teacher/logs/distill_{run_id}.log`
  - 指标 JSON：`/root/private_data/aa_peptide/student/teacher/logs/distill_metrics_{run_id}.json`
  - TensorBoard/W&B（可选）：`teacher/logs/tb/{run_id}/`
  - 可视化：`teacher/logs/figures/{run_id}/`（损失曲线、CKA 热图、门控权重、t-SNE）
  - 模型权重：`/root/private_data/aa_peptide/student/teacher/weight/student_{run_id}_epoch{n}.pt`，`student_{run_id}_best.pt`（验证主指标最优）
- **版本管理**:
  - 教师/词表版本、随机种子、损失权重需记录在协作文档及日志 manifest 中，保证会议复现。
  - 替换教师时仅需更新 `registry.py` 与配置文件，其余接口保持稳定。

**教师模块实现概况（已完成）**
- `teacher/base.py`：抽象基类，封装批量编码、冻结、配置序列化（约 200 行）。
- `teacher/esm2_extractor.py`：加载 `/root/group_data/qiuleyu/esm2_t30_150M_UR50D`，支持多层特征（8/16/24/30）、CLS/Mean/Max 池化，输出 1280 维。
- `teacher/chemberta_extractor.py`：加载 `/root/private_data/dd_model/chemberta-v2-finetuned-uspto-50k-classification`，支持层 3/6/9/12 特征与 SMILES 校验，输出 768 维。
- `teacher/registry.py`：提供 `build_teacher` 工厂与注册机制，内置 `esm2_150m`、`esm2_650m`、`chemberta_v2` 等配置。
- `teacher/teacher_config.yaml`：记录教师路径、隐藏维度、tokenizer 与蒸馏策略信息。
- 顶层目录 `/root/private_data/aa_peptide/student/teacher/` 已形成标准结构（`teacher/`, `model/`, `config/`, `scripts/`, `logs/`, `weight/`, `tests/`）。

**教师模块复核与特征预提取任务说明**
1. **代码与测试复核**
   - 检查路径：`/root/private_data/aa_peptide/student/teacher/teacher/`
   - 需确认文件：`base.py`, `esm2_extractor.py`, `chemberta_extractor.py`, `registry.py`, `teacher_config.yaml`
   - 动作：
     - 运行/补充单元测试（如缺失，则在 `/root/private_data/aa_peptide/student/tests/` 添加基础 smoke test）。
     - 调用 `build_teacher("esm2_150m", cfg)` 与 `build_teacher("chemberta_v2", cfg)` 验证输出维度、UNK 处理、推理速度；发现问题及时修复并记录。
2. **教师特征预提取**
   - 数据源：`/root/private_data/aa_peptide/student/teacher/data/uniref50/train_sequences.csv`
   - 任务：使用 ESM2-150M 预提取 1,000,000 条序列特征
   - 输出目录：`/root/private_data/aa_peptide/student/teacher/features/`
     - 推荐命名：`esm2_150m_uniref50_partXXXXX.pt/.npy`
     - 附加 `features_manifest.json`，记录序列范围、时间戳、教师版本、tokenizer 版本、batch 配置
   - 运行要求：批量推理（建议 batch_size=64，BF16/FP16），记录耗时与吞吐
   - 日志：写入 `/root/private_data/aa_peptide/student/teacher/logs/feature_extraction_{run_id}.log`；异常样本存 `feature_extraction_warnings.csv`

**Phase 1 已完成事项与 TODO 更新**
- 学生模型已集成 MLM 预测头（`student_model.py`），前向接口暴露 `mlm_logits_seq` / `mlm_logits_smiles`。
- `data_modules.py` 支持序列与 SMILES 15% BERT-style masking，并自动生成 `mlm_labels`（非 mask 位置为 -100）。
- `model/distill_losses.py` 新增 `compute_mlm_loss`、`compute_self_supervised_loss`，`L_self = α_seq·L_seq_mlm + α_smiles·L_smiles_mlm` 已在 `compute_all_losses` 中启用。
- `utils/metrics.py` 实装 Spearman、Pearson、MAE/MSE/RMSE/R² 等指标，训练脚本已接入并在日志中输出。
- 首轮 ncAA-only 训练（样本 5,133，10 epoch）完成，损失 3.62→0.38，checkpoint 位于 `/root/private_data/aa_peptide/student/teacher/logs/20241101_full_training/checkpoints/`。
- TODO：完成标准 AA 语料预提取、开展混合蒸馏实验，并在协作文档标记 Phase1→Phase2 的衔接。

### 3.3 Phase 2 训练计划（ncAA 适配）
**目标**: 在双教师蒸馏基础上引入标准 AA 序列、完成混合预训练与 ncAA 微调，使学生模型稳健适配目标任务。

1. **P2.1 标准 AA 蒸馏整合（第 1-3 日）**
   - 语料：`/root/private_data/aa_peptide/student/teacher/data/uniref50/{train,val,test}_sequences.csv`
   - 场务准备：
     - 确认序列词表与 `paired_sequence_smiles.csv` 版本；如无现成 ESM2 缓存，按“教师特征预提取”任务生成 1,000,000 条向量，写入 `/root/private_data/aa_peptide/student/teacher/features/`。
     - 更新配置 `config/phase1/20241101_distill_base.yaml` 中的数据集与混合采样设置：`sequence=0.4 / smiles=0.4 / paired=0.2`，开启序列 MLM。
   - 小图测试：使用 5k 序列 + 5k ncAA SMILES，跑 2 epoch，检查 `L_seq`、`L_smiles`、`L_self` 各项损失及 Spearman；如果出现爆炸/梯度不稳，降低 lr 或暖启动比例。
   - 产出：`logs/phase2_sanity/` 下记录损失曲线、CKA 热图、训练时间；必要时在协作文档注明调整项。

2. **P2.2 混合蒸馏正式训练（第 4-7 日）**
   - 数据：完整 uniref50（292k 序列）+ ncaa/aa 下游数据（共 7,620 样本）。
   - 训练策略：
     - 调整损失权重：前 3 epoch 设置 `ε_task=0.05`（降低下游损失比重），`α=β=0.3, γ=0.25, δ=0.1`；待蒸馏损失收敛后逐步恢复到默认配置。
     - 采样策略：MixedDataLoader 支持余数均衡；必要时对序列/SMILES 采用分步训练（例如 500 steps 序列 batch + 500 steps SMILES batch）。
     - 监控：训练/验证总损失、Spearman(teacher vs student)、CKA 熵值、MLM 正确率、GPU 利用率；日志写入 `logs/distill_{run_id}.json`。
   - Checkpoint：每 epoch 保存，文件存于 `/root/private_data/aa_peptide/student/teacher/weight/mixed_distill/`；同时生成 `metrics_summary.csv` 概览。

3. **P2.3 ncAA 适配与微调（第 8-9 日）**
   - 自监督阶段：在 `ncaa_train.csv` 上继续训练 5 epoch，蒸馏权重调低（α=β=0.2, γ=0.3），重点优化 `L_self` 和 `L_cross`。
   - 有监督微调：针对三个下游任务分别 fine-tune（batch=32, lr=1e-4, early stopping patience=5）。
   - 如验证集性能不稳，可启用域对齐（MMD、GRL）或增加数据增强（随机 SMILES、Mixup）。

4. **P2.4 评估与汇报（第 10 日）**
   - 指标：回归用 Spearman/MAE/RMSE，分类用 Accuracy/F1/PR-AUC；同时统计训练耗时、吞吐率、显存占用。
   - 可视化：输出损失曲线、CKA/Spearman 热图、门控权重箱线图、UMAP/t-SNE（标准 vs ncAA 分布）。
   - 报告：将结果写入 `/root/private_data/aa_peptide/student/teacher/logs/phase2_report.md`，包含关键信息、问题与改进建议；若未达到目标（如 Spearman < 0.75），提出后续调整计划。

5. **Phase 2 todo 列表（执行时更新）**
   - [ ] ESM2 特征缓存生成与 manifest 更新。
   - [ ] 更新配置，启用序列/SMILES 混合采样。
   - [ ] Sanity Check：小批量混合训练并记录结果。
   - [ ] 全量混合蒸馏与 ncAA 微调完成（存模型、日志、指标）。
   - [ ] Phase 2 总结文档与性能对比更新。

### 3.4 下游任务验证（Phase 3）
- 在渗透性、结合亲和力等任务上进行微调，设置统一早停策略与评估指标。
- 与基线、教师模型直接微调、单教师学生模型进行对比，强调双教师蒸馏的增益。
- 补充不确定性量化（深度集成/蒙特卡洛 Dropout）及对小样本子集的稳健性测试。

### 3.5 蒸馏训练细节
- **数据配对流程**: 对标准氨基酸肽获取序列与 SMILES 的一一映射；记录转化失败样本，生成 `paired_canonical.csv`（含序列、SMILES、转换状态），为审稿人提供可追溯性。
- **损失组合**: 总损失 `L = w_seq·L_seq + w_mol·L_mol + w_self·L_self`，其中：
  - `L_seq`: 学生向量经线性映射后与 ESM2 CLS 表示计算 MSE/Huber，并加入基于 InfoNCE 的跨样本对齐，确保序列语义保留。
  - `L_mol`: 对齐 ChemBERTa 池化向量，使用 L2 + Cosine 双目标，保证尺度与方向一致。
  - `L_self`: 学生模型内部自监督（masked SMILES、图对比、片段重建），防止模型只记忆教师向量。
- **权重调度**: 初始 `w_seq=w_mol=0.3，w_self=0.4`，按损失梯度大小或训练稳定性动态调整；必要时采用软限制（如 GradNorm）。
- **训练循环**: 先进行 5-10 个 epoch 的纯自监督暖身，再并入双教师蒸馏；每轮记录教师-学生表示的 Spearman 相关与 CKA 热图，作为审稿时的证据。
- **评估指标**: 除验证损失外，跟踪蒸馏后学生在标准肽小样本任务上的性能，证明知识传递有效。

### 3.6 学生模型结构设计
- **SMILES 分支**: 6 层轻量 Transformer（隐藏 512，8 头注意力），含可学习位置编码；支持随机枚举 SMILES 作为数据增强。
- **图神经分支**: 3 层 GIN/MPNN（隐藏 256），节点特征涵盖元素、价态、电荷、是否在环、芳香性；边特征包含键类型与键阶。
- **理化特征分支**: RDKit 连续描述符 + 手工修饰指示经两层 MLP (输入 → 256 → 128) 压缩，并使用 LayerNorm。
- **多模态融合**: 将三路向量拼接后，经 gated 多层感知机（896→512→256）融合，内置门控系数用于调节模态贡献；输出 256 维用于蒸馏和下游任务。
- **正则化策略**: 融合层 Dropout=0.1，训练时加入 Mixup/Multi-view 对比，确保模型对不同表示保持稳健。
- **可解释性挂钩**: 设计特征门控权重导出接口，便于后续在论文中展示各模态贡献。

### 3.7 ncAA 自适应策略
- **数据构建**: 汇总所有含 ncAA 的 SMILES、修饰信息、实验标签，形成 `ncaa_master_table`；对失败解析、标签缺失样本标注并剔除。
- **特征扩展**: 
  - `修饰类别` 多热编码（D-氨基酸、N-甲基化、卤素化、脂肪链、桥连等）。
  - `Δ理化差值`：以最相近标准残基为底，计算 LogP、TPSA、侧链体积、电荷差值。
  - `序列上下文`：若能重建局部序列，记录位置、邻居残基类别、局部净电荷。
- **自监督适配**: 先在 ncAA 数据上继续 `L_self`（masked SMILES、图对比等），保留小权重 `L_mol` 以维持 ChemBERTa 对齐，防止语义漂移。
- **弱监督/伪标签**: 对无标签样本，可用教师模型预测软标签参与训练；或基于嵌入聚类生成簇驱动的对比损失。
- **有监督微调**: 在清洗后的渗透性/亲和力标签上训练 MAE/RMSE 损失，保留轻量蒸馏正则防止表示崩塌；设置分层抽样保障修饰类别分布一致。
- **域对齐**: 引入 MMD 或 Gradient Reversal，对齐“标准 vs 非标准”嵌入分布；必要时在融合层新增修饰门控。
- **评估输出**: 提供 UMAP/t-SNE 对比图、嵌入与教师相似度变化、按修饰类型切分的性能表，回应审稿人“是否真正适应 ncAA”的问题。
- **数据使用约束**: 先完成训练/验证/测试划分，再进行 ncAA 适配；仅允许使用训练集（含其无标签样本）做自监督/弱监督，验证集仅用于调参，测试集保持全程隔离。如需利用测试集无标签样本，必须声明为转导或半监督设定，并提供不使用该数据的对照实验以证明公平性。

### 3.8 数据处理与质量控制
- **标准化流程**: 所有连续特征按训练集均值方差归一；SMILES 统一 canonical 化后再做随机枚举；分子图通过 RDKit 校验价键合法性。
- **数据划分**: 以分子为单位去重后划分 70/15/15，确保相同 SMILES 不跨集合；对稀有修饰采用分层或过采样策略。
- **日志追踪**: 保存每次蒸馏/适配/微调的配置、损失、嵌入统计，形成可追溯实验表；在 `docs/` 维护数据处理变更日志。
- **异常检测**: 建立自动脚本输出标签缺失、异常值、转化失败比率，附加到数据附录中，减少审稿人对数据质量的质疑。
- **词表构建**: 词表（SMILES token、序列词元）须在训练/验证/测试划分完成后，仅基于训练集数据生成，避免验证/测试字符泄露；SMILES 建议采用训练集字符级词表并显式保留多字符符号（如 `Cl`、`Br`），或在训练集上做 BPE 分词，未见符号归入 `UNK` 并记录占比。序列侧保持 20 种标准氨基酸与特殊标记（BOS、EOS、PAD、UNK），ncAA 残基统一映射至专用 token 或 `UNK`，所有词表及版本需归档，供审稿时核查。

### data/eval 数据清单与划分建议

| 文件 | 行数 | 任务 | 关键字段 | 说明 |
|------|------|------|----------|------|
| `nc-CPP.csv` | 7,334 | 渗透性回归 | `SMILES`, `Permeability`, `Same_Peptides_ID`, 各类 RDKit 描述符 | 非标准氨基酸环肽，可能存在重复 SMILES/同源样本，需要按分子去重后划分。|
| `c-binding.csv` | 1,806 | 标准肽-蛋白亲和力回归 | `PDB_id`, `ligand_SMILES`, `affinity`, `pep_SEQRES` | 已清理无效 SMILES（19 条记录于 logs/invalid_smiles_dropped.csv），适合作为教师蒸馏附加监督或 baseline。|
| `nc-binding.csv` | 286 | 非标准肽-蛋白亲和力回归 | 同上 | 已移除 18 条无效 SMILES，最终样本 286 条；建议与 `c-binding` 区分处理，保证测试集中保留稀缺修饰。|
| `c-CPP.txt` | 2,324 | 标准CPP分类 | 逗号分隔 `<sequence>,<label>` | 1/0 标签，建议作为标准肽对比或蒸馏训练辅助数据，分类任务需做标签均衡。|
| `c-Sol.txt` | 1,511 | 标准肽溶解性分类 | 同上 | 标签偏正样本（溶解=1），划分时需分层抽样。|
| `case_study_*.png`, `t-SNE_*.png`, `cpp_physicochemical_properties.png` 等 | - | 可视化 | - | 既有分析图表，可作为附录；不参与训练，需说明仅作说明性用途。|
| `statistics.py` | - | 脚本 | - | 可能生成上述统计，可复用或重构至 `scripts/`，需标注版本。|

**划分策略建议**
- `/root/private_data/aa_peptide/student/data/eval/nc-CPP.csv`
  - **去重原则**: 以 `Structurally_Unique_ID` 或标准化 `SMILES` 为分组，确保同一化学结构不跨训练/验证/测试；若 `Same_Peptides_ID` 列存在簇结构，可按簇划分。
  - **比例**: 推荐 70/15/15，训练集≥5k，验证/测试各 ~1.1k；对稀有修饰或特殊 `Molecule_Shape` 做分层，必要时保证测试集中每类至少若干样本。
  - **标签处理**: `Permeability` 列含多个来源，需选定统一目标（如取`Same_Peptides_Permeability`均值或指定实验条件）。

- `/root/private_data/aa_peptide/student/data/eval/c-binding.csv` / `/root/private_data/aa_peptide/student/data/eval/nc-binding.csv`
  - **分组键**: 建议按 `PDB_id` 或 `ligand_SMILES` 分组，避免同一复合物或肽段出现在不同集合；若同一肽对应多个实验条件，整组划分。
  - **合并策略**: 训练阶段可分别或联合使用；最终测试应突出 ncAA 部分，确保至少 50+ 样本用于评估。
  - **标签归一**: `affinity` 字段混合单位（nM、μM 等），需统一为 pKd/pIC50 或对数尺度，保证可比较性。

- `/root/private_data/aa_peptide/student/data/eval/c-CPP.txt` / `/root/private_data/aa_peptide/student/data/eval/c-Sol.txt`
  - **分层抽样**: 直接按标签（0/1） stratified split；保证测试集保留少数类 ≥10%。
  - **序列处理**: 保留原序列，若用于蒸馏，需在训练集上构建词表，测试集出现的未见残基映射到 `UNK`。
  - **用途定位**: 可作为标准肽分类任务基线，或蒸馏阶段的辅助损失，需在论文中说明其与主任务（ncAA 渗透/亲和力）的关系。

- **跨数据集一致性**
  - 所有拆分操作需固化随机种子和分组键，生成 `split_metadata.json`，包括样本 ID、集合归属、修饰标签等。
  - 测试集中出现的 ncAA SMILES/序列不得参与任何适配或蒸馏训练，即使不使用标签；如采用转导设定，须在方法部分明确说明并补充对照。
  - 对稀缺修饰（如特定跨链桥、金属配位）建议留在测试集中 5-10 样本，用于展示模型对困难案例的表现。

### `entries.csv` 知识库使用规范
- **路径**: `/root/private_data/aa_peptide/student/data/entries.csv`
- **数据概况**: 2,433 条非标准氨基酸条目，包含缩写、IUPAC 名称、SMILES、功能应用、相似标准氨基酸、合成酶（aaRS）、tRNA、使用案例、文献 DOI 等字段，分隔符为分号 (`;`)。
- **用途定位**: 作为公开知识库使用，可用来构建修饰词典、映射标准残基、补充功能/应用标签或构建 ncAA 知识图谱，为训练样本生成外部特征；不直接提供下游预测标签。
- **使用规范**:
  - 允许在训练阶段（含蒸馏、自监督、特征工程）使用全部条目，因为其信息等同于公开文献知识；但需在论文中注明数据来源与使用方式。
  - **严禁**将 entries.csv 中的任何字段直接作为验证/测试性能评估的目标或参考答案；也不得依据测试集样本反向筛选、挑选条目，否则视为泄露。
  - 若 entries 数据被用于生成特征（如修饰类别、功能标签），需保证该流程对训练/验证/测试一致，仅利用公开知识，不借助测试标签。
  - 推荐输出结构化结果（如 `entries_feature_dictionary.json`、`kg/ncaa_graph.pkl`）并记录版本，便于审稿人检查。
- **预处理建议**:
  - 解析分号分隔的 CSV，统一编码，清理缺失值（如 SMILES 缺失时跳过化学特征生成）。
  - 将 `Canonical amino acid most similar` 字段用于生成 Δ 理化差值的参照残基。
  - `Application`、`Comment`、`Publication` 字段可通过关键词抽取，形成“功能/用途”特征或文本嵌入，用于解释性分析。
  - 对 aaRS / tRNA 序列如需使用，应说明其仅作为外部背景知识，不单独参与下游任务训练。

### 数据划分与交付任务说明
**目标**: 构建一致、可复现的数据拆分与适配数据集，支撑 ncAA 主任务与标准 AA 辅助比较，并准备 ncAA 适配所需的训练子集和知识增强数据。所有输出统一保存至绝对路径 `/root/private_data/aa_peptide/student/teacher/data/`。

#### 1. 目录结构初始化
- 在仓库根目录确认 `/root/private_data/aa_peptide/student/teacher/data/` 存在（该目录已创建且为空），建议整理子目录：
  - `/root/private_data/aa_peptide/student/teacher/data/splits/`
  - `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/`
  - `/root/private_data/aa_peptide/student/teacher/data/logs/`

#### 2. ncAA 主任务数据拆分（`nc-CPP.csv`, `nc-binding.csv`）
1. **去重与分组**
   - `/root/private_data/aa_peptide/student/data/eval/nc-CPP.csv`: 以 canonical SMILES 或 `Structurally_Unique_ID` 为分组键，将同一结构及其派生样本归为一组。
   - `/root/private_data/aa_peptide/student/data/eval/nc-binding.csv`: 以 `ligand_SMILES` 或 `(PDB_id, ligand_SMILES)` 组合为分组键，保证同一复合体不跨集合。
2. **划分比例**: 统一 70% 训练、15% 验证、15% 测试；使用固定随机种子。
3. **输出文件**:
   - `/root/private_data/aa_peptide/student/teacher/data/splits/ncaa_train.csv`
   - `/root/private_data/aa_peptide/student/teacher/data/splits/ncaa_val.csv`
   - `/root/private_data/aa_peptide/student/teacher/data/splits/ncaa_test.csv`
   - `/root/private_data/aa_peptide/student/teacher/data/splits/ncaa_split_metadata.json`（记录每个样本的原始 ID、分组键、所属集合、关键修饰标签）。
4. **适配子集**: 从 `ncaa_train.csv` 中提取（或复制）仅用于 ncAA 适配的数据：
   - `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/ncaa_train_for_adaptation.csv`
   - 包含 SMILES、修饰标签、必要的理化特征，并注明只含训练集样本。

#### 3. 标准 AA 辅助任务拆分（`c-CPP.txt`, `c-Sol.txt`, `c-binding.csv`）
1. `/root/private_data/aa_peptide/student/data/eval/c-CPP.txt` 与 `/root/private_data/aa_peptide/student/data/eval/c-Sol.txt`:
   - 按标签分层抽样拆分 70/15/15。
   - 输出 `/root/private_data/aa_peptide/student/teacher/data/splits/aa_cpp_train.txt`、`aa_cpp_val.txt`、`aa_cpp_test.txt`。
2. `/root/private_data/aa_peptide/student/data/eval/c-binding.csv`:
   - 按 `ligand_SMILES` 或 `(PDB_id, ligand_SMILES)` 分组划分 70/15/15。
   - 输出 `/root/private_data/aa_peptide/student/teacher/data/splits/aa_binding_train.csv`、`aa_binding_val.csv`、`aa_binding_test.csv`。
3. **元数据**: 统一在 `/root/private_data/aa_peptide/student/teacher/data/splits/aa_split_metadata.json` 中记录同样的样本 ID 与分组信息。

#### 4. entries.csv 清洗与适配数据
1. **解析与清洗**:
   - 解析分号分隔 CSV，保留关键字段：`ID`, `ncAA abbreviation`, `ncAA SMILES`, `Canonical AA`, `Application`, `Publication`, `DOI`, `ncAA Structure` 等。
   - 去除缺失 SMILES 或重复条目，统一大小写、补充空值标记。
2. **特征组织**:
   - 生成 JSON/CSV，包含每个 ncAA 的修饰类别（通过 `Canonical AA` 与 `Application` 推断）、SMILES、文本描述等。
3. **输出文件**:
   - `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/entries_clean.csv`
   - 可选：`/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/entries_features.json`（如构建了词典或 KG）。

#### 5. 词表与配置输出
- 基于训练集生成的 SMILES/序列词表，保存至 `/root/private_data/aa_peptide/student/teacher/data/splits/vocab_smiles.txt`、`/root/private_data/aa_peptide/student/teacher/data/splits/vocab_sequence.txt`，并记录生成脚本与随机种子。
- 生成 `/root/private_data/aa_peptide/student/teacher/data/logs/data_preparation_report.md`，总结处理步骤、样本数量、去重策略、失败样本统计。

#### 6. 审稿注意事项
- 在文档中说明所有拆分均在划分后进行特征提取，避免泄露。
- 对 `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/ncaa_train_for_adaptation.csv` 和 `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/entries_clean.csv` 明确标注“仅用于训练/适配，不得用于验证/测试”。
- 若后续采用转导设定（测试集无标签样本），需在该目录下另建子目录（如 `/root/private_data/aa_peptide/student/teacher/data/transductive_experiments/`）并记录额外说明。

### 数据划分结果与最新状态
- **整体状态**: 全量清洗、划分、词表与知识库整理已完成，成果存于 `/root/private_data/aa_peptide/student/teacher/data/`（`splits/`、`ncaa_adaptation/`、`logs/` 等子目录，共 29 个文件）。核心文档包括 `FINAL_SUMMARY.md`、`QUICK_START.md`、`VOCABULARY_USAGE_GUIDE.md`、`README.md`。
- **核心统计**: 总样本 13,261 条（训练/验证/测试 ≈ 70/15/15）；ncAA 主任务 7,620 条，标准 AA 辅助 5,641 条；唯一 ncAA 433 条（附 `source_count` 字段）；SMILES 词表 33 个字符，序列词表 409 个 token。

### 标准氨基酸序列语料（uniref50_large）处理规划
- **语料来源**: `/root/private_data/aa_peptide/student/data/uniref50_large/`，为从 UniRef50 过滤 5–30 aa、仅含 20 种标准氨基酸的高质量序列，作为学生模型预训练/蒸馏教师的天然语料。

#### 处理目标
1. 构建无泄露、可复现的标准 AA 序列数据集，为学生模型提供大规模自监督信号。
2. 输出统一格式的训练/验证/测试拆分、词表、统计报告，与 ncAA 下游任务对齐。
3. 为后续 SMILES 对齐、双教师蒸馏提供可追溯的序列→SMILES 映射工艺（如需）。

#### 步骤规划
1. **数据整理**
   - 扫描目录下所有 FASTA/文本文件，去除含非标准残基（B/J/O/U/X/Z）的序列；统一大写并去除空白字符。
   - 记录剔除比例与异常样本至 `/root/private_data/aa_peptide/student/teacher/data/logs/uniref50_filter_report.json`。

2. **去重与聚类**
   - 对序列做哈希去重；可选使用 CD-HIT/MMseqs2 在 90–95% identity 下聚类，以减少高度重复样本。
   - 输出聚类元信息 `uniref50_clusters.json`，便于后续分析与拆分。

3. **数据划分**
   - 按簇或哈希进行 train/val/test 割分（建议 80/10/10），确保长度分布、氨基酸组成在各集合均衡。
   - 生成：
     - `/root/private_data/aa_peptide/student/teacher/data/uniref50/train_sequences.txt`
     - `/root/private_data/aa_peptide/student/teacher/data/uniref50/val_sequences.txt`
     - `/root/private_data/aa_peptide/student/teacher/data/uniref50/test_sequences.txt`
   - 同步写入 `uniref50_split_metadata.json`（记录序列 ID、长度、簇 ID、集合归属）。

4. **词表构建与版本管理**
   - 基于训练集统计 20 种标准氨基酸 + 特殊符号（`[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `[UNK]`）。
   - 保存词表至 `/root/private_data/aa_peptide/student/teacher/data/uniref50/vocab_sequence_std.txt`，并在 `VOCABULARY_USAGE_GUIDE.md` 更新版本号。

5. **特征预计算（可选）**
   - 若资源允许，预先生成 ESM2/ProtBERT 序列嵌入，缓存至 `/root/private_data/aa_peptide/student/teacher/data/uniref50/embeddings/`（按模型、集合、批号命名）。
   - 记录嵌入生成脚本与依赖，便于学生模型蒸馏阶段调用。

6. **序列→SMILES 映射（扩展任务）**
   - 若需与 SMILES 模态对齐，可调用已有 `generate_pairs.py` 骨架，将标准肽序列转为 canonical SMILES；结果存放在 `/root/private_data/aa_peptide/student/teacher/data/uniref50/paired_sequence_smiles.csv`。
   - 对失败样本记录失败原因（缺乏映射、库未定义等），以便日后补充。

7. **文档与防泄露声明**
   - 在 `/root/private_data/aa_peptide/student/teacher/data/FINAL_SUMMARY.md` 中新增章节，描述 uniref50_large 处理流程、统计摘要、版本号。
   - 更新 `QUICK_START.md`，指导如何加载此语料进行学生模型预训练。
   - 确保所有使用者遵循词表与拆分约束，避免在后续训练中引用验证/测试集信息。

#### 当前完成情况
- 所有序列处理任务已完成：共 292,052 条序列（训练 233,641 / 验证 29,205 / 测试 29,206），长度范围 11–30，平均长度 23.93，100% 含 20 种标准氨基酸。
- `/root/private_data/aa_peptide/student/teacher/data/uniref50/` 已生成：
  - `train_sequences.csv`, `val_sequences.csv`, `test_sequences.csv`
  - `vocab_sequence_std.txt`（25 tokens，20 氨基酸 + 5 特殊符号）
  - `vocab_smiles.txt`（21 个字符，来源于序列→SMILES 映射）
  - `statistics_report.json`, `uniref50_split_metadata.json`
- 所有序列成功转换为 canonical SMILES，无跨集合重叠。
- 文档更新：
  - `FINAL_SUMMARY.md` 增加 uniref50 章节
  - `QUICK_START.md` 增加“使用 uniref50 预训练数据”示例
  - `VOCABULARY_USAGE_GUIDE.md` 添加词表版本说明
- 数据可支持序列→SMILES 配对学习、自监督预训练、对比学习、知识蒸馏与迁移到 ncAA 任务。

#### 重要修复与注意事项
1. **`nc-binding` / `c-binding` 清洗完毕**
   - 移除 18 条缺失或无效 SMILES 的 nc-binding 样本，最终保留 286 条；complex_id、配体 SMILES 均在分组中不再跨集合。
   - 19 条无效 SMILES 已记录于 `/root/private_data/aa_peptide/student/teacher/data/logs/invalid_smiles_dropped.csv`，训练时需过滤；相关更新写入 `ncaa_split_metadata.json`。

2. **词表与标准化**
   - 词表文件位于 `/root/private_data/aa_peptide/student/teacher/data/splits/vocab_smiles.txt`（33 字符）与 `vocab_sequence.txt`（409 token），仅基于训练集生成；后续脚本必须引用该版本（参见 `VOCABULARY_USAGE_GUIDE.md`），严禁重新统计验证/测试集以免泄露。

3. **知识库增强**
   - `/root/private_data/aa_peptide/student/teacher/data/ncaa_adaptation/entries_clean.csv` 已补充 `source_count` 字段并与原始条目备份（`entries_raw_backup.csv`）一同存档，供可解释性分析；使用时需注明其仅提供公开背景知识。

4. **跨蛋白重复配体说明**
   - nc-binding 中存在 6 个配体 SMILES 在不同 PDB 出现，已确认属于“同一配体-不同蛋白”情形；对结合亲和力任务不构成泄露，但分析报告中需加注说明。

---

## 4. 关键指标与报告形式
- **性能指标**: MAE/RMSE、R²、Spearman；分类场景记录 ROC-AUC。
- **统计显著性**: 至少 5 次重复，附带 t 检验或 bootstrap 置信区间。
- **解释性**: 提供 SHAP/注意力热图、残基—官能团贡献分析，以及成功/失败案例解析。
- **消融实验**: 蒸馏 vs 无蒸馏、单教师 vs 双教师、无 ncAA 特征 vs 加入特征。
- **资源消耗**: 训练时长、GPU 显存、模型参数量，回应“代价是否合理”。

---

## 5. 风险评估与缓解
- **配对数据缺失**: 若序列无法映射至 SMILES，可退而求其次使用 ChemBERTa 作为单教师，并记录对性能的影响。
- **蒸馏不稳定**: 需动态调节损失权重、采用暖启动自监督阶段，监测梯度冲突。
- **ncAA 分布漂移**: 微调时引入正则化（如 Mixup/对比学习）与特征增强，预防过拟合。
- **计算资源**: 计划内估算 ESM2 特征抽取与蒸馏训练的 GPU 需求，准备梯度累积或模型压缩方案。

---

## 6. 里程碑与交付物
| 时间段 | 关键交付 | 验收要点 |
|--------|----------|-----------|
| 第1-2周 | 数据修复报告、基线结果 | 标签完整性证明、基线性能表 |
| 第3-5周 | 双教师蒸馏实验记录 | 蒸馏损失曲线、教师-学生表示分析 |
| 第6-7周 | ncAA 微调&特征融合 | 嵌入分布图、消融结果 |
| 第8-9周 | 下游评估与论文草稿 | 指标表、统计检验、解释性分析 |

---

## 7. 可复现性与投稿准备
- 所有脚本、配置、随机种子记录于 `configs/` 与 `scripts/`，训练日志保存至 `logs/`。
- 提供 `README` 或 `Reproducibility Statement`，涵盖数据获取、预处理、模型实现细节。
- 输出完整实验表格、图表与附录（含失败案例、错误分析），满足顶会审稿要求。
- 若未来投稿顶刊，需补充实验验证或体外测试的合作计划。

---

## 8. 审稿人建议总结
1. 先用标准流程证明数据、基线、统计检验的可靠性，打消“伪创新”的疑虑。
2. 双教师蒸馏是主要贡献，必须提供足够的实证与消融，说明序列先验与分子先验的互补性。
3. ncAA 专属特征与解释分析是亮点，要能清晰展示对实验设计者的启发。
4. 注重可复现、资源开销、开放数据/代码的透明度，增加接收概率。
5. 提前准备审稿常见问题（数据规模、创新性、统计显著性、可实现性），在论文与附录中逐一回应。

---

**结论**: 该课题在“数据修复 + 双教师蒸馏 + ncAA 专属适配 + 严格验证”框架下，有望满足顶会审稿标准。务必以审稿人批判视角反复检查数据、实验与论述的完整性，确保最终提交材料经得起质疑。

---

## 9. 首次任务分配与协同规范（总调度师）

你的角色是 Agent-D ，阅读以下内容，完成相关任务
### 9.1 资源与命名统一约定
- **GPU 编号**: RTX 4090 ×4（GPU0–GPU3）。临时调整需在 `/root/private_data/aa_peptide/student/logs/cluster_usage.md` 记录时间段与任务。
- **核心资源路径**:
  - ESM2 教师模型位于 `/root/group_data/qiuleyu/esm2_t33_650M_UR50D`。
  - 小分子教师模型（materials）位于 `/root/private_data/aa_peptide/materials.smi-ted`。
- **目录结构规范**（绝对路径基于仓库根 `/root/private_data/aa_peptide/student`）:
  - 脚本：`/root/private_data/aa_peptide/student/scripts/<phase>_<task>/`
  - 配置：`/root/private_data/aa_peptide/student/config/<phase>/<YYYYMMDD>_<task>.yaml`
  - 结果：`/root/private_data/aa_peptide/student/results/<phase>/<task>/<run_id>/`
  - 日志：`/root/private_data/aa_peptide/student/logs/<phase>/<run_id>/`
  - 协作文档：`/root/private_data/aa_peptide/student/docs/collab/`
- **词表与元数据**: 统一存放在 `/root/private_data/aa_peptide/student/data/vocabs/`，命名为 `vocab_<modality>_<scope>_v<int>.txt`，并保存生成脚本与统计摘要。
- **随机种子**: 全局默认 `seed=3407`，如有变动需在对应配置与日志中标明。

### 9.2 智能体分工（首轮任务）
- **Agent-A（数据工程智能体，默认使用 GPU0 备用）**
  1. 在 `/root/private_data/aa_peptide/student/scripts/phase0_data_clean/` 编写 `generate_pairs.py` 骨架，完成标准氨基酸序列与 SMILES 的配对流程，输出 `/root/private_data/aa_peptide/student/data/paired_canonical.csv`。
  2. 基于划分后的训练集生成 SMILES 与序列词表，存放于 `/root/private_data/aa_peptide/student/data/vocabs/`，并在 `/root/private_data/aa_peptide/student/docs/collab/20241101_data_report.md` 记录统计信息与异常样本。
  3. 搭建训练/验证/测试划分脚本骨架，保存至 `/root/private_data/aa_peptide/student/scripts/phase0_data_clean/split_dataset.py`。
- **Agent-B（蒸馏系统智能体，默认使用 GPU0）**
  1. 在 `/root/private_data/aa_peptide/student/scripts/phase1_distill/` 编写 `student_model.py` 与 `distill_losses.py` 框架，支持双教师蒸馏损失组合。
  2. 提供基础配置模板 `/root/private_data/aa_peptide/student/config/phase1/20241101_distill_base.yaml`，明确教师路径、词表位置、默认超参数。
  3. 在 `/root/private_data/aa_peptide/student/docs/collab/20241101_distill_notes.md` 记录模型结构、损失设计与资源需求。
- **Agent-C（ncAA 适配智能体，默认使用 GPU1）**
  1. 规划 ncAA 特征抽取与自监督接口，编写骨架脚本 `/root/private_data/aa_peptide/student/scripts/phase2_adapt/feature_pipeline.py`。
  2. 定义 `ncaa_master_table` 字段规范与数据填充规则，文档写入 `/root/private_data/aa_peptide/student/docs/collab/20241101_ncaa_plan.md`。
  3. 列出需要与 Agent-A/B 同步的词表、嵌入、标签信息，确保后续任务无冲突。
- **Agent-D（基线评估智能体，默认使用 GPU2）**
  1. 在 `/root/private_data/aa_peptide/student/scripts/phase0_baseline/` 搭建 `train_baselines.py` 骨架，支持 RF、XGBoost、MLP、GIN 等模型训练接口。
  2. 编写评估与统计模板（含重复运行、显著性检验）并保存至 `/root/private_data/aa_peptide/student/docs/collab/20241101_baseline_checklist.md`。
  3. 约定结果输出格式，示例 `metrics.json`、`plots/` 目录结构，记录在协作文档。
- **GPU3** 暂留给高负载或紧急任务，启用前需在 `/root/private_data/aa_peptide/student/logs/cluster_usage.md` 备注使用时段与任务负责人。

### 9.3 协作流程
1. **每日同步**: 在 `docs/collab/daily_sync_YYYYMMDD.md` 中更新进度、风险与资源需求。
2. **代码规范**: 所有脚本需支持 `--config` 参数并遵循现有 `src/` 风格；重要模块附简短 `README.md` 说明输入输出。
3. **结果归档**: 训练结束后将 `metrics.json`、主要图表、命令行输出整理至对应 `results/<phase>/<task>/<run_id>/`。
4. **审稿自检**: 每份交付物随附简短清单，注明数据来源、假设前提、评估指标，证明无数据泄露。

### 9.4 首轮里程碑（预计 3 天）
- **Day 1**: 四名智能体完成脚本骨架与文档初稿，提交至各自目录。
- **Day 2**: 交叉评审（互查目录、命名、依赖），在 `daily_sync` 文档中记录问题与修复计划。
- **Day 3**: 汇总阶段结果至 `docs/collab/20241103_phase0-1_brief.md`，确认下一阶段任务与 GPU 调度方案。

### 9.5 监控与质量控制
- **资源监控**: 扩展 `monitor_all.sh` 记录 GPU/CPU 利用率，Agent-B 负责维护。
- **测试门禁**: Agent-D 负责准备最小单元测试模板；任何合入主线的脚本需通过基础测试。
- **风险提醒**: 若任务需访问验证/测试或外部资源，需在协作文档中说明用途与合规措施。

### 9.6 智能体首轮详细任务确认
- **Agent-A 数据工程智能体**
  - 工作目录 `/root/private_data/aa_peptide/student/`；主要数据源位于 `data/uniref50_large/` 与 `data/uniref50_smiles/`。
  - 任务一：在 `scripts/phase0_data_clean/generate_pairs.py` 构建序列-SMILES 配对脚本，输出 `/root/private_data/aa_peptide/student/data/paired_canonical.csv`，包含质量校验日志。
  - 任务二：完成 `scripts/phase0_data_clean/split_dataset.py`，按 70:15:15 比例拆分（与全局规范一致），生成 `data/canonical_splits/{train,valid,test}.csv`。
  - 任务三：基于训练集生成 SMILES 与序列词表，文件保存在 `data/vocabs/vocab_smiles_canonical_v1.txt`、`data/vocabs/vocab_sequence_canonical_v1.txt`，并在 `docs/collab/20241101_data_report.md` 记录统计、异常及与其他智能体的协调事项。
  - 所需目录（若不存在需创建）：`scripts/phase0_data_clean/`、`data/vocabs/`、`data/canonical_splits/`、`docs/collab/`、`logs/phase0/`。

- **Agent-B 双教师蒸馏系统智能体**
  - 核心资源：ESM2 模型 `/root/group_data/qiuleyu/esm2_t33_650M_UR50D` 与 materials SMI-TED `/root/private_data/aa_peptide/materials.smi-ted`；依赖 Agent-A 词表路径。
  - 任务一：在 `scripts/phase1_distill/student_model.py` 设计 `DualModalityStudent` 架构，支持配置化加载与特征融合。
  - 任务二：编写 `scripts/phase1_distill/distill_losses.py`，实现双教师蒸馏损失、温度调度与动态权重；提供最小单元测试示例。
  - 任务三：创建配置模板 `config/phase1/20241101_distill_base.yaml`（含绝对路径和中文注释），以及设计文档 `docs/collab/20241101_distill_notes.md`，列出资源预算与与其他智能体接口。

- **Agent-C ncAA 适配智能体**
  - 任务一：在 `scripts/phase2_adapt/feature_pipeline.py` 实现多模态特征提取与对比学习增强，输出示例脚本 `demo_feature_extraction.py` 与 `README.md`。
  - 任务二：撰写 `docs/collab/20241101_ncaa_plan.md`，定义 `ncaa_master_table` 字段、填充规则与质量验证；同步接口规范 `docs/collab/20241101_interface_spec.md`。
  - 任务三：根据需要创建 `src/data/ncaa_dataloader.py` 与配置 `config/phase2/20241101_ncaa_adapt.yaml`，确保与 Agent-B 768 维嵌入对齐，并与 Agent-A 协调词表扩展。

- **Agent-D 基线评估智能体**
  - 任务一：在 `scripts/phase0_baseline/` 搭建基线训练框架（`train_baselines.py`、`models.py`、`feature_engineering.py`、`evaluation.py`、`statistical_tests.py`、`run_all_baselines.sh`）。
  - 任务二：生成配置模板 `config/phase0/20241101_baseline_*.yaml`，覆盖 RF/XGBoost/MLP/GIN；定义结果输出规范与指标汇总。
  - 任务三：编写协作文档 `docs/collab/20241101_baseline_checklist.md`，记录数据来源、评估流程、显著性检验和与其他智能体的依赖。
  - 结果需落地至 `results/phase0/baseline/<run_id>/`，包含 `metrics.json`、`config.yaml`、预测文件与图表。
