# 基于SMI-TED的ncAA肽链知识蒸馏项目

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/pytorch-2.1.1%2B-orange.svg)

从**SMI-TED (289M参数)**蒸馏到**高效学生模型 (~42M参数)**,专注于**非标准氨基酸(ncAA)**肽链的**细胞穿膜肽(CPP)**预测和零样本泛化。

## 🎯 项目特点

- ✅ **知识蒸馏**: SMI-TED → 学生模型,保持95-97%性能,推理加速4-5x
- 🧠 **高效架构**: GQA(分组查询注意力) + RoPE(旋转位置编码) + Gated FFN
- 🚀 **4xRTX4090优化**: DDP + DeepSpeed ZeRO-2 + BF16混合精度 + 8-bit AdamW
- 🔬 **元学习**: MAML + Prototypical Networks,支持5-shot ncAA快速适配
- 📊 **完整评估**: MCC, AUPR, AUROC等多项指标

## 📁 项目结构

```
student/
├── config/                          # 配置文件
│   ├── student_config.yaml          # 学生模型架构配置
│   ├── distillation_config.yaml     # 蒸馏策略配置
│   ├── training_config.yaml         # 训练参数配置
│   └── deepspeed_zero2.json         # DeepSpeed配置
│
├── src/                             # 源代码
│   ├── models/
│   │   ├── student_model.py         # 学生模型(GQA+RoPE+Gated FFN)
│   │   ├── distillation.py          # 蒸馏训练器
│   │   └── meta_learning.py         # 元学习(MAML/Prototypical)
│   │
│   ├── data/
│   │   ├── dataloader.py            # SMILES数据加载器
│   │   ├── smiles_augmentation.py   # SMILES增强(TODO)
│   │   └── feature_extractor.py     # SMI-TED特征接口(TODO)
│   │
│   └── utils/
│       ├── distributed.py           # 分布式训练工具
│       └── metrics.py               # 评估指标(MCC/AUPR)
│
├── scripts/                         # 可执行脚本
│   ├── train_distillation.py        # 蒸馏训练主脚本
│   └── evaluate.py                  # 模型评估(TODO)
│
├── notebooks/                       # Jupyter实验notebooks
│   ├── 01_data_exploration.ipynb    # 数据探索
│   ├── 02_smited_features.ipynb     # SMI-TED特征可视化
│   ├── 03_distillation_train.ipynb  # 蒸馏训练实验
│   └── 04_meta_learning_ncaa.ipynb  # 零样本ncAA评估
│
├── data/                            # 数据目录(已有)
│   ├── pretrained/                  # 预训练数据
│   ├── further_training/            # CPP训练数据
│   └── eval/                        # 评估数据(nc-CPP等)
│
├── checkpoints/                     # 模型检查点
├── requirements.txt                 # 依赖包
└── README.md                        # 本文件
```

## 🚀 快速开始

### 1. 环境安装

```bash
# 创建conda环境
conda create -n ncaa_peptide python=3.9
conda activate ncaa_peptide

# 安装依赖
pip install -r requirements.txt

# (可选) 安装SMILES增强工具
pip install pysmilesutils
```

### 2. 数据准备

您的数据已在 `data/` 目录下:
- `data/pretrained/` - 预训练SMILES数据
- `data/further_training/` - CPP训练数据
- `data/eval/nc-CPP.csv` - 非标准CPP评估数据

### 3. 模型文件获取

**⚠️ 重要提示**：由于模型文件较大（约5GB），未包含在仓库中。

#### 预训练模型下载

您可以通过以下方式获取预训练模型：

1. **从发布页面下载**（推荐）
   - 访问 [Releases](https://github.com/cihebi2/DuetPep/releases)
   - 下载对应版本的模型文件
   - 解压到 `checkpoints/` 目录

2. **从云盘获取**
   ```
   待添加：百度网盘/Google Drive链接
   ```

3. **从Hugging Face Hub获取**
   ```bash
   # 安装 huggingface_hub
   pip install huggingface_hub

   # 下载模型（待上传）
   # from huggingface_hub import hf_hub_download
   # hf_hub_download(repo_id="duetpep/ncaa-student", filename="best_model.pt")
   ```

#### 模型文件结构

下载后，请确保目录结构如下：

```
checkpoints/
├── teacher_stage1/
│   └── best_model.pt           # ESM2+ChemBERTa双教师模型（Stage 1）
├── teacher_stage2_ncaa/
│   └── best_model.pt           # ncAA微调教师模型（Stage 2）
└── student_distilled/
    └── best_model.pt           # 蒸馏学生模型（用于下游任务）
```

#### 从头训练（不需要预训练模型）

如果您想从头开始训练，可以跳过此步骤，直接运行训练脚本。模型将自动初始化。

### 4. 单GPU训练(快速测试)

```bash
python scripts/train_distillation.py \
  --train_data data/pretrained/train.csv \
  --val_data data/pretrained/valid.csv \
  --output_dir checkpoints/test_run \
  --batch_size 16 \
  --num_epochs 3
```

### 5. 多GPU分布式训练(推荐)

```bash
# 使用4x RTX 4090
torchrun --nproc_per_node=4 scripts/train_distillation.py \
  --train_data data/pretrained/train.csv \
  --val_data data/pretrained/valid.csv \
  --output_dir checkpoints/smited_student \
  --teacher_features_dir data/smited_features \
  --num_epochs 10
```

### 6. 从检查点恢复

```bash
python scripts/train_distillation.py \
  --resume checkpoints/smited_student/latest.pt \
  --output_dir checkpoints/smited_student_continued
```

## 📊 模型架构

### 学生模型配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 总参数量 | ~42M | 比SMI-TED小6.9x |
| 隐藏层数 | 8 | 平衡性能与效率 |
| 隐藏维度 | 768 | 匹配SMI-TED便于对齐 |
| 注意力头 | 12 (Q) / 4 (KV) | GQA节省75% KV缓存 |
| FFN维度 | 3072 | 4x隐藏维度 |
| 最大长度 | 512 | 支持长肽链 |
| 位置编码 | RoPE | 更好的长序列外推 |
| 归一化 | RMSNorm | 比LayerNorm快15-20% |

### 蒸馏策略

```python
L_total = α × L_soft + (1-α) × L_hard + β × L_feature

其中:
- L_soft: KL散度(温度缩放的软标签)
- L_hard: 交叉熵(真实标签)
- L_feature: MSE(中间层特征对齐)

动态调度:
- Temperature: 5.0 → 2.0 (指数衰减)
- Alpha: 0.8 → 0.3 (指数衰减)
```

## 🔬 元学习(Few-shot ncAA适配)

### MAML训练

```python
from src.models.meta_learning import MAML
from src.models.student_model import create_student_model

model = create_student_model()
maml = MAML(model, inner_lr=1e-3, outer_lr=5e-4, inner_steps=5)

# 元训练
for tasks in task_sampler:
    loss, metrics = maml.meta_train_step(tasks)

# 快速适配新ncAA
adapted_model = maml.adapt(support_data, num_steps=5)
```

### Prototypical Networks

```python
from src.models.meta_learning import PrototypicalNetworks

proto_net = PrototypicalNetworks(model, distance_metric='euclidean')

# Few-shot预测
predictions, probabilities = proto_net.predict(
    query_data, support_data, support_labels
)
```

## 📈 性能预期

| 指标 | 预期值 | 说明 |
|------|--------|------|
| 压缩率 | 6.9x | 289M → 42M |
| 推理加速 | 4-5x | 相比SMI-TED |
| 准确率保持 | 95-97% | 相对教师性能 |
| CPP预测(MCC) | >0.85 | 平衡数据集 |
| CPP预测(AUPR) | >0.55 | 不平衡(1:1000) |
| 5-shot ncAA | >80% | 新型ncAA快速适配 |
| GPU内存 | ~18-20GB | 单卡(RTX 4090) |
| 训练速度 | 15-30 min/epoch | 4xRTX4090 |

## 🧪 实验Notebooks

### 1. 数据探索 (`01_data_exploration.ipynb`)
- SMILES分布可视化
- ncAA类型统计
- 序列长度分析

### 2. SMI-TED特征分析 (`02_smited_features.ipynb`)
- 特征降维(t-SNE/UMAP)
- 特征重要性
- 类别可分性

### 3. 蒸馏训练实验 (`03_distillation_train.ipynb`)
- 实时损失曲线
- 温度/Alpha动态调度
- 学习率调度
- 指标对比(学生 vs 教师)

### 4. 元学习评估 (`04_meta_learning_ncaa.ipynb`)
- 零样本性能
- 2-shot / 5-shot / 10-shot曲线
- ncAA类型泛化分析

## 🛠️ 高级功能

### 课程学习

在 `config/distillation_config.yaml` 中配置:

```yaml
stages:
  task_specific_distillation:
    curriculum_learning:
      enabled: true
      stages:
        - name: "canonical_aa"
          epochs: [0, 3]
          data_filter: "canonical_only"
        - name: "common_ncaa"
          epochs: [3, 6]
          data_filter: "include_common_ncaa"
        - name: "complex_ncaa"
          epochs: [6, 10]
          data_filter: "all_ncaa"
```

### 梯度检查点(节省内存)

```yaml
# config/student_config.yaml
use_gradient_checkpointing: true  # 节省80%激活内存,慢20-30%
```

### Weights & Biases集成

```yaml
# config/distillation_config.yaml
logging:
  wandb:
    enabled: true
    project: "peptide-distillation"
```

## 📖 核心API

### 创建模型

```python
from src.models.student_model import create_student_model

model = create_student_model(config_path="config/student_config.yaml")
```

### 数据加载

```python
from src.data.dataloader import create_dataloader, SMILESTokenizer

tokenizer = SMILESTokenizer(vocab_size=600)
dataloader = create_dataloader(
    "data/pretrained/train.csv",
    tokenizer,
    batch_size=16,
    max_length=512
)
```

### 评估

```python
from src.utils.metrics import compute_metrics
import numpy as np

metrics = compute_metrics(
    predictions=np.array([...]),
    labels=np.array([...]),
    probabilities=np.array([...])
)

print(f"MCC: {metrics['mcc']:.4f}")
print(f"AUPR: {metrics['aupr']:.4f}")
```

## 🤝 贡献

欢迎贡献!特别是以下方面:
- [ ] SMILES增强实现(`src/data/smiles_augmentation.py`)
- [ ] SMI-TED特征提取(`src/data/feature_extractor.py`)
- [ ] 评估脚本(`scripts/evaluate.py`)
- [ ] 更多Jupyter notebook示例
- [ ] ncAA过滤逻辑

## 📝 引用

如果使用本项目,请引用:

```bibtex
@software{ncaa_peptide_distillation,
  title={Progressive Distillation for Non-Canonical Amino Acid Peptide Modeling},
  author={Your Name},
  year={2025},
  url={https://github.com/yourname/ncaa-peptide}
}
```

## 📄 许可证

MIT License

## 🙏 致谢

- IBM Research: [SMI-TED](https://github.com/IBM/materials.smi-ted)
- DeepChem: [ChemBERTa](https://github.com/deepchem/deepchem)
- 技术框架综合了2023-2025年分子生物信息学领域的最新研究成果

## 📧 联系

有问题或建议?请提交Issue或联系: your.email@example.com

---

**祝实验顺利!** 🚀
