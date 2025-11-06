# 🚀 快速启动指南

## 10分钟开始训练

### 1. 安装依赖 (2分钟)

```bash
pip install -r requirements.txt
```

**可能遇到的问题**:
- 如果`bitsandbytes`安装失败,可以跳过,代码会自动回退到标准AdamW
- 如果`deepspeed`安装失败,可以使用纯PyTorch DDP

### 2. 验证环境 (1分钟)

```bash
# 测试模型创建
python -c "from src.models.student_model import create_student_model; model = create_student_model(); print('✓ 模型创建成功')"

# 测试数据加载
python -c "from src.data.dataloader import SMILESTokenizer; tokenizer = SMILESTokenizer(); print('✓ Tokenizer创建成功')"

# 检查GPU
python -c "import torch; print(f'GPU可用: {torch.cuda.is_available()}, 数量: {torch.cuda.device_count()}')"
```

### 3. 数据检查 (1分钟)

```bash
# 查看数据集
ls -lh data/pretrained/
ls -lh data/eval/

# 数据行数
wc -l data/pretrained/train.csv
wc -l data/pretrained/valid.csv
```

### 4. 快速测试训练 (5分钟)

```bash
# 单GPU,小batch,1个epoch快速测试
python scripts/train_distillation.py \
  --train_data data/pretrained/train.csv \
  --val_data data/pretrained/valid.csv \
  --output_dir checkpoints/quick_test \
  --batch_size 8 \
  --num_epochs 1
```

**预期输出**:
```
学生模型创建成功!
总参数量: 42.XX M
蒸馏训练器创建成功!
训练样本数: XXXX
Epoch 0: 100%|████████| XX/XX [XX:XX<00:00, XX.XXit/s, loss=X.XXXX]
Train Metrics: {'accuracy': 0.XXX, 'mcc': 0.XXX, ...}
Val Metrics: {'accuracy': 0.XXX, 'mcc': 0.XXX, ...}
✓ 保存最佳模型
```

### 5. 正式多GPU训练 (选做)

```bash
# 4x GPU训练
torchrun --nproc_per_node=4 scripts/train_distillation.py \
  --train_data data/pretrained/train.csv \
  --val_data data/pretrained/valid.csv \
  --output_dir checkpoints/smited_distill \
  --num_epochs 10
```

## 📊 Jupyter Notebook快速开始

```bash
# 启动Jupyter
jupyter notebook

# 打开 notebooks/01_data_exploration.ipynb
# 运行所有单元查看数据分析
```

## 🔧 配置文件修改

### 调整批次大小(如果内存不足)

编辑 `config/training_config.yaml`:

```yaml
batch_size:
  per_device_train_batch_size: 8  # 从16改为8
  gradient_accumulation_steps: 16  # 从8改为16(保持有效批次512)
```

### 关闭梯度检查点(如果不缺内存但想加速)

编辑 `config/student_config.yaml`:

```yaml
use_gradient_checkpointing: false
```

### 调整学习率

编辑 `config/training_config.yaml`:

```yaml
optimizer:
  learning_rate: 3.0e-4  # 默认5e-4,可以尝试3e-4或1e-3
```

## 🐛 常见问题

### Q1: CUDA Out of Memory
**解决**: 减小batch_size或开启gradient_checkpointing

```yaml
# config/student_config.yaml
use_gradient_checkpointing: true

# config/training_config.yaml
batch_size:
  per_device_train_batch_size: 4
```

### Q2: 训练速度慢
**检查**:
```python
# 在训练脚本中添加
nvidia-smi  # GPU利用率应该>85%
```

**可能原因**:
- DataLoader num_workers太小 → 增加到4-8
- gradient_checkpointing开启 → 关闭(如果内存够)

### Q3: Loss不下降
**尝试**:
- 检查学习率(可能太大或太小)
- 检查数据标签是否正确
- 从更简单的任务开始(更少类别)

### Q4: 没有SMI-TED特征怎么办?
**方案**: 先只用硬标签训练

编辑 `config/distillation_config.yaml`:

```yaml
loss:
  use_soft_labels: false  # 关闭软标签蒸馏
  use_feature_distillation: false  # 关闭特征蒸馏
  alpha_hard: 1.0  # 只用硬标签
```

## 📈 监控训练

### 查看实时日志

```bash
tail -f checkpoints/smited_distill/training_history.json
```

### TensorBoard可视化

```bash
# 如果启用了TensorBoard
tensorboard --logdir runs/
```

### 检查最佳模型

```python
import torch

checkpoint = torch.load('checkpoints/smited_distill/best.pt')
print(f"Best MCC: {checkpoint['best_mcc']:.4f}")
print(f"Epoch: {checkpoint['epoch']}")
print(f"Val Metrics: {checkpoint['val_metrics']}")
```

## 🎯 下一步

1. ✅ **数据探索**: 运行 `notebooks/01_data_exploration.ipynb`
2. ✅ **完整训练**: 使用多GPU训练10 epochs
3. ✅ **元学习**: 实验few-shot ncAA适配
4. ✅ **评估**: 在测试集上评估最终性能

---

**遇到问题?** 查看 `README.md` 的详细文档或提交Issue!
