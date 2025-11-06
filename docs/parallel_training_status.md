# 并行训练状态报告

## 训练开始时间
2025年10月25日 10:42 AM

## 实验配置

### 小型模型 (GPU 0)
- **参数量**: 5.03M
- **配置**:
  - Hidden size: 256
  - Layers: 4
  - Attention heads: 8
  - KV heads: 2 (GQA)
- **训练状态**: 运行中
- **当前进度**: Epoch 1/30, ~170/7302 batches
- **损失变化**: 3.05 → 0.15-0.4
- **GPU内存使用**: ~2.1GB

### 中型模型 (GPU 1)
- **参数量**: 14.41M
- **配置**:
  - Hidden size: 384
  - Layers: 6
  - Attention heads: 12
  - KV heads: 3 (GQA)
- **训练状态**: 运行中
- **当前进度**: Epoch 1/30, ~170/7302 batches
- **损失变化**: 2.91 → 0.15-0.19
- **GPU内存使用**: ~3.6GB

## 关键改进
相比第一次训练的重大改进:

1. ✅ **修复随机token生成bug**:
   - 原代码: `torch.randint(4, 600)` 生成不存在的token ID
   - 修复后: `torch.randint(4, actual_vocab_size)` 使用实际词表大小(19)

2. ✅ **防止动态词表扩展**:
   - 添加`frozen`模式防止训练时词表变化
   - 确保训练/验证词表一致性

3. ✅ **模型大小优化**:
   - 从74.77M参数降到5M和14M
   - 更适合19个token的简单任务

4. ✅ **超参数调整**:
   - 学习率: 5e-4 → 2e-4
   - Batch size: 16 → 32
   - 添加Early stopping机制

## 预期结果

基于当前训练曲线:
- **小型模型**: 预计验证准确率 40-50%
- **中型模型**: 预计验证准确率 45-55%

相比第一次训练的26%准确率，预计有显著提升。

## 监控指标

### 需要关注的指标:
- 验证准确率是否持续上升
- 训练损失是否稳定下降
- 是否出现过拟合迹象
- GPU利用率和内存使用

### 检查点保存:
- `checkpoints/small_model_fixed/`: 小型模型检查点
- `checkpoints/medium_model_fixed/`: 中型模型检查点

## 后续计划

1. 等待第一个epoch完成，检查验证指标
2. 如果验证准确率>40%，继续训练
3. 如果出现过拟合，调整dropout或停止训练
4. 训练完成后对比两个模型性能
5. 选择最佳模型进行知识蒸馏微调

## 命令参考

查看训练进度:
```bash
# 查看GPU使用
nvidia-smi

# 查看训练日志
tail -f logs/gpu0_small_model.log
tail -f logs/gpu1_medium_model.log

# 查看检查点
ls -la checkpoints/small_model_fixed/
ls -la checkpoints/medium_model_fixed/
```