#!/bin/bash
# 任务2训练脚本 (GPU0)
# 运行freeze和finetune两种策略

cd "$(dirname "$0")/.."

echo "=================================="
echo "任务2: nc-CPP分子形状分类 (GPU0)"
echo "=================================="

# 策略1: Freeze编码器
echo -e "\n[1/2] 策略1: Freeze编码器..."
python scripts/train_task2_shape.py \
    --strategy freeze \
    --epochs 30 \
    --batch_size 32 \
    --learning_rate 1e-3 \
    --gpu 0

# 策略2: Fine-tune整个模型
echo -e "\n[2/2] 策略2: Fine-tune整个模型..."
python scripts/train_task2_shape.py \
    --strategy finetune \
    --epochs 30 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --gpu 0

echo -e "\n=================================="
echo "任务2训练完成!"
echo "=================================="
