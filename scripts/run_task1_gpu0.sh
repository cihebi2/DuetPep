#!/bin/bash
# 任务1训练脚本 (GPU0)
# 运行freeze和finetune两种策略

cd "$(dirname "$0")/.."

echo "=================================="
echo "任务1: nc-CPP渗透性预测 (GPU0)"
echo "=================================="

# 策略1: Freeze编码器
echo -e "\n[1/2] 策略1: Freeze编码器..."
python scripts/train_task1_permeability.py \
    --strategy freeze \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 1e-3 \
    --gpu 0

# 策略2: Fine-tune整个模型
echo -e "\n[2/2] 策略2: Fine-tune整个模型..."
python scripts/train_task1_permeability.py \
    --strategy finetune \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --gpu 0

echo -e "\n=================================="
echo "任务1训练完成!"
echo "=================================="
