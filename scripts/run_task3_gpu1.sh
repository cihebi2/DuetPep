#!/bin/bash
# 任务3训练脚本 (GPU1)
# 运行freeze和finetune两种策略

cd "$(dirname "$0")/.."

echo "=================================="
echo "任务3: nc-binding结合亲和力预测 (GPU1)"
echo "=================================="

# 策略1: Freeze编码器
echo -e "\n[1/2] 策略1: Freeze编码器..."
python scripts/train_task3_affinity.py \
    --strategy freeze \
    --epochs 100 \
    --batch_size 16 \
    --learning_rate 1e-3 \
    --dropout 0.2 \
    --gpu 1

# 策略2: Fine-tune整个模型
echo -e "\n[2/2] 策略2: Fine-tune整个模型..."
python scripts/train_task3_affinity.py \
    --strategy finetune \
    --epochs 100 \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --dropout 0.2 \
    --gpu 1

echo -e "\n=================================="
echo "任务3训练完成!"
echo "=================================="
