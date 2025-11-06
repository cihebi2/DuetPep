#!/bin/bash
# GPU 1 训练脚本 - 中型模型

echo "=========================================="
echo "GPU 1: 启动中型模型训练 (约8M参数)"
echo "=========================================="

cd /root/private_data/aa_peptide/student

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=1

# 启动训练
python scripts/train_parallel.py \
    --gpu 0 \
    --config config/medium_model_config.yaml \
    --output checkpoints \
    --name medium_model_fixed \
    2>&1 | tee logs/gpu1_medium_model.log