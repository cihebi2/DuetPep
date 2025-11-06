#!/bin/bash
# GPU 1 优化训练脚本 - 中型模型 + 大Batch Size

echo "=========================================="
echo "GPU 1: 启动优化中型模型训练"
echo "Batch Size: 96, 预计显存: ~11GB"
echo "=========================================="

cd /root/private_data/aa_peptide/student

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=1

# 启动训练
python scripts/train_parallel.py \
    --gpu 0 \
    --config config/medium_model_config.yaml \
    --train-config config/training_config_gpu1.yaml \
    --output checkpoints \
    --name medium_model_optimized \
    2>&1 | tee logs/gpu1_optimized.log