#!/bin/bash
# GPU 0 优化训练脚本 - 小型模型 + 大Batch Size

echo "=========================================="
echo "GPU 0: 启动优化小型模型训练"
echo "Batch Size: 128, 预计显存: ~8GB"
echo "=========================================="

cd /root/private_data/aa_peptide/student

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=0

# 启动训练
python scripts/train_parallel.py \
    --gpu 0 \
    --config config/small_model_config.yaml \
    --train-config config/training_config_gpu0.yaml \
    --output checkpoints \
    --name small_model_optimized \
    2>&1 | tee logs/gpu0_optimized.log