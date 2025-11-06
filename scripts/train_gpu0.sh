#!/bin/bash
# GPU 0 训练脚本 - 小型模型

echo "=========================================="
echo "GPU 0: 启动小型模型训练 (约2.5M参数)"
echo "=========================================="

cd /root/private_data/aa_peptide/student

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=0

# 启动训练
python scripts/train_parallel.py \
    --gpu 0 \
    --config config/small_model_config.yaml \
    --output checkpoints \
    --name small_model_fixed \
    2>&1 | tee logs/gpu0_small_model.log