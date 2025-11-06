#!/bin/bash

# Stage 1: 天然AA预训练 (uniref50)
# 在GPU 0上训练50M参数teacher模型

export CUDA_VISIBLE_DEVICES=0

echo "=========================================="
echo "Stage 1: 天然AA预训练 (GPU 0)"
echo "=========================================="
echo "模型: Teacher (50M params)"
echo "数据: uniref50_smiles (233K samples)"
echo "词表: 19 tokens (天然AA)"
echo "=========================================="

python scripts/train_teacher_stage1.py \
  --data_path data/uniref50_smiles \
  --vocab_size 19 \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --max_epochs 30 \
  --checkpoint_dir checkpoints/teacher_stage1 \
  --log_file logs/teacher_stage1_gpu0.log \
  --device cuda:0 \
  --early_stopping_patience 5

echo ""
echo "=========================================="
echo "Stage 1 Training Completed!"
echo "=========================================="
echo "Checkpoint: checkpoints/teacher_stage1/best_model.pt"
echo "Log: logs/teacher_stage1_gpu0.log"
