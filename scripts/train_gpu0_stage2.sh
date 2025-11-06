#!/bin/bash

# Stage 2: ncAA迁移训练 (GPU 0)
# 从Stage 1预训练模型迁移到ncAA数据

export CUDA_VISIBLE_DEVICES=0

echo "=========================================="
echo "Stage 2: ncAA迁移训练 (GPU 0)"
echo "=========================================="
echo "模型: Teacher (50M params, 词表扩展至31 tokens)"
echo "数据: ncAA peptides (6,032 train + 754 valid)"
echo "词表: 31 tokens (ncAA)"
echo "=========================================="

python scripts/train_teacher_stage2.py \
  --pretrained_model checkpoints/teacher_stage1/best_model.pt \
  --data_path data/ncaa_peptides \
  --vocab_json data/vocab_ncaa.json \
  --old_vocab_size 19 \
  --new_vocab_size 31 \
  --batch_size 32 \
  --learning_rate 1e-5 \
  --max_epochs 50 \
  --checkpoint_dir checkpoints/teacher_stage2_ncaa \
  --log_file logs/teacher_stage2_gpu0.log \
  --device cuda:0 \
  --early_stopping_patience 10

echo ""
echo "=========================================="
echo "Stage 2 Training Completed!"
echo "=========================================="
echo "Checkpoint: checkpoints/teacher_stage2_ncaa/best_model.pt"
echo "Log: logs/teacher_stage2_gpu0.log"
echo ""
echo "Next step: Progressive Distillation"
