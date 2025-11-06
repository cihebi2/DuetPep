#!/bin/bash

# 完整的迁移训练Pipeline
# 自动运行从数据准备到Stage 2训练的所有步骤

echo "=========================================="
echo "迁移训练Pipeline - 完整流程"
echo "=========================================="
echo "总预计时间: 13-19小时"
echo "=========================================="

# Phase 1: 数据准备
echo ""
echo "=========================================="
echo "Phase 1: 数据准备"
echo "=========================================="
echo "[1/2] 构建ncAA词表..."
python scripts/build_vocab_ncaa.py

echo ""
echo "[2/2] 准备ncAA数据集..."
python scripts/prepare_ncaa_data.py

echo ""
echo "✓ Phase 1完成！"
echo ""
read -p "按Enter继续到Stage 1训练..."

# Phase 2: Stage 1 - 天然AA预训练
echo ""
echo "=========================================="
echo "Phase 2: Stage 1 - 天然AA预训练"
echo "=========================================="
echo "预计时间: 4-6小时"
echo "=========================================="

bash scripts/train_gpu0_stage1.sh

echo ""
echo "✓ Phase 2完成！Stage 1模型已训练"
echo ""
read -p "按Enter继续到Stage 2训练..."

# Phase 3: Stage 2 - ncAA迁移训练
echo ""
echo "=========================================="
echo "Phase 3: Stage 2 - ncAA迁移训练"
echo "=========================================="
echo "预计时间: 8-12小时"
echo "=========================================="

bash scripts/train_gpu0_stage2.sh

echo ""
echo "✓ Phase 3完成！Stage 2模型已训练"

# 总结
echo ""
echo "=========================================="
echo "Pipeline完成！"
echo "=========================================="
echo "输出文件:"
echo "  - 词表: data/vocab_ncaa.json"
echo "  - 数据: data/ncaa_peptides/"
echo "  - Stage 1: checkpoints/teacher_stage1/best_model.pt"
echo "  - Stage 2: checkpoints/teacher_stage2_ncaa/best_model.pt"
echo ""
echo "下一步:"
echo "  1. 评估Stage 2模型性能"
echo "  2. Progressive Distillation (50M → 14M → 5M)"
echo "  3. 下游任务评估 (膜透性预测, CPP分类)"
echo ""
echo "查看训练日志:"
echo "  - Stage 1: logs/teacher_stage1_gpu0.log"
echo "  - Stage 2: logs/teacher_stage2_gpu0.log"
echo "=========================================="
