#!/bin/bash
# 训练监控脚本

while true; do
  clear
  echo "=========================================="
  echo "GPU 1状态:"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader -i 1
  echo ""
  echo "最新训练日志 (后30行):"
  tail -30 logs/phase3_contrastive_fixed.log | grep -E "(Epoch|INFO)"
  echo "=========================================="
  sleep 10
done
