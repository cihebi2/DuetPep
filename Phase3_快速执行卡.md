# 🎯 Phase 3 快速执行卡

## 🚨 立即复制给对话框执行！

---

### 对话框2 ⚡ [最紧急 - GPU 1]
```bash
# 修复NaN并训练对比学习
cd /root/private_data/aa_peptide/student
CUDA_VISIBLE_DEVICES=1 python scripts/improved_contrastive.py
# 监控: tail -f logs/phase3_contrastive_fixed.log
```

---

### 对话框4 🔧 [GPU 0]
```bash
# 检查并优化三模态训练
ps aux | grep phase2_trimodal
# 如果需要重启:
kill -9 [PID]
CUDA_VISIBLE_DEVICES=0 python phase2_trimodal_simplified.py --batch_size=8
```

---

### 对话框5 💪 [GPU 2]
```bash
# 深度学习Baseline
cd /root/private_data/aa_peptide/student
CUDA_VISIBLE_DEVICES=2 python scripts/deep_learning_baselines.py
```

---

### 对话框3 🎯 [CPU]
```bash
# KG特征提取
pip install node2vec
python scripts/kg_feature_extraction.py
```

---

### 对话框1 📊 [CPU]
```bash
# 数据后处理
python scripts/generate_visualizations.py
```

---

## 监控命令
```bash
# GPU状态
watch -n 2 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv'

# 进程状态
ps aux | grep python | grep -E "phase|baseline|contrastive"

# 日志
tail -f logs/phase3_*.log
```

---

## ⏱️ 时间线
- **NOW**: 开始执行
- **+3h**: 对话框2完成
- **+4h**: 对话框4,5完成
- **+5h**: 特征提取完成
- **+6h**: 最终测试

---

## 🎯 目标
| 对话框 | 核心指标 | 目标值 |
|--------|---------|--------|
| 2 | Loss | < 0.65 |
| 4 | Alignment | > 0.88 |
| 5 | RMSE | < 0.75 |
| **最终** | **RMSE** | **< 0.70** |

---

**每个GPU必须满载！**
**6小时内完成！**