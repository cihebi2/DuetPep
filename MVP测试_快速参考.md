# 🚀 MVP测试快速参考卡片

## 📁 文件结构

```
/root/private_data/aa_peptide/student/
├── tests/
│   ├── test1_smiles_to_graph.py       ← 任务1脚本
│   ├── test2_conformer_generation.py  ← 任务2脚本
│   ├── test3_knowledge_graph.py       ← 任务3脚本
│   ├── test4_dual_contrastive.py      ← 任务4脚本 (需GPU)
│   ├── test5_baseline.py              ← 任务5脚本
│   ├── run_all_tests.sh               ← 汇总运行
│   └── results/
│       ├── test1_graphs.pkl
│       ├── test2_conformers.pkl
│       ├── test3_kg.pkl
│       ├── test4_model.pt
│       ├── test5_baseline_results.json
│       └── summary.txt                ← 最终汇总报告
├── 方案1_可行性测试计划_MVP.md      ← 详细测试计划
├── 任务分发_给其他对话框.md          ← 分发模板
└── 顶刊级ncAA架构创新方案.md        ← 完整方案文档
```

---

## ✅ 验证标准速查

| 测试 | 核心指标 | 通过条件 |
|------|---------|---------|
| Test 1 | Success rate | >= 95% |
| Test 2 | Success rate | >= 85% |
| Test 3 | Num edges | >= 150 |
| Test 4 | Train loss | < 0.5 |
| Test 4 | Alignment | > 0.7 |
| Test 5 | RMSE | 0.5-2.0 |

---

## 🎯 关键命令

### 创建目录
```bash
mkdir -p /root/private_data/aa_peptide/student/tests/results
```

### 运行单个测试
```bash
cd /root/private_data/aa_peptide/student
python tests/test1_smiles_to_graph.py
```

### 运行全部测试
```bash
bash tests/run_all_tests.sh
```

### 查看结果
```bash
cat tests/results/summary.txt
```

---

## 📦 依赖安装

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric torch-scatter torch-sparse
pip install rdkit-pypi xgboost scikit-learn
pip install networkx matplotlib pandas numpy
```

---

## 🔢 数据规模

| 测试 | 数据量 | GPU | 预计时间 |
|------|--------|-----|---------|
| Test 1 | 100 | ❌ | 5分钟 |
| Test 2 | 100 | ❌ | 15分钟 |
| Test 3 | 100 | ❌ | 10分钟 |
| Test 4 | 1,400 | ✅ 1个 | 2小时 |
| Test 5 | 6,786 | (可选) | 30分钟 |

---

## 🎨 输出示例

**成功输出**:
```
Test 1: PASS ✅
  - Success rate: 98%
  - Avg atoms: 42.3

Test 2: PASS ✅
  - Success rate: 88%
  - Avg energy: 68.4 kcal/mol

Test 3: PASS ✅
  - Nodes: 114, Edges: 540

Test 4: PASS ✅
  - Loss: 0.423, Alignment: 0.78

Test 5: PASS ✅
  - XGB RMSE: 0.987 (target to beat)

Overall: ALL PASS ✅
```

**失败输出**:
```
Test 4: FAIL ❌
  - Train loss: 0.823 (> 0.5 threshold)
  - GPU OOM at batch 23

Action: Reduce batch_size from 32 to 16
```

---

## 🚨 常见问题

### Q1: OOM错误 (Test 4)
```python
# 解决: 减小batch_size
config = {
    'batch_size': 16,  # 从32降到16
}
```

### Q2: RDKit解析失败率高 (Test 1/2)
```python
# 检查SMILES格式
invalid_smiles = []
for smi in smiles_list:
    if Chem.MolFromSmiles(smi) is None:
        invalid_smiles.append(smi)
print(f"Invalid: {invalid_smiles}")
```

### Q3: 构象生成失败率高 (Test 2)
```python
# 增加尝试次数
params.maxAttempts = 2000  # 默认1000
```

### Q4: 对比学习不收敛 (Test 4)
```python
# 调整学习率或温度
config = {
    'learning_rate': 5e-5,  # 降低LR
    'temperature': 0.1,     # 提高温度
}
```

---

## 📊 成功判定流程

```
Start MVP Testing
    ↓
Run Tests 1-5
    ↓
All PASS? ──Yes──→ 方案1可行 ──→ 开始完整实施
    │
    No
    ↓
Which failed?
    ├─ Test 1/2 ──→ 数据转换问题 ──→ 简化特征
    ├─ Test 3   ──→ KG问题 ──→ 移除KG模块
    ├─ Test 4   ──→ 对比学习问题 ──→ 调参或换方案3
    └─ Test 5   ──→ Baseline异常 ──→ 检查数据
```

---

## 📈 下一步计划

### MVP通过后:
1. **Week 1-2**: 扩展数据 (6K → 600K增强)
2. **Week 3-5**: 实现4模态 (加入3D + KG)
3. **Week 6-7**: 完整Baseline对比
4. **Week 8-9**: 论文撰写

### Target:
- RMSE < 0.80 (vs XGBoost 0.987)
- 超越PeptideCLM
- 投稿ICLR 2026

---

## 💡 关键技巧

1. **并行执行**: 3个对话框分别跑Test 1-2, 3+5, 4
2. **资源分配**: Test 4独占1个GPU
3. **失败快速**: 遇到连续失败立即停止，报告问题
4. **日志保留**: 所有输出保存到 `tests/results/*.log`
5. **可视化**: 生成图表帮助理解 (loss curve, t-SNE)

---

## 🎯 最终目标

**方案1 完整实施条件**:
```python
if all([
    test1_pass,  # 数据转换可行
    test2_pass,  # 3D生成成功率>85%
    test3_pass,  # KG构建成功
    test4_pass,  # 对比学习收敛
    test5_pass,  # Baseline建立
]):
    print("✅ MVP验证通过，方案1可行！")
    next_action = "开始完整实施ncAA-MoCLR"
else:
    print("⚠️ 需要调整方案或转向方案3")
```

---

**Good Luck! 🚀**
