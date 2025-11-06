# 🚨 Phase 3 紧急任务分配指令

**发布时间**: 2024-10-30 13:40
**执行窗口**: 6小时内必须完成
**目标**: 修复问题，充分利用GPU，达成RMSE < 0.70

---

## ⚡ 对话框2 - 最高优先级：修复NaN并训练

**GPU分配**: GPU 1
**预计时间**: 3-4小时
**责任**: 这是当前最关键的任务！

### 立即执行命令

```bash
# 1. 先检查脚本是否存在
ls -la /root/private_data/aa_peptide/student/scripts/improved_contrastive.py

# 2. 修改配置（如果文件存在，修改第577行附近的config）
# 找到config定义，修改为：
config = {
    'batch_size': 16,           # 从32降到16
    'learning_rate': 1e-4,      # 从5e-4降到1e-4
    'warmup_ratio': 0.15,       # 从0.1提高到0.15
    'temperature': 0.2,         # 从0.1提高到0.2
    'gradient_clip': 1.0,       # 添加梯度裁剪
    'max_epochs': 50,           # 减少到50
    'patience': 7,              # early stopping
    'mixed_precision': True,    # 开启混合精度
}

# 3. 启动训练（使用GPU 1）
cd /root/private_data/aa_peptide/student
CUDA_VISIBLE_DEVICES=1 python scripts/improved_contrastive.py 2>&1 | tee logs/phase3_contrastive_fixed.log

# 4. 监控训练（新终端）
watch -n 5 'tail -20 logs/phase3_contrastive_fixed.log'
```

### 验收标准

- ✅ 无NaN loss
- ✅ Train loss < 0.65
- ✅ Val loss < 0.68
- ✅ Alignment > 0.85
- ✅ 训练正常收敛

### 如果仍然NaN

```python
# 进一步降低学习率
config['learning_rate'] = 5e-5
config['warmup_steps'] = 500  # 增加warmup
```

---

## 🔧 对话框4 - 诊断并优化三模态训练

**GPU分配**: GPU 0（继续使用）
**预计时间**: 30分钟诊断 + 4小时训练

### 诊断步骤

```bash
# 1. 检查当前训练状态
ps aux | grep phase2_trimodal | grep -v grep
nvidia-smi -l 1  # 监控GPU利用率

# 2. 查看最新日志
tail -100 /root/private_data/aa_peptide/student/logs/phase2_trimodal_training.log

# 3. 如果训练停滞或GPU利用率持续低于20%，杀掉进程
kill -9 23127  # 或实际的PID

# 4. 优化后重新启动
cd /root/private_data/aa_peptide/student
```

### 优化配置并重启

```python
# 修改 phase2_trimodal_simplified.py 中的配置
config = {
    'batch_size': 8,            # 从24降到8
    'accumulation_steps': 4,    # 梯度累积弥补小batch
    'num_workers': 2,           # 减少数据加载线程
    'learning_rate': 5e-5,      # 降低学习率
    'mixed_precision': True,    # 开启AMP
    'checkpoint_interval': 10,  # 每10 epoch保存
}

# 重新启动训练
CUDA_VISIBLE_DEVICES=0 python phase2_trimodal_simplified.py \
    --resume_from models/phase2_trimodal_best.pt \
    2>&1 | tee logs/phase3_trimodal_optimized.log
```

### 验收标准

- ✅ GPU利用率 > 80%
- ✅ 内存使用 < 20GB
- ✅ Loss稳定下降
- ✅ 4小时内完成训练

---

## 💪 对话框5 - 深度学习Baseline补充

**GPU分配**: GPU 2
**预计时间**: 3-4小时
**任务**: 建立深度学习基准

### 创建深度模型训练脚本

```python
# 创建文件: scripts/deep_learning_baselines.py

import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.data import DataLoader
import pickle
import numpy as np
from sklearn.metrics import mean_squared_error
import json

# 简单的GIN模型
class SimpleGIN(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=128, output_dim=1):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv3 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim)
        )

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        return self.fc(x)

# 训练函数
def train_gin_model():
    # 加载数据
    print("Loading graphs...")
    with open('data/augmented/train_graphs.pkl', 'rb') as f:
        train_graphs = pickle.load(f)[:5000]  # 使用5000个样本

    # 创建DataLoader
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)

    # 初始化模型
    model = SimpleGIN().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # 训练
    model.train()
    for epoch in range(50):
        total_loss = 0
        for batch in train_loader:
            batch = batch.cuda()
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out.squeeze(), batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f'Epoch {epoch}: Loss = {total_loss/len(train_loader):.4f}')

        if epoch % 10 == 0:
            torch.save(model.state_dict(), f'models/gin_epoch_{epoch}.pt')

    return model

if __name__ == "__main__":
    model = train_gin_model()
    print("GIN training completed!")
```

### 执行命令

```bash
cd /root/private_data/aa_peptide/student

# 运行GIN训练
CUDA_VISIBLE_DEVICES=2 python scripts/deep_learning_baselines.py 2>&1 | tee logs/phase3_gin.log

# 并行运行MLP baseline（CPU）
python scripts/mlp_baseline.py 2>&1 | tee logs/phase3_mlp.log &
```

### 验收标准

- ✅ GIN模型 RMSE < 0.80
- ✅ 训练稳定无NaN
- ✅ 完成50 epochs
- ✅ 保存模型checkpoint

---

## 🎯 对话框3 - KG特征工程

**GPU分配**: 不需要GPU
**预计时间**: 1-2小时
**任务**: 将KG转换为可用特征

### 创建KG特征提取脚本

```python
# 创建文件: scripts/kg_feature_extraction.py

import networkx as nx
import numpy as np
import pickle
from node2vec import Node2Vec
import pandas as pd

def extract_kg_features():
    # 加载KG
    print("Loading KG...")
    with open('data/kg/full_ncaa_kg.pkl', 'rb') as f:
        kg = pickle.load(f)

    # Node2Vec embedding
    print("Generating Node2Vec embeddings...")
    node2vec = Node2Vec(
        kg,
        dimensions=64,
        walk_length=30,
        num_walks=200,
        workers=4
    )

    model = node2vec.fit(window=10, min_count=1, batch_words=4)

    # 保存embeddings
    embeddings = {}
    for node in kg.nodes():
        if node.startswith('mol_'):
            embeddings[node] = model.wv[node]

    # 保存
    with open('data/kg/node_embeddings.pkl', 'wb') as f:
        pickle.dump(embeddings, f)

    print(f"Generated embeddings for {len(embeddings)} molecules")

    # 生成统计特征
    stats = {}
    for node in kg.nodes():
        if node.startswith('mol_'):
            stats[node] = {
                'degree': kg.degree(node),
                'clustering': nx.clustering(kg, node),
                'pagerank': nx.pagerank(kg)[node]
            }

    with open('data/kg/graph_statistics.pkl', 'wb') as f:
        pickle.dump(stats, f)

    return embeddings, stats

if __name__ == "__main__":
    embeddings, stats = extract_kg_features()
    print("KG feature extraction completed!")
```

### 执行命令

```bash
cd /root/private_data/aa_peptide/student

# 安装node2vec
pip install node2vec

# 运行特征提取
python scripts/kg_feature_extraction.py 2>&1 | tee logs/phase3_kg_features.log
```

### 验收标准

- ✅ 生成64维embedding
- ✅ 覆盖所有分子节点
- ✅ 计算图统计特征
- ✅ 保存为pkl文件

---

## 🚀 对话框1 - 数据后处理与可视化

**GPU分配**: 不需要GPU
**预计时间**: 1小时
**任务**: 准备最终评估数据

### 任务清单

```bash
# 1. 处理测试数据
cd /root/private_data/aa_peptide/student

# 2. 为测试集生成同样的增强
python scripts/process_test_data.py

# 3. 生成可视化
python scripts/generate_visualizations.py

# 4. 统计报告
python scripts/generate_statistics.py > results/phase3_statistics.txt
```

### 创建可视化脚本

```python
# 创建文件: scripts/generate_visualizations.py

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
import numpy as np

# 读取所有结果
results = {}
results['baseline'] = json.load(open('results/phase2/phase2_baseline_results.json'))

# 创建对比图
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. 模型性能对比
models = list(results['baseline'].keys())
rmse_values = [results['baseline'][m]['test']['rmse'] for m in models]

axes[0,0].bar(models, rmse_values)
axes[0,0].set_title('Model Performance Comparison')
axes[0,0].set_ylabel('RMSE')
axes[0,0].tick_params(axis='x', rotation=45)

# 2. 训练时间对比
train_times = [results['baseline'][m].get('training_time', 0) for m in models]
axes[0,1].bar(models, train_times)
axes[0,1].set_title('Training Time Comparison')
axes[0,1].set_ylabel('Time (seconds)')
axes[0,1].tick_params(axis='x', rotation=45)

# 保存图表
plt.tight_layout()
plt.savefig('visualizations/phase3_comparison.png', dpi=300)
print("Visualizations saved!")
```

### 验收标准

- ✅ 测试数据处理完成
- ✅ 生成对比图表
- ✅ 统计报告完整
- ✅ 可视化清晰

---

## 📋 总体协调要求

### 时间节点

- **T+1小时**: 所有任务启动，GPU满载运行
- **T+3小时**: 对话框2完成训练
- **T+4小时**: 对话框4、5完成训练
- **T+5小时**: 所有特征提取完成
- **T+6小时**: 最终集成测试

### 监控指标

```bash
# 创建监控脚本
cat > monitor.sh << 'EOF'
#!/bin/bash
while true; do
    clear
    echo "=== GPU Status ==="
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
    echo ""
    echo "=== Process Status ==="
    ps aux | grep python | grep -E "phase|baseline|contrastive" | grep -v grep
    echo ""
    echo "=== Latest Logs ==="
    echo "Contrastive:" $(tail -1 logs/phase3_contrastive_fixed.log 2>/dev/null)
    echo "Trimodal:" $(tail -1 logs/phase3_trimodal_optimized.log 2>/dev/null)
    echo "GIN:" $(tail -1 logs/phase3_gin.log 2>/dev/null)
    sleep 10
done
EOF

chmod +x monitor.sh
./monitor.sh
```

### 成功标准

| 任务 | 最低要求 | 目标 | 理想 |
|------|---------|------|------|
| 对话框2 | Loss < 0.70 | < 0.65 | < 0.60 |
| 对话框4 | Align > 0.85 | > 0.88 | > 0.90 |
| 对话框5 | RMSE < 0.80 | < 0.75 | < 0.72 |
| 整体 | 超越0.754 | < 0.70 | < 0.65 |

---

## ⚡ 紧急联系

如果遇到以下问题立即报告：
1. GPU OOM错误
2. NaN loss持续出现
3. 训练停滞超过30分钟
4. 任何异常错误

---

**发布时间**: 2024-10-30 13:40
**执行期限**: 19:40前完成
**总调度师**: 主对话框

## 立即行动！每个GPU都要满载运行！