# 🧪 ncAA-MoCLR 可行性测试计划 (MVP)

**版本**: v1.0
**日期**: 2025-10-30
**资源**: 3x RTX 4090 (24GB each)
**目标**: 验证方案1核心技术的可行性
**时间**: 1-2周

---

## 📋 总体策略

**原则**: 不完整实现，只验证**关键技术可行性**

**验证目标**:
1. ✅ 数据转换可行 (SMILES → 2D/3D)
2. ✅ 小规模KG可构建
3. ✅ 双模态对比学习收敛
4. ✅ 性能初步验证 (vs baseline)
5. ✅ GPU内存可控

**成功标准**: 5个测试全部通过 → 方案1可行 → 开始完整实施

---

## 🎯 5个独立测试任务

### 测试1: SMILES → 2D分子图转换
### 测试2: 3D构象生成
### 测试3: 简化KG构建 (100分子)
### 测试4: 双模态对比学习 (1D+2D)
### 测试5: Baseline对比 (RF + XGBoost)

---

## 📝 测试1: SMILES → 2D分子图转换

### 任务描述
将ncAA的SMILES字符串转换为PyTorch Geometric格式的分子图。

### 输入数据
- 文件: `/root/private_data/aa_peptide/student/data/ncaa_peptides/train.csv`
- 数量: 100条样本 (抽样)
- 格式: CSV with columns [id, smiles, permeability, ...]

### 脚本位置
```
/root/private_data/aa_peptide/student/tests/test1_smiles_to_graph.py
```

### 脚本功能
1. 读取100条SMILES
2. 使用RDKit转换为分子对象
3. 提取原子特征 (9维):
   - atom_type (C, N, O, S, Cl, Br) - one-hot (6维)
   - formal_charge (1维)
   - chirality (1维)
   - num_Hs (1维)
4. 提取边特征 (4维):
   - bond_type (SINGLE, DOUBLE, TRIPLE, AROMATIC) - one-hot (4维)
5. 构建PyG Data对象
6. 保存到pickle

### 输出格式
```python
# 输出文件
/root/private_data/aa_peptide/student/tests/results/test1_graphs.pkl

# 数据结构 (list of PyG Data)
[
    Data(
        x=[num_atoms, 9],        # 原子特征矩阵
        edge_index=[2, num_edges], # 边索引
        edge_attr=[num_edges, 4],  # 边特征
        smiles='...',              # 原始SMILES
        y=permeability_value       # 标签
    ),
    ...
]
```

### 验证标准
```python
# 1. 成功率 (必须 >= 95%)
success_rate = num_valid_graphs / 100

# 2. 特征维度正确
assert all(data.x.shape[1] == 9 for data in graphs)
assert all(data.edge_attr.shape[1] == 4 for data in graphs)

# 3. 无NaN值
assert not any(torch.isnan(data.x).any() for data in graphs)

# 4. 平均原子数合理 (10-100)
avg_num_atoms = np.mean([data.x.shape[0] for data in graphs])
assert 10 <= avg_num_atoms <= 100
```

### 失败条件
- ❌ 成功率 < 95%
- ❌ 出现NaN或Inf
- ❌ 原子数异常 (< 5 or > 200)

### 预期输出
```
========================================
Test 1: SMILES → 2D Graph Conversion
========================================

Processing 100 SMILES...
  ✓ Successfully converted: 98/100
  ✗ Failed: 2/100
    - SMILES #45: Invalid aromatic structure
    - SMILES #78: Unsupported bond type

Statistics:
  - Avg num atoms: 42.3 ± 15.2
  - Avg num bonds: 44.1 ± 16.3
  - Atom features: 9D (✓)
  - Edge features: 4D (✓)

Validation:
  ✓ Success rate: 98.0% (>= 95%)
  ✓ Feature dimensions correct
  ✓ No NaN/Inf values
  ✓ Average atoms in range [10, 100]

RESULT: PASS ✅

Output saved to: tests/results/test1_graphs.pkl
```

---

## 📝 测试2: 3D构象生成

### 任务描述
为ncAA分子生成3D坐标构象，验证RDKit ETKDG算法的成功率。

### 输入数据
- 文件: `/root/private_data/aa_peptide/student/data/ncaa_peptides/train.csv`
- 数量: 100条样本 (与测试1相同)
- 格式: CSV with SMILES

### 脚本位置
```
/root/private_data/aa_peptide/student/tests/test2_conformer_generation.py
```

### 脚本功能
1. 读取100条SMILES
2. 使用RDKit的ETKDG v3生成构象
3. MMFF力场优化 (maxIters=500)
4. 提取3D坐标 [num_atoms, 3]
5. 计算能量 (MMFF energy)
6. 保存构象

### 输出格式
```python
# 输出文件
/root/private_data/aa_peptide/student/tests/results/test2_conformers.pkl

# 数据结构
[
    {
        'smiles': 'C(C)C(=O)N...',
        'coords': tensor([num_atoms, 3]),  # 3D坐标
        'energy': 45.3,                    # MMFF能量 (kcal/mol)
        'num_atoms': 42,
        'success': True
    },
    ...
]
```

### 验证标准
```python
# 1. 成功率 (必须 >= 85%)
success_rate = num_successful / 100

# 2. 坐标维度正确
assert all(conf['coords'].shape[1] == 3 for conf in conformers if conf['success'])

# 3. 能量合理 (< 500 kcal/mol)
energies = [c['energy'] for c in conformers if c['success']]
assert all(e < 500 for e in energies)

# 4. 几何合理性 (原子间距离 > 0.5 Å)
def check_geometry(coords):
    dists = torch.cdist(coords, coords)
    # 移除对角线 (自身距离)
    dists = dists + torch.eye(len(coords)) * 1000
    return (dists.min() > 0.5).item()

assert all(check_geometry(c['coords']) for c in conformers if c['success'])
```

### 失败条件
- ❌ 成功率 < 85%
- ❌ 能量异常高 (> 500 kcal/mol)
- ❌ 原子重叠 (distance < 0.5 Å)

### 预期输出
```
========================================
Test 2: 3D Conformer Generation
========================================

Processing 100 molecules...
  ✓ Successfully generated: 88/100
  ✗ Failed: 12/100
    - Embedding failed: 8
    - Optimization failed: 4

Statistics:
  - Avg energy: 68.4 ± 32.1 kcal/mol
  - Energy range: [12.3, 245.6]
  - Avg num atoms: 42.3

Validation:
  ✓ Success rate: 88.0% (>= 85%)
  ✓ Coordinate dimensions: [N, 3] ✓
  ✓ All energies < 500 kcal/mol
  ✓ No atom overlaps (min distance > 0.5 Å)

RESULT: PASS ✅

Output saved to: tests/results/test2_conformers.pkl
```

### 关键参数
```python
# RDKit ETKDG v3参数
params = AllChem.ETKDGv3()
params.randomSeed = 42
params.numThreads = 4
params.maxAttempts = 1000  # 增加尝试次数
```

---

## 📝 测试3: 简化KG构建 (100分子)

### 任务描述
在100个ncAA分子上构建小型知识图谱，验证KG构建算法。

### 输入数据
- 文件: `/root/private_data/aa_peptide/student/data/ncaa_peptides/train.csv`
- 数量: 100条样本
- 格式: CSV with [id, smiles, permeability, affinity, shape]

### 脚本位置
```
/root/private_data/aa_peptide/student/tests/test3_knowledge_graph.py
```

### 脚本功能
1. 加载100个分子
2. 识别ncAA修饰:
   - D-amino acids (检测D-, d-)
   - Halogenation (F, Cl, Br)
   - N-methylation (检测N-Me, NMe)
   - Cyclization (检测c[, cyclo)
3. 计算分子相似性 (Tanimoto, threshold=0.7)
4. 构建NetworkX MultiDiGraph
5. 添加性质节点和边
6. 统计分析 → 添加因果边

### 输出格式
```python
# 输出文件
/root/private_data/aa_peptide/student/tests/results/test3_kg.pkl

# 数据结构 (NetworkX MultiDiGraph)
G = nx.MultiDiGraph()

# 节点类型
G.nodes[mol_id] = {
    'type': 'molecule',
    'smiles': '...',
    'permeability': -6.5
}
G.nodes['Cl'] = {'type': 'modification', 'category': 'halogen'}
G.nodes['high_perm'] = {'type': 'property'}

# 边类型
G.edges[mol_id, 'Cl'] = {'type': 'HAS_MOD'}
G.edges[mol1, mol2] = {'type': 'SIMILAR_TO', 'weight': 0.85}
G.edges[mol_id, 'high_perm'] = {'type': 'HAS_PROPERTY'}
G.edges['Cl', 'high_perm'] = {'type': 'CAUSES', 'confidence': 0.78}
```

### 验证标准
```python
# 1. 节点数合理
num_nodes = len(G.nodes())
assert 100 <= num_nodes <= 200  # 100分子 + 修饰 + 性质

# 2. 边数量合理
num_edges = len(G.edges())
assert num_edges >= 150  # 至少每个分子1.5条边

# 3. 节点类型分布
node_types = [G.nodes[n]['type'] for n in G.nodes()]
assert node_types.count('molecule') == 100
assert node_types.count('modification') >= 5
assert node_types.count('property') >= 3

# 4. 边类型齐全
edge_types = set(d['type'] for u, v, d in G.edges(data=True))
assert 'HAS_MOD' in edge_types
assert 'SIMILAR_TO' in edge_types
assert 'HAS_PROPERTY' in edge_types

# 5. 相似性边合理
sim_edges = [(u, v, d['weight']) for u, v, d in G.edges(data=True)
             if d['type'] == 'SIMILAR_TO']
assert all(0.7 <= w <= 1.0 for u, v, w in sim_edges)
```

### 失败条件
- ❌ 节点数 < 100 (至少包含所有分子)
- ❌ 没有修饰节点 (说明检测失败)
- ❌ 没有相似性边 (算法问题)
- ❌ 相似性权重不在[0.7, 1.0]

### 预期输出
```
========================================
Test 3: Knowledge Graph Construction
========================================

Processing 100 molecules...

Detected modifications:
  - Halogenation (Cl): 23 molecules
  - Halogenation (F): 12 molecules
  - Halogenation (Br): 5 molecules
  - N-methylation: 8 molecules
  - D-amino acid: 15 molecules
  - Cyclization: 31 molecules

Computing similarity (Tanimoto threshold=0.7)...
  - Total pairs checked: 4,950
  - Similar pairs found: 234 (4.7%)

Building graph...
  - Molecule nodes: 100
  - Modification nodes: 8
  - Property nodes: 6
  - Total nodes: 114

  - HAS_MOD edges: 94
  - SIMILAR_TO edges: 234
  - HAS_PROPERTY edges: 200
  - CAUSES edges: 12 (from statistical analysis)
  - Total edges: 540

Validation:
  ✓ Node count in range [100, 200]: 114 ✓
  ✓ Edge count >= 150: 540 ✓
  ✓ Node types correct (100 mol + 8 mod + 6 prop)
  ✓ All edge types present
  ✓ Similarity weights in [0.7, 1.0]

Statistical findings:
  - Cl → high_permeability (confidence: 0.78, n=18/23)
  - Cyclic → Circle shape (confidence: 0.87, n=27/31)

RESULT: PASS ✅

Output saved to: tests/results/test3_kg.pkl
Visualization: tests/results/test3_kg_viz.png
```

### 可视化输出
```python
# 生成KG可视化 (使用NetworkX + Matplotlib)
import matplotlib.pyplot as plt
import networkx as nx

# 分层布局
pos = nx.spring_layout(G, k=0.5, iterations=50)

# 节点颜色
node_colors = []
for n in G.nodes():
    if G.nodes[n]['type'] == 'molecule':
        node_colors.append('lightblue')
    elif G.nodes[n]['type'] == 'modification':
        node_colors.append('orange')
    else:
        node_colors.append('lightgreen')

# 绘制
nx.draw(G, pos, node_color=node_colors, with_labels=False,
        node_size=50, alpha=0.7)
plt.savefig('tests/results/test3_kg_viz.png', dpi=150)
```

---

## 📝 测试4: 双模态对比学习 (1D+2D)

### 任务描述
简化版多模态对比学习，只用**SMILES (1D) + Graph (2D)**，验证对比学习收敛性。

### 输入数据
- 训练集: 1,000条样本 (从6,032中抽样)
- 验证集: 200条样本
- 测试集: 200条样本
- 来源: `data/ncaa_peptides/train.csv`, `valid.csv`, `test.csv`

### 脚本位置
```
/root/private_data/aa_peptide/student/tests/test4_dual_contrastive.py
```

### 模型架构
```python
class DualModalEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        # 1D: SMILES Encoder (简化版Transformer)
        self.smiles_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=256, nhead=4),
            num_layers=3
        )
        self.smiles_projection = nn.Linear(256, 128)  # 投影到共享空间

        # 2D: Graph Encoder (2层GIN)
        self.graph_conv1 = GINConv(nn.Linear(9, 128))
        self.graph_conv2 = GINConv(nn.Linear(128, 128))

    def forward_smiles(self, smiles_tokens):
        h = self.smiles_encoder(smiles_tokens)
        h = h.mean(dim=1)  # 全局池化
        return self.smiles_projection(h)  # [batch, 128]

    def forward_graph(self, graph_data):
        x, edge_index = graph_data.x, graph_data.edge_index
        x = F.relu(self.graph_conv1(x, edge_index))
        x = self.graph_conv2(x, edge_index)
        return global_mean_pool(x, graph_data.batch)  # [batch, 128]

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temp = temperature

    def forward(self, h_smiles, h_graph):
        # L2 normalize
        h_smiles = F.normalize(h_smiles, dim=1)
        h_graph = F.normalize(h_graph, dim=1)

        # 相似度矩阵
        sim = torch.matmul(h_smiles, h_graph.T) / self.temp

        # InfoNCE loss
        labels = torch.arange(len(h_smiles), device=h_smiles.device)
        loss = F.cross_entropy(sim, labels)

        return loss
```

### 训练配置
```python
# 超参数
config = {
    'batch_size': 32,
    'learning_rate': 1e-4,
    'epochs': 20,
    'temperature': 0.07,
    'device': 'cuda:0',  # 只用1个GPU
}

# 早停
early_stopping = {
    'patience': 5,
    'min_delta': 0.001
}
```

### 输出格式
```python
# 输出文件
/root/private_data/aa_peptide/student/tests/results/test4_training_log.json

# 数据结构
{
    'config': {...},
    'history': {
        'train_loss': [1.234, 0.987, ...],
        'val_loss': [1.456, 1.123, ...],
        'epoch_times': [45.2, 43.8, ...]
    },
    'best_epoch': 12,
    'best_val_loss': 0.456,
    'final_metrics': {
        'alignment_score': 0.78,  # cosine similarity
        'convergence': True
    }
}

# 模型checkpoint
/root/private_data/aa_peptide/student/tests/results/test4_model.pt
```

### 验证标准
```python
# 1. 损失收敛 (训练loss < 0.5)
assert final_train_loss < 0.5

# 2. 验证集不过拟合 (val_loss 与 train_loss 差距 < 0.2)
assert abs(final_val_loss - final_train_loss) < 0.2

# 3. 对齐质量 (余弦相似度 > 0.7)
def compute_alignment(model, test_loader):
    similarities = []
    for batch in test_loader:
        h_smiles = model.forward_smiles(batch['smiles'])
        h_graph = model.forward_graph(batch['graph'])
        sim = F.cosine_similarity(h_smiles, h_graph).mean()
        similarities.append(sim.item())
    return np.mean(similarities)

alignment = compute_alignment(model, test_loader)
assert alignment > 0.7

# 4. GPU内存可控 (< 20GB)
max_memory = torch.cuda.max_memory_allocated() / 1e9
assert max_memory < 20  # GB
```

### 失败条件
- ❌ 训练损失不收敛 (> 0.5)
- ❌ 过拟合严重 (val_loss - train_loss > 0.3)
- ❌ 对齐质量差 (< 0.6)
- ❌ GPU内存超限 (> 20GB)
- ❌ OOM错误

### 预期输出
```
========================================
Test 4: Dual-Modal Contrastive Learning
========================================

Configuration:
  - Training samples: 1,000
  - Validation samples: 200
  - Test samples: 200
  - Batch size: 32
  - Learning rate: 1e-4
  - Device: cuda:0

Model:
  - SMILES Encoder: Transformer (3 layers, 256d)
  - Graph Encoder: GIN (2 layers, 128d)
  - Shared space: 128d
  - Total parameters: 2.3M

Training...
Epoch 1/20  | Train Loss: 1.234 | Val Loss: 1.456 | Time: 45.2s | Mem: 8.3GB
Epoch 2/20  | Train Loss: 0.987 | Val Loss: 1.123 | Time: 43.8s | Mem: 8.3GB
...
Epoch 12/20 | Train Loss: 0.423 | Val Loss: 0.456 | Time: 44.1s | Mem: 8.3GB ⭐
Epoch 13/20 | Train Loss: 0.412 | Val Loss: 0.465 | Time: 43.9s | Mem: 8.3GB
...
Early stopping at epoch 17 (no improvement for 5 epochs)

Best model: Epoch 12

Final Metrics:
  - Train loss: 0.423
  - Val loss: 0.456
  - Alignment score: 0.78
  - Max GPU memory: 8.3 GB

Validation:
  ✓ Training loss < 0.5: 0.423 ✓
  ✓ No overfitting (|val-train| < 0.2): 0.033 ✓
  ✓ Alignment score > 0.7: 0.78 ✓
  ✓ GPU memory < 20GB: 8.3 GB ✓

RESULT: PASS ✅

Outputs:
  - Training log: tests/results/test4_training_log.json
  - Best model: tests/results/test4_model.pt
  - Loss curves: tests/results/test4_loss_curve.png
```

### 可视化
```python
# 损失曲线
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Contrastive Loss')

plt.subplot(1, 2, 2)
# t-SNE可视化对齐
embeddings_smiles = []
embeddings_graph = []
for batch in test_loader:
    embeddings_smiles.append(model.forward_smiles(batch['smiles']))
    embeddings_graph.append(model.forward_graph(batch['graph']))

from sklearn.manifold import TSNE
tsne = TSNE(n_components=2)
combined = torch.cat([torch.cat(embeddings_smiles), torch.cat(embeddings_graph)])
embedded = tsne.fit_transform(combined.cpu().numpy())

plt.scatter(embedded[:len(embeddings_smiles), 0], embedded[:len(embeddings_smiles), 1],
            c='blue', alpha=0.5, label='SMILES')
plt.scatter(embedded[len(embeddings_smiles):, 0], embedded[len(embeddings_smiles):, 1],
            c='red', alpha=0.5, label='Graph')
plt.legend()
plt.title('Embedding Alignment (t-SNE)')

plt.savefig('tests/results/test4_loss_curve.png', dpi=150)
```

---

## 📝 测试5: Baseline对比 (RF + XGBoost)

### 任务描述
训练传统机器学习baseline，验证能否超越它们。

### 输入数据
- 训练集: `data/ncaa_peptides/train.csv` (完整6,032条)
- 测试集: `data/ncaa_peptides/test.csv` (754条)

### 脚本位置
```
/root/private_data/aa_peptide/student/tests/test5_baseline.py
```

### 模型配置
```python
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from rdkit.Chem import AllChem

# 特征提取: ECFP4 (Extended Connectivity Fingerprints)
def smiles_to_ecfp4(smiles, radius=2, nBits=2048):
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits)
    return np.array(fp)

# Baseline 1: Random Forest
rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

# Baseline 2: XGBoost
xgb_model = XGBRegressor(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    tree_method='gpu_hist',  # 使用GPU加速
    gpu_id=0
)
```

### 输出格式
```python
# 输出文件
/root/private_data/aa_peptide/student/tests/results/test5_baseline_results.json

# 数据结构
{
    'task1_permeability': {
        'random_forest': {
            'train_rmse': 0.234,
            'test_rmse': 1.023,
            'test_mae': 0.678,
            'test_r2': 0.245,
            'training_time': 45.2  # seconds
        },
        'xgboost': {
            'train_rmse': 0.187,
            'test_rmse': 0.987,
            'test_mae': 0.645,
            'test_r2': 0.289,
            'training_time': 23.4
        }
    }
}
```

### 验证标准
```python
# 1. 训练成功 (无异常)
assert 'random_forest' in results
assert 'xgboost' in results

# 2. RMSE合理范围 (0.5 ~ 2.0)
assert 0.5 < results['random_forest']['test_rmse'] < 2.0
assert 0.5 < results['xgboost']['test_rmse'] < 2.0

# 3. XGBoost应优于RF (经验)
assert results['xgboost']['test_rmse'] <= results['random_forest']['test_rmse']

# 4. R² > 0 (模型有效)
assert results['random_forest']['test_r2'] > 0
assert results['xgboost']['test_r2'] > 0
```

### 失败条件
- ❌ 训练报错
- ❌ RMSE异常 (< 0.3 or > 3.0)
- ❌ R² < 0 (模型无效)

### 预期输出
```
========================================
Test 5: Baseline Models (RF + XGBoost)
========================================

Feature extraction: ECFP4 (radius=2, nBits=2048)
  - Training samples: 6,032
  - Test samples: 754

Training Random Forest...
  - n_estimators: 500
  - max_depth: 20
  - Training time: 45.2s
  - Train RMSE: 0.234
  - Test RMSE: 1.023
  - Test MAE: 0.678
  - Test R²: 0.245

Training XGBoost...
  - n_estimators: 500
  - max_depth: 10
  - Training time: 23.4s (GPU accelerated)
  - Train RMSE: 0.187
  - Test RMSE: 0.987
  - Test MAE: 0.645
  - Test R²: 0.289

Comparison:
  - XGBoost outperforms RF by 3.5% (RMSE)

Validation:
  ✓ Both models trained successfully
  ✓ RMSE in reasonable range [0.5, 2.0]
  ✓ XGBoost <= RF (as expected)
  ✓ R² > 0 (models are effective)

RESULT: PASS ✅

Baseline established:
  - Target to beat: RMSE < 0.987 (XGBoost)
  - For方案1 to be successful, must achieve RMSE < 0.80

Output saved to: tests/results/test5_baseline_results.json
```

---

## 📊 汇总验证

### 总体验证脚本
```
/root/private_data/aa_peptide/student/tests/run_all_tests.sh
```

```bash
#!/bin/bash

echo "========================================"
echo "Running All MVP Tests"
echo "========================================"

# Test 1
echo "Running Test 1: SMILES → 2D Graph..."
python tests/test1_smiles_to_graph.py > tests/results/test1.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Test 1: PASS"
else
    echo "✗ Test 1: FAIL"
    exit 1
fi

# Test 2
echo "Running Test 2: 3D Conformer Generation..."
python tests/test2_conformer_generation.py > tests/results/test2.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Test 2: PASS"
else
    echo "✗ Test 2: FAIL"
    exit 1
fi

# Test 3
echo "Running Test 3: Knowledge Graph..."
python tests/test3_knowledge_graph.py > tests/results/test3.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Test 3: PASS"
else
    echo "✗ Test 3: FAIL"
    exit 1
fi

# Test 4
echo "Running Test 4: Dual-Modal Contrastive Learning..."
python tests/test4_dual_contrastive.py > tests/results/test4.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Test 4: PASS"
else
    echo "✗ Test 4: FAIL"
    exit 1
fi

# Test 5
echo "Running Test 5: Baseline Models..."
python tests/test5_baseline.py > tests/results/test5.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Test 5: PASS"
else
    echo "✗ Test 5: FAIL"
    exit 1
fi

echo ""
echo "========================================"
echo "All Tests Completed!"
echo "========================================"
echo ""
echo "Summary:"
cat tests/results/summary.txt
```

### 汇总报告格式
```
/root/private_data/aa_peptide/student/tests/results/summary.txt
```

```
========================================
MVP Test Summary
========================================
Date: 2025-10-30
Time: 14:32:15

Test 1: SMILES → 2D Graph        [PASS ✓]
  - Success rate: 98%
  - Avg atoms: 42.3

Test 2: 3D Conformer Generation  [PASS ✓]
  - Success rate: 88%
  - Avg energy: 68.4 kcal/mol

Test 3: Knowledge Graph          [PASS ✓]
  - Nodes: 114 (100 mol + 8 mod + 6 prop)
  - Edges: 540

Test 4: Contrastive Learning     [PASS ✓]
  - Final loss: 0.423
  - Alignment: 0.78
  - GPU memory: 8.3 GB

Test 5: Baseline Models          [PASS ✓]
  - RF RMSE: 1.023
  - XGB RMSE: 0.987 ⭐ (target to beat)

========================================
Overall Result: ALL PASS ✅
========================================

Conclusion:
✓ 方案1核心技术可行
✓ 可以开始完整实施

Next Steps:
1. 扩展到完整数据集 (6K → 600K增强)
2. 实现4模态融合 (加入3D + KG)
3. 训练完整模型
4. 超越baseline (target: RMSE < 0.80)
```

---

## 🔧 依赖环境

### 必需Python包
```bash
# 核心依赖
pip install torch==2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric torch-scatter torch-sparse
pip install rdkit-pypi
pip install xgboost scikit-learn
pip install networkx matplotlib seaborn
pip install pandas numpy scipy

# 可选 (可视化)
pip install plotly kaleido
```

### GPU要求
- 测试1-3: 不需要GPU (CPU即可)
- 测试4: 1x RTX 4090 (预计使用8-10GB)
- 测试5: 1x GPU (XGBoost GPU加速，可选)

---

## 📋 任务分发清单

### 分发给其他对话框的信息

**任务包结构**:
```
Task Package:
├─ Task ID: test1_smiles_to_graph
├─ Description: Convert SMILES to PyG graphs
├─ Input: /root/private_data/aa_peptide/student/data/ncaa_peptides/train.csv
├─ Script: /root/private_data/aa_peptide/student/tests/test1_smiles_to_graph.py
├─ Output: /root/private_data/aa_peptide/student/tests/results/test1_graphs.pkl
├─ Validation: success_rate >= 95%, no NaN, avg_atoms in [10,100]
└─ Expected time: 10-20 minutes
```

### 对话框指令模板

```markdown
请你实现以下测试任务:

**任务**: Test 1 - SMILES to 2D Graph Conversion

**详细需求**:
见文档 `/root/private_data/aa_peptide/student/方案1_可行性测试计划_MVP.md` 中的"测试1"部分

**关键信息**:
- 输入文件: `data/ncaa_peptides/train.csv` (取前100条)
- 输出位置: `tests/results/test1_graphs.pkl`
- 脚本位置: `tests/test1_smiles_to_graph.py`
- 验证标准:
  - Success rate >= 95%
  - Feature dims: x=[N,9], edge_attr=[M,4]
  - No NaN/Inf
  - Avg atoms in [10, 100]

**输出要求**:
1. 创建脚本 `tests/test1_smiles_to_graph.py`
2. 运行并生成 `tests/results/test1_graphs.pkl`
3. 打印验证报告 (按照预期输出格式)
4. 如果PASS，返回 exit code 0; 如果FAIL，返回 exit code 1

**注意**:
- 使用RDKit进行SMILES解析
- 原子特征9维: atom_type(6) + charge(1) + chirality(1) + num_Hs(1)
- 边特征4维: bond_type (SINGLE/DOUBLE/TRIPLE/AROMATIC) one-hot

开始吧！
```

---

## ⏱️ 时间估计

| 测试 | 实现时间 | 运行时间 | 总计 |
|------|---------|---------|------|
| Test 1 | 2小时 | 5分钟 | 2小时 |
| Test 2 | 2小时 | 15分钟 | 2.5小时 |
| Test 3 | 3小时 | 10分钟 | 3小时 |
| Test 4 | 4小时 | 2小时 | 6小时 |
| Test 5 | 2小时 | 30分钟 | 2.5小时 |
| **总计** | **13小时** | **3小时** | **16小时** |

**并行执行** (3个对话框):
- 对话框1: Test 1 + Test 2
- 对话框2: Test 3 + Test 5
- 对话框3: Test 4

**预计完成时间**: 1-2天

---

## ✅ 成功判定

### MVP通过条件
所有5个测试**全部PASS** → 方案1可行 → 进入完整实施阶段

### MVP失败应对
如果任何测试FAIL:
1. **Test 1/2 FAIL**: 数据转换问题 → 简化特征或更换工具
2. **Test 3 FAIL**: KG构建问题 → 降低复杂度或移除KG模块
3. **Test 4 FAIL**: 对比学习不收敛 → 调整超参或架构
4. **Test 5 FAIL**: Baseline异常 → 检查数据质量

### 关键决策点
```python
if all_tests_pass:
    print("✅ 方案1可行，开始完整实施")
    next_step = "扩展到完整数据集 + 4模态融合"
elif test4_fail:
    print("⚠️ 对比学习有问题，考虑方案3 (UQ-Ensemble)")
    next_step = "转向更稳妥的方案"
else:
    print("⚠️ 数据处理有问题，需要调整")
    next_step = "修复数据pipeline"
```

---

## 📞 支持与反馈

### 遇到问题时
1. 检查日志: `tests/results/test{N}.log`
2. 查看详细错误: `tests/results/test{N}_debug.txt`
3. 如果是依赖问题: 检查 `pip list` 和CUDA版本

### 报告格式
```
Issue Report:
- Test ID: test4_dual_contrastive
- Error: OOM (CUDA out of memory)
- Memory used: 23.5 GB (> 20 GB limit)
- Batch size: 32
- Solution: Reduce batch size to 16
```

---

**文档结束**

祝测试顺利！🚀
