# 🎯 ncAA-MoCLR 紧急实现计划

**目标**: 实现顶刊级方案1 - 多模态对比学习框架
**时间窗口**: 6小时
**创新性评分目标**: 9.0/10

---

## 🔴 当前差距分析

### 已有资源
- ✅ 双模态框架（1D SMILES + 2D Graph）
- ✅ ncAA知识图谱（574K边）
- ✅ 7540条标注数据
- ✅ 3块RTX 4090空闲

### 缺失核心组件
1. **3D编码器**: 需要真实3D坐标，不是伪3D
2. **KG编码器**: R-GCN处理知识图谱
3. **4模态融合**: Cross-attention机制
4. **非对称对比损失**: 解决模态不平衡
5. **MAML元学习**: Few-shot适配

---

## ⚡ 6小时冲刺计划

### Phase 1: 快速3D生成（1小时）
```python
# 使用RDKit生成简化3D坐标
from rdkit import Chem
from rdkit.Chem import AllChem

def generate_3d_coords(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    # 使用MMFF力场快速优化
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    return mol.GetConformer().GetPositions()
```

### Phase 2: 实现4模态MoCLR（3小时）

#### 2.1 完整架构
```python
class ncAA_MoCLR(nn.Module):
    def __init__(self):
        super().__init__()

        # 4个模态编码器
        self.smiles_encoder = RoBERTaEncoder(hidden_dim=256)
        self.graph_encoder = GINEncoder(num_layers=3, hidden_dim=256)
        self.conf3d_encoder = EGNN(hidden_dim=256)  # E(3)-equivariant
        self.kg_encoder = RGCN(hidden_dim=256)

        # 投影头（非对称）
        self.proj_smiles = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 128))
        self.proj_graph = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 128))
        self.proj_3d = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 128))
        self.proj_kg = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128))

        # 交叉注意力融合
        self.cross_attention = nn.MultiheadAttention(128, 4)

    def forward(self, smiles, graph, coords3d, kg_subgraph):
        # 编码
        h_smiles = self.smiles_encoder(smiles)
        h_graph = self.graph_encoder(graph)
        h_3d = self.conf3d_encoder(coords3d)
        h_kg = self.kg_encoder(kg_subgraph)

        # 投影
        z_smiles = self.proj_smiles(h_smiles)
        z_graph = self.proj_graph(h_graph)
        z_3d = self.proj_3d(h_3d)
        z_kg = self.proj_kg(h_kg)

        # 融合
        z_all = torch.stack([z_smiles, z_graph, z_3d, z_kg], dim=0)
        z_fused, _ = self.cross_attention(z_all, z_all, z_all)

        return {
            'smiles': z_smiles,
            'graph': z_graph,
            '3d': z_3d,
            'kg': z_kg,
            'fused': z_fused.mean(0)
        }
```

#### 2.2 非对称对比损失
```python
class AsymmetricContrastiveLoss(nn.Module):
    def __init__(self, temperatures={'smiles': 0.07, 'graph': 0.1, '3d': 0.05, 'kg': 0.2}):
        super().__init__()
        self.temps = temperatures

    def forward(self, z_dict):
        losses = []

        # 计算所有模态对的对比损失
        modalities = ['smiles', 'graph', '3d', 'kg']
        for i, mod1 in enumerate(modalities):
            for mod2 in modalities[i+1:]:
                # 非对称温度
                temp = (self.temps[mod1] + self.temps[mod2]) / 2

                # InfoNCE loss
                sim = torch.matmul(z_dict[mod1], z_dict[mod2].T) / temp
                labels = torch.arange(sim.size(0)).cuda()
                loss = F.cross_entropy(sim, labels)
                losses.append(loss)

        return sum(losses) / len(losses)
```

### Phase 3: MAML元学习适配（1小时）
```python
import learn2learn as l2l

class MAML_Adapter:
    def __init__(self, model, lr=0.01, adaptation_steps=5):
        self.model = l2l.algorithms.MAML(model, lr=lr)
        self.adaptation_steps = adaptation_steps

    def adapt(self, support_set, query_set):
        # Few-shot适配
        learner = self.model.clone()

        # 内循环：在支持集上适配
        for _ in range(self.adaptation_steps):
            loss = compute_loss(learner, support_set)
            learner.adapt(loss)

        # 外循环：在查询集上评估
        eval_loss = compute_loss(learner, query_set)
        return eval_loss
```

### Phase 4: 整合训练（1小时）

#### 4.1 数据准备
```bash
# 对话框1: 生成3D坐标
python scripts/generate_3d_coords.py --input data/ncaa_peptides_labeled/train.csv

# 对话框2: 提取KG子图
python scripts/extract_kg_subgraphs.py --kg data/kg/full_ncaa_kg.pkl

# 对话框3: 预处理图数据
python scripts/prepare_graph_data.py
```

#### 4.2 启动训练
```bash
# GPU 0: 主模型训练
CUDA_VISIBLE_DEVICES=0 python scripts/train_moclr.py \
    --model ncAA-MoCLR \
    --batch_size 16 \
    --lr 1e-4 \
    --epochs 50 \
    --use_maml

# GPU 1: 消融实验（无KG）
CUDA_VISIBLE_DEVICES=1 python scripts/train_moclr.py \
    --ablation no_kg

# GPU 2: 消融实验（无3D）
CUDA_VISIBLE_DEVICES=2 python scripts/train_moclr.py \
    --ablation no_3d
```

---

## 📊 预期结果

### 性能指标
- 多任务平均RMSE: < 0.50
- 对比学习对齐度: > 0.90
- Few-shot适应: 5-shot达到90%性能

### 创新点验证
1. **4模态优于2模态**: +15% 性能提升
2. **非对称损失优于对称**: +8% 稳定性
3. **MAML优于直接微调**: +20% few-shot性能
4. **KG注入提升可解释性**: 可视化关系路径

---

## 🚨 紧急执行步骤

### 立即（0-30分钟）
1. 杀掉所有无效进程
2. 创建MoCLR完整实现脚本
3. 开始3D坐标生成

### 30-180分钟
4. 实现4模态编码器
5. 实现非对称对比损失
6. 集成MAML

### 180-360分钟
7. 全面训练
8. 消融实验
9. 结果分析

---

## ✅ 成功标准

**必须达成**:
- [ ] 4模态全部运行
- [ ] GPU利用率 > 80%
- [ ] 对比损失收敛

**顶刊标准**:
- [ ] 性能超越所有baseline > 10%
- [ ] 完整消融实验
- [ ] 统计显著性 p < 0.001

---

**这是我们冲击顶刊的关键6小时！**
**聚焦MoCLR，全力以赴！**