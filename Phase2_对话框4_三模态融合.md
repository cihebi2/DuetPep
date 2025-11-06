# 📋 Phase 2 - 对话框4: 三模态融合对比学习

**工作目录**: `/root/private_data/aa_peptide/student`
**GPU要求**: 1个RTX 4090 (CUDA 0)
**预计时间**: 10-12小时

---

## 🎯 任务目标

基于MVP测试4的条件通过结果，实现真正的三模态对比学习:
- **1D**: SMILES序列 (Transformer编码)
- **2D**: 分子图 (GIN编码)
- **3D**: 3D构象 (E(3)-Equivariant GNN编码)

移除KG模态，专注于分子本身的多角度表示学习。

---

## 📊 输入数据

```python
# 使用对话框1生成的增强数据
train_data = "data/augmented/train_full.pkl"  # 30,000+ samples
valid_data = "data/augmented/valid.pkl"       # 3,770 samples
test_data = "data/augmented/test.pkl"         # 754 samples

# 每个样本包含:
{
    'smiles': str,           # 原始SMILES
    'smiles_variants': List[str],  # 5个等价SMILES
    'graph': PyG.Data,       # 2D分子图
    'conformers': List[np.ndarray],  # 3个3D构象
    'y_task1': float,        # Permeability
    'y_task2': float,        # Solubility
    'y_task3': float         # Clearance
}
```

---

## 🏗️ 模型架构

### 1. 三个编码器

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
from transformers import AutoModel, AutoTokenizer
from e3nn import o3
from e3nn.nn import Gate

class TriModalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        # 1D SMILES Encoder (使用预训练ChemBERTa)
        self.smiles_tokenizer = AutoTokenizer.from_pretrained(
            "seyonec/ChemBERTa-zinc-base-v1"
        )
        self.smiles_encoder = AutoModel.from_pretrained(
            "seyonec/ChemBERTa-zinc-base-v1"
        )
        # Fine-tune最后2层
        for param in self.smiles_encoder.parameters():
            param.requires_grad = False
        for layer in self.smiles_encoder.encoder.layer[-2:]:
            for param in layer.parameters():
                param.requires_grad = True

        # 2D Graph Encoder (改进的GIN)
        self.graph_encoder = ImprovedGIN(
            input_dim=9,
            hidden_dim=256,
            output_dim=256,
            num_layers=4,
            dropout=0.2
        )

        # 3D Conformer Encoder (E(3)-Equivariant)
        self.conformer_encoder = E3EquivariantGNN(
            input_dim=6,  # atom type
            hidden_dim=128,
            output_dim=256,
            num_layers=3
        )

        # Projection Heads (2层MLP)
        self.proj_1d = ProjectionHead(768, 512, 256)
        self.proj_2d = ProjectionHead(256, 512, 256)
        self.proj_3d = ProjectionHead(256, 512, 256)

        # Learnable temperature (可学习温度)
        self.log_temp = nn.Parameter(torch.log(torch.tensor(0.07)))

    def forward(self, batch):
        # 1D: SMILES encoding
        tokens = self.smiles_tokenizer(
            batch['smiles'],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors='pt'
        )
        smiles_out = self.smiles_encoder(**tokens)
        z_1d = self.proj_1d(smiles_out.pooler_output)

        # 2D: Graph encoding
        graph_out = self.graph_encoder(batch['graph'])
        z_2d = self.proj_2d(graph_out)

        # 3D: Conformer encoding (多构象平均)
        conformer_embeds = []
        for conf in batch['conformers']:
            conf_out = self.conformer_encoder(conf)
            conformer_embeds.append(conf_out)
        z_3d = self.proj_3d(torch.stack(conformer_embeds).mean(0))

        return {
            'z_1d': F.normalize(z_1d, dim=-1),
            'z_2d': F.normalize(z_2d, dim=-1),
            'z_3d': F.normalize(z_3d, dim=-1),
            'temp': self.log_temp.exp()
        }
```

### 2. 改进的GIN编码器

```python
class ImprovedGIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout):
        super().__init__()

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(GINConv(
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim)
            )
        ))
        self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GINConv(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim)
                )
            ))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Output layer
        self.convs.append(GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim)
            )
        ))

        # JK-Net style: combine all layer outputs
        self.jump = nn.Linear(hidden_dim * num_layers, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        xs = []
        for i, (conv, bn) in enumerate(zip(self.convs[:-1], self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
            xs.append(x)

        # Last layer without BN
        x = self.convs[-1](x, edge_index)
        xs.append(x)

        # JK-Net aggregation
        x = torch.cat(xs, dim=-1)
        x = self.jump(x)

        # Global pooling
        x = global_mean_pool(x, batch)

        return x
```

### 3. E(3)-Equivariant编码器

```python
class E3EquivariantGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()

        # 使用e3nn库实现旋转等变性
        irreps_in = o3.Irreps(f"{input_dim}x0e")  # 标量输入
        irreps_hidden = o3.Irreps(f"{hidden_dim}x0e + {hidden_dim//2}x1o")  # 标量+向量
        irreps_out = o3.Irreps(f"{output_dim}x0e")  # 标量输出

        self.layers = nn.ModuleList()

        # Input layer
        self.layers.append(
            o3.Linear(irreps_in, irreps_hidden)
        )

        # Hidden layers with gated non-linearity
        for _ in range(num_layers - 2):
            self.layers.append(Gate(
                irreps_hidden,
                [torch.sigmoid, torch.tanh],
                irreps_hidden,
                [torch.sigmoid, torch.tanh]
            ))

        # Output layer
        self.layers.append(
            o3.Linear(irreps_hidden, irreps_out)
        )

    def forward(self, data):
        # data包含: positions [N, 3], features [N, D], batch [N]
        pos, feat, batch = data['positions'], data['features'], data['batch']

        # 构建边 (kNN或radius graph)
        edge_index = radius_graph(pos, r=5.0, batch=batch)
        edge_vec = pos[edge_index[1]] - pos[edge_index[0]]

        # Forward through layers
        x = feat
        for layer in self.layers:
            if isinstance(layer, Gate):
                x = layer(x)
            else:
                x = layer(x)

        # Global pooling
        x = global_mean_pool(x, batch)

        return x
```

---

## 💫 改进的损失函数

### 1. 多级对比损失 (Hierarchical NCE)

```python
class HierarchicalNCELoss(nn.Module):
    """
    层次化对比损失:
    - Level 1: 同分子的不同模态对齐
    - Level 2: 相似分子聚集
    - Level 3: 不同分子分离
    """
    def __init__(self, temperature=0.07, lambda_sim=0.1):
        super().__init__()
        self.temperature = temperature
        self.lambda_sim = lambda_sim

    def forward(self, z_dict, similarity_matrix=None):
        """
        z_dict: {'z_1d': [B, D], 'z_2d': [B, D], 'z_3d': [B, D]}
        similarity_matrix: [B, B] Tanimoto相似度矩阵
        """
        z_1d, z_2d, z_3d = z_dict['z_1d'], z_dict['z_2d'], z_dict['z_3d']
        batch_size = z_1d.shape[0]

        # Level 1: 跨模态对齐损失
        loss_12 = self.nce_loss(z_1d, z_2d)
        loss_13 = self.nce_loss(z_1d, z_3d)
        loss_23 = self.nce_loss(z_2d, z_3d)

        loss_align = (loss_12 + loss_13 + loss_23) / 3

        # Level 2: 相似分子聚集损失 (如果提供相似度矩阵)
        loss_sim = 0
        if similarity_matrix is not None:
            # 将所有模态concatenate
            z_all = torch.cat([z_1d, z_2d, z_3d], dim=1)
            z_all = F.normalize(z_all, dim=1)

            # 计算表示相似度
            repr_sim = torch.mm(z_all, z_all.T)

            # 相似分子应该有相似表示
            loss_sim = F.mse_loss(repr_sim, similarity_matrix)

        total_loss = loss_align + self.lambda_sim * loss_sim

        return {
            'total_loss': total_loss,
            'align_loss': loss_align,
            'sim_loss': loss_sim
        }

    def nce_loss(self, z_i, z_j):
        """InfoNCE loss between two views"""
        batch_size = z_i.shape[0]

        # 计算相似度矩阵
        sim_matrix = torch.mm(z_i, z_j.T) / self.temperature

        # 正样本: 对角线
        pos_sim = torch.diag(sim_matrix)

        # 负样本: 所有非对角线
        neg_sim = torch.logsumexp(sim_matrix, dim=1)

        loss = -pos_sim + neg_sim
        return loss.mean()
```

### 2. 困难负样本挖掘

```python
class HardNegativeSampler:
    """
    挖掘困难负样本:
    - 结构相似但性质不同的分子
    - 修饰相似但活性不同的肽
    """
    def __init__(self, similarity_threshold=0.8, property_threshold=1.0):
        self.sim_threshold = similarity_threshold
        self.prop_threshold = property_threshold

    def sample(self, batch, similarity_matrix, properties):
        """
        返回困难负样本对
        """
        hard_negatives = []
        batch_size = len(batch)

        for i in range(batch_size):
            for j in range(i+1, batch_size):
                # 结构相似
                if similarity_matrix[i, j] > self.sim_threshold:
                    # 但性质差异大
                    prop_diff = abs(properties[i] - properties[j])
                    if prop_diff > self.prop_threshold:
                        hard_negatives.append((i, j))

        return hard_negatives
```

---

## 🔧 训练配置

```python
config = {
    # 模型配置
    'hidden_dim': 256,
    'projection_dim': 256,
    'num_gin_layers': 4,
    'num_e3_layers': 3,
    'dropout': 0.2,

    # 训练配置
    'batch_size': 24,  # 减小以适应3模态
    'accumulation_steps': 2,  # 梯度累积
    'learning_rate': 5e-5,
    'warmup_steps': 1000,
    'max_epochs': 50,
    'early_stopping_patience': 7,

    # 损失配置
    'temperature': 0.07,
    'lambda_sim': 0.1,
    'use_hard_negatives': True,

    # 数据增强
    'mask_ratio': 0.15,
    'edge_drop_ratio': 0.1,
    'conformer_noise': 0.1,  # Angstrom

    # 优化器
    'optimizer': 'AdamW',
    'weight_decay': 0.01,
    'scheduler': 'cosine',

    # 其他
    'gradient_clip': 1.0,
    'mixed_precision': True,
    'num_workers': 4
}
```

---

## 🚀 完整训练脚本

```python
# File: phase2_trimodal_train.py

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
import pickle
from tqdm import tqdm
import numpy as np

def train_epoch(model, dataloader, optimizer, criterion, scaler, config):
    model.train()
    total_loss = 0
    total_align = 0

    pbar = tqdm(dataloader, desc="Training")
    for i, batch in enumerate(pbar):
        batch = batch.to('cuda')

        # Mixed precision training
        with autocast():
            outputs = model(batch)
            losses = criterion(outputs, batch.get('similarity_matrix'))
            loss = losses['total_loss']

        # 梯度累积
        loss = loss / config['accumulation_steps']
        scaler.scale(loss).backward()

        if (i + 1) % config['accumulation_steps'] == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # 计算对齐度
        with torch.no_grad():
            z_1d, z_2d, z_3d = outputs['z_1d'], outputs['z_2d'], outputs['z_3d']
            align_12 = (z_1d * z_2d).sum(dim=1).mean()
            align_13 = (z_1d * z_3d).sum(dim=1).mean()
            align_23 = (z_2d * z_3d).sum(dim=1).mean()
            alignment = (align_12 + align_13 + align_23) / 3

        total_loss += loss.item() * config['accumulation_steps']
        total_align += alignment.item()

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'align': f"{alignment.item():.4f}"
        })

    return {
        'loss': total_loss / len(dataloader),
        'alignment': total_align / len(dataloader)
    }

def validate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    total_align = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            batch = batch.to('cuda')

            outputs = model(batch)
            losses = criterion(outputs, batch.get('similarity_matrix'))

            # 对齐度
            z_1d, z_2d, z_3d = outputs['z_1d'], outputs['z_2d'], outputs['z_3d']
            align_12 = (z_1d * z_2d).sum(dim=1).mean()
            align_13 = (z_1d * z_3d).sum(dim=1).mean()
            align_23 = (z_2d * z_3d).sum(dim=1).mean()
            alignment = (align_12 + align_13 + align_23) / 3

            total_loss += losses['total_loss'].item()
            total_align += alignment.item()

    return {
        'loss': total_loss / len(dataloader),
        'alignment': total_align / len(dataloader)
    }

def main():
    # 初始化wandb
    wandb.init(project="ncAA-TriModal", name="phase2_trimodal")

    # 加载数据
    print("Loading augmented data...")
    with open("data/augmented/train_full.pkl", "rb") as f:
        train_data = pickle.load(f)
    with open("data/augmented/valid.pkl", "rb") as f:
        valid_data = pickle.load(f)

    # 创建数据加载器
    train_loader = DataLoader(
        train_data,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # 初始化模型
    print("Initializing model...")
    model = TriModalEncoder(config).cuda()

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config['max_epochs'],
        eta_min=1e-6
    )

    # 损失函数
    criterion = HierarchicalNCELoss(
        temperature=config['temperature'],
        lambda_sim=config['lambda_sim']
    )

    # Mixed precision scaler
    scaler = GradScaler()

    # 训练循环
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(config['max_epochs']):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{config['max_epochs']}")
        print(f"LR: {scheduler.get_last_lr()[0]:.6f}")

        # 训练
        train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, scaler, config
        )

        # 验证
        val_metrics = validate(model, valid_loader, criterion)

        # 记录到wandb
        wandb.log({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_alignment': train_metrics['alignment'],
            'val_loss': val_metrics['loss'],
            'val_alignment': val_metrics['alignment'],
            'lr': scheduler.get_last_lr()[0]
        })

        print(f"Train Loss: {train_metrics['loss']:.4f}, Align: {train_metrics['alignment']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Align: {val_metrics['alignment']:.4f}")

        # 学习率调度
        scheduler.step()

        # Early stopping
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0

            # 保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_alignment': val_metrics['alignment'],
                'config': config
            }, 'models/phase2_trimodal_best.pt')

            print(f"✅ New best model saved! Loss: {best_val_loss:.4f}")

        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break

    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best val loss: {best_val_loss:.4f}")

    # 最终测试
    print("\nRunning final test...")
    with open("data/augmented/test.pkl", "rb") as f:
        test_data = pickle.load(f)

    test_loader = DataLoader(
        test_data,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers']
    )

    # 加载最佳模型
    checkpoint = torch.load('models/phase2_trimodal_best.pt')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = validate(model, test_loader, criterion)
    print(f"Test Loss: {test_metrics['loss']:.4f}")
    print(f"Test Alignment: {test_metrics['alignment']:.4f}")

    # 保存结果
    results = {
        'config': config,
        'best_val_loss': best_val_loss,
        'test_loss': test_metrics['loss'],
        'test_alignment': test_metrics['alignment'],
        'num_parameters': sum(p.numel() for p in model.parameters())
    }

    with open('results/phase2_trimodal_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
```

---

## ✅ 验证标准

```python
def validate_phase2_task4():
    """验证三模态融合任务是否成功"""

    # 加载结果
    with open('results/phase2_trimodal_results.json', 'r') as f:
        results = json.load(f)

    checks = {
        'val_loss': results['test_loss'] < 0.55,  # 放宽到0.55
        'alignment': results['test_alignment'] > 0.85,  # 提高到0.85
        'no_overfit': abs(results['test_loss'] - results['best_val_loss']) < 0.15,
        'convergence': results['best_val_loss'] < 0.50,
    }

    print("="*50)
    print("Phase 2 Task 4 Validation")
    print("="*50)

    for check_name, passed in checks.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{check_name}: {status}")

    overall_pass = all(checks.values())

    if overall_pass:
        print("\n🎉 Task 4 Phase 2: SUCCESS!")
        print("三模态对比学习训练成功，可以进行下游任务微调")
    else:
        print("\n⚠️ Task 4 需要调整:")
        if not checks['val_loss']:
            print("- 损失偏高: 尝试调整学习率或温度参数")
        if not checks['alignment']:
            print("- 对齐度不足: 检查projection head设计")
        if not checks['no_overfit']:
            print("- 过拟合: 增加dropout或数据增强")

    return overall_pass

if __name__ == "__main__":
    validate_phase2_task4()
```

---

## 📈 预期输出

```
Epoch 1/50
LR: 0.000050
Training: 100%|██████| 1250/1250 [45:23<00:00, 2.18s/it, loss=1.8234, align=0.3421]
Validating: 100%|██████| 157/157 [02:15<00:00, 1.16it/s]
Train Loss: 1.8234, Align: 0.3421
Val Loss: 1.6543, Align: 0.4123

...

Epoch 35/50
LR: 0.000008
Training: 100%|██████| 1250/1250 [45:18<00:00, 2.17s/it, loss=0.4523, align=0.8734]
Validating: 100%|██████| 157/157 [02:14<00:00, 1.17it/s]
Train Loss: 0.4523, Align: 0.8734
Val Loss: 0.4876, Align: 0.8612
✅ New best model saved! Loss: 0.4876

Training completed!
Best val loss: 0.4876

Running final test...
Test Loss: 0.5123
Test Alignment: 0.8587

==================================================
Phase 2 Task 4 Validation
==================================================
val_loss: ✅ PASS
alignment: ✅ PASS
no_overfit: ✅ PASS
convergence: ✅ PASS

🎉 Task 4 Phase 2: SUCCESS!
三模态对比学习训练成功，可以进行下游任务微调
```

---

## 🔄 下一步计划

1. **下游任务微调** (2-3天)
   - 冻结编码器，训练预测头
   - 3个任务: Permeability, Solubility, Clearance

2. **消融实验** (1天)
   - 移除各个模态，评估贡献
   - 不同投影头设计

3. **可解释性分析** (1天)
   - t-SNE可视化
   - 注意力权重分析
   - 模态间相关性

---

## 💾 输出文件

```
models/
├── phase2_trimodal_best.pt          # 最佳模型 (~500MB)
├── phase2_trimodal_final.pt         # 最终模型

results/
├── phase2_trimodal_results.json     # 训练结果
├── phase2_trimodal_log.txt          # 完整日志
├── phase2_alignment_matrix.npy      # 对齐矩阵
└── phase2_tsne.png                   # t-SNE可视化

wandb/
└── ncAA-TriModal/                   # W&B日志
```

---

## ⚠️ 注意事项

1. **GPU内存管理**
   - 使用梯度累积减少显存占用
   - Mixed precision训练节省30%显存
   - 监控显存: `nvidia-smi -l 1`

2. **ChemBERTa下载**
   - 首次运行需要下载预训练模型 (~400MB)
   - 可能需要设置代理

3. **E(3)等变性**
   - 需要安装e3nn: `pip install e3nn`
   - 3D构象必须中心化

4. **数据依赖**
   - 需要先运行对话框1的数据增强
   - 确保augmented数据存在

---

## 🎯 成功标准总结

| 指标 | 目标值 | 说明 |
|------|--------|------|
| Val Loss | < 0.50 | 收敛标准 |
| Test Loss | < 0.55 | 泛化能力 |
| Alignment | > 0.85 | 模态对齐度 |
| Overfit Gap | < 0.15 | 防止过拟合 |
| Training Time | < 12h | 效率要求 |

---

**任务负责人**: 对话框4
**开始时间**: 收到指令后立即开始
**截止时间**: 12小时内完成
**依赖**: 对话框1的增强数据
**输出给**: 对话框5进行最终评估