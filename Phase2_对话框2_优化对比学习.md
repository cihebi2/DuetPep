# 🔬 对话框2：优化对比学习架构任务

**任务ID**: CONTRASTIVE_OPTIMIZATION_V1
**优先级**: 🔴 高
**预计时间**: 4-5小时
**GPU需求**: ✅ 是（需要1个GPU）
**依赖**: 无（可独立执行）

---

## 🎯 任务概述

改进Test 4中的双模态对比学习模型，将loss从0.74降低到0.65以下，同时将对齐分数从0.86提升到0.88以上。

---

## 📁 输入文件

```
/root/private_data/aa_peptide/student/
├── tests/test4_dual_contrastive.py    # 原始对比学习代码
├── tests/results/test4_model.pt       # 预训练权重（可选使用）
├── data/ncaa_peptides/train.csv       # 训练数据
├── data/ncaa_peptides/valid.csv       # 验证数据
└── data/ncaa_peptides/test.csv        # 测试数据
```

---

## 📤 输出要求

### 1. 主脚本
```python
# 位置：/root/private_data/aa_peptide/student/scripts/improved_contrastive.py
```

### 2. 输出文件结构
```
/root/private_data/aa_peptide/student/
├── scripts/improved_contrastive.py     # 改进的训练脚本
├── models/
│   ├── improved_contrastive_model.pt   # 最佳模型权重
│   └── improved_contrastive_config.json # 模型配置
├── results/
│   ├── improved_metrics.json          # 详细指标
│   ├── improved_training_log.json     # 训练日志
│   ├── improved_loss_curves.png       # 损失曲线
│   └── improved_alignment_analysis.png # 对齐分析图
└── results/ablation/
    ├── without_mlp_head.json          # 消融：无MLP投影头
    ├── temperature_0.07.json          # 消融：原温度
    └── no_augmentation.json           # 消融：无数据增强
```

---

## 🔧 详细实现要求

### 改进1: 添加MLP投影头

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    """
    MLP投影头，提高表示学习能力
    参考SimCLR和CLIP的设计
    """
    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim, affine=False)  # 最后一层不需要可学习参数
        )

    def forward(self, x):
        return self.net(x)

class ImprovedDualModalEncoder(nn.Module):
    """
    改进的双模态编码器
    """
    def __init__(self, vocab_size=31, d_model=256, n_layers=4, hidden_dim=128):
        super().__init__()

        # SMILES编码器（增加层数）
        self.smiles_embedding = nn.Embedding(vocab_size, d_model)
        self.smiles_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,  # 增加注意力头
                dim_feedforward=1024,  # 增加FFN维度
                dropout=0.1,
                batch_first=True
            ),
            num_layers=n_layers  # 从3层增加到4层
        )

        # Graph编码器（改用GAT）
        from torch_geometric.nn import GATConv, global_mean_pool

        self.graph_conv1 = GATConv(9, 64, heads=4, concat=True)  # 多头注意力
        self.graph_conv2 = GATConv(256, 128, heads=2, concat=True)
        self.graph_conv3 = GATConv(256, hidden_dim, heads=1, concat=False)

        # 投影头（关键改进）
        self.smiles_projection = ProjectionHead(d_model, hidden_dim*2, hidden_dim)
        self.graph_projection = ProjectionHead(hidden_dim, hidden_dim*2, hidden_dim)

        # Layer normalization
        self.smiles_norm = nn.LayerNorm(hidden_dim)
        self.graph_norm = nn.LayerNorm(hidden_dim)

    def forward_smiles(self, input_ids, attention_mask):
        # Embedding
        x = self.smiles_embedding(input_ids)

        # 位置编码（添加）
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.positional_encoding(pos, self.d_model)
        x = x + pos_emb

        # Transformer编码
        x = self.smiles_encoder(x, src_key_padding_mask=~attention_mask)

        # 全局池化（使用[CLS] token或平均池化）
        x = x.mean(dim=1)  # [batch, d_model]

        # 投影
        x = self.smiles_projection(x)
        x = self.smiles_norm(x)

        return x

    def forward_graph(self, x, edge_index, batch):
        # 多层GAT
        x = F.relu(self.graph_conv1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)

        x = F.relu(self.graph_conv2(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)

        x = self.graph_conv3(x, edge_index)

        # 全局池化
        x = global_mean_pool(x, batch)  # [batch, hidden_dim]

        # 投影
        x = self.graph_projection(x)
        x = self.graph_norm(x)

        return x

    @staticmethod
    def positional_encoding(pos, d_model):
        """Sinusoidal positional encoding"""
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model)
        position = pos.unsqueeze(2)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)

        return pe
```

### 改进2: NT-Xent损失函数

```python
class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss
    改进的InfoNCE，来自SimCLR
    """
    def __init__(self, temperature=0.1, use_cosine=True):
        super().__init__()
        self.temperature = temperature
        self.use_cosine = use_cosine

    def forward(self, z_i, z_j, labels=None):
        """
        z_i, z_j: 两个模态的表示 [batch_size, dim]
        labels: 可选的标签用于监督对比
        """
        batch_size = z_i.shape[0]
        device = z_i.device

        # L2 normalize
        if self.use_cosine:
            z_i = F.normalize(z_i, p=2, dim=1)
            z_j = F.normalize(z_j, p=2, dim=1)

        # 构造2N批次的表示
        representations = torch.cat([z_i, z_j], dim=0)  # [2*batch_size, dim]

        # 计算相似度矩阵
        similarity_matrix = representations @ representations.T  # [2*batch_size, 2*batch_size]

        # 创建标签：正样本对
        if labels is None:
            labels = torch.arange(batch_size, device=device)
            labels = torch.cat([labels, labels], dim=0)

        # 掩码：移除对角线（自身相似度）
        mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))

        # 温度缩放
        similarity_matrix = similarity_matrix / self.temperature

        # 正样本掩码
        positives_mask = torch.zeros_like(similarity_matrix, dtype=torch.bool)
        for i in range(batch_size):
            positives_mask[i, batch_size + i] = 1
            positives_mask[batch_size + i, i] = 1

        # 计算loss
        exp_sim = torch.exp(similarity_matrix)
        log_prob = similarity_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True))

        # 只取正样本的log概率
        mean_log_prob_pos = (positives_mask * log_prob).sum(1) / positives_mask.sum(1)

        # Loss是负log似然
        loss = -mean_log_prob_pos.mean()

        return loss

    def get_alignment_score(self, z_i, z_j):
        """计算对齐分数（用于评估）"""
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)

        # 批内相似度（对角线应该最高）
        similarity = (z_i * z_j).sum(dim=1)  # [batch_size]
        return similarity.mean()
```

### 改进3: 数据增强

```python
import random

class SMILESAugmentation:
    """
    SMILES序列的数据增强
    """
    def __init__(self, mask_ratio=0.15, vocab_size=31):
        self.mask_ratio = mask_ratio
        self.mask_token_id = 4  # [MASK] token
        self.vocab_size = vocab_size

    def random_masking(self, input_ids, attention_mask):
        """
        随机掩码15%的tokens
        80%概率替换为[MASK]
        10%概率替换为随机token
        10%概率保持不变
        """
        input_ids = input_ids.clone()
        probability_matrix = torch.full(input_ids.shape, self.mask_ratio)

        # 不掩码特殊tokens和padding
        special_tokens_mask = (input_ids <= 4)  # 特殊tokens通常是0-4
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        probability_matrix.masked_fill_(~attention_mask, value=0.0)

        masked_indices = torch.bernoulli(probability_matrix).bool()

        # 80% -> [MASK]
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.mask_token_id

        # 10% -> random token
        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(5, self.vocab_size, input_ids.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # 10% -> 保持不变（已经是原始值）

        return input_ids

    def token_shuffling(self, input_ids, attention_mask, shuffle_ratio=0.1):
        """
        对部分序列进行局部shuffling
        """
        batch_size, seq_len = input_ids.shape
        input_ids = input_ids.clone()

        for i in range(batch_size):
            # 获取有效长度
            valid_len = attention_mask[i].sum().item()
            if valid_len <= 2:
                continue

            # 随机选择要shuffle的区间
            shuffle_len = int(valid_len * shuffle_ratio)
            if shuffle_len >= 2:
                start = random.randint(1, valid_len - shuffle_len)
                end = start + shuffle_len

                # Shuffle该区间
                shuffled = input_ids[i, start:end].clone()
                perm = torch.randperm(shuffle_len)
                input_ids[i, start:end] = shuffled[perm]

        return input_ids

class GraphAugmentation:
    """
    图数据的增强
    """
    def __init__(self, drop_edge_ratio=0.1, drop_node_ratio=0.05):
        self.drop_edge_ratio = drop_edge_ratio
        self.drop_node_ratio = drop_node_ratio

    def drop_edges(self, edge_index, edge_attr=None):
        """
        随机删除边
        """
        num_edges = edge_index.size(1)
        mask = torch.rand(num_edges) > self.drop_edge_ratio

        edge_index = edge_index[:, mask]
        if edge_attr is not None:
            edge_attr = edge_attr[mask]

        return edge_index, edge_attr

    def add_noise_to_features(self, x, noise_level=0.01):
        """
        给节点特征添加高斯噪声
        """
        noise = torch.randn_like(x) * noise_level
        return x + noise
```

### 改进4: 学习率Warmup和调度

```python
class WarmupCosineSchedule(torch.optim.lr_scheduler._LRScheduler):
    """
    Warmup + Cosine Annealing学习率调度器
    """
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            lr_scale = self.last_epoch / self.warmup_steps
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))

        return [base_lr * lr_scale + self.min_lr * (1 - lr_scale)
                for base_lr in self.base_lrs]
```

### 主训练函数

```python
import json
import math
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

def train_improved_contrastive():
    """
    主训练函数
    """
    # 配置
    config = {
        'batch_size': 32,
        'learning_rate': 5e-4,
        'warmup_ratio': 0.1,
        'epochs': 100,
        'temperature': 0.1,  # 从0.07提高到0.1
        'device': 'cuda:0',
        'early_stopping_patience': 10,
        'gradient_clip': 1.0,
        'weight_decay': 0.01,
    }

    # 创建模型
    model = ImprovedDualModalEncoder().to(config['device'])

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 损失函数
    criterion = NTXentLoss(temperature=config['temperature'])

    # 数据增强
    smiles_aug = SMILESAugmentation()
    graph_aug = GraphAugmentation()

    # 学习率调度
    total_steps = config['epochs'] * len(train_loader)
    warmup_steps = int(total_steps * config['warmup_ratio'])
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps, total_steps)

    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_alignment': [],
        'val_alignment': [],
        'learning_rates': []
    }

    best_val_loss = float('inf')
    patience_counter = 0

    # 训练循环
    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_losses = []
        train_alignments = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            # 数据增强
            if random.random() > 0.5:
                batch['input_ids'] = smiles_aug.random_masking(
                    batch['input_ids'],
                    batch['attention_mask']
                )
            if random.random() > 0.5:
                batch['edge_index'], batch['edge_attr'] = graph_aug.drop_edges(
                    batch['edge_index'],
                    batch['edge_attr']
                )

            # Forward
            z_smiles = model.forward_smiles(
                batch['input_ids'].to(config['device']),
                batch['attention_mask'].to(config['device'])
            )
            z_graph = model.forward_graph(
                batch['x'].to(config['device']),
                batch['edge_index'].to(config['device']),
                batch['batch'].to(config['device'])
            )

            # Loss
            loss = criterion(z_smiles, z_graph)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            optimizer.step()
            scheduler.step()

            # Metrics
            alignment = criterion.get_alignment_score(z_smiles, z_graph)
            train_losses.append(loss.item())
            train_alignments.append(alignment.item())

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'align': f"{alignment.item():.4f}",
                'lr': f"{scheduler.get_lr()[0]:.6f}"
            })

        # Validation
        model.eval()
        val_losses = []
        val_alignments = []

        with torch.no_grad():
            for batch in val_loader:
                z_smiles = model.forward_smiles(
                    batch['input_ids'].to(config['device']),
                    batch['attention_mask'].to(config['device'])
                )
                z_graph = model.forward_graph(
                    batch['x'].to(config['device']),
                    batch['edge_index'].to(config['device']),
                    batch['batch'].to(config['device'])
                )

                loss = criterion(z_smiles, z_graph)
                alignment = criterion.get_alignment_score(z_smiles, z_graph)

                val_losses.append(loss.item())
                val_alignments.append(alignment.item())

        # Record history
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_train_align = np.mean(train_alignments)
        avg_val_align = np.mean(val_alignments)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_alignment'].append(avg_train_align)
        history['val_alignment'].append(avg_val_align)
        history['learning_rates'].append(scheduler.get_lr()[0])

        print(f"\nEpoch {epoch+1}/{config['epochs']}")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Train Align: {avg_train_align:.4f} | Val Align: {avg_val_align:.4f}")

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'models/improved_contrastive_model.pt')
            print(f"✓ Saved best model (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # Final evaluation
    final_metrics = evaluate_model(model, test_loader, criterion)

    # Save everything
    with open('results/improved_metrics.json', 'w') as f:
        json.dump(final_metrics, f, indent=2)

    with open('results/improved_training_log.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Plot curves
    plot_training_curves(history)

    return final_metrics

def evaluate_model(model, test_loader, criterion):
    """
    最终评估
    """
    model.eval()
    test_losses = []
    test_alignments = []

    with torch.no_grad():
        for batch in test_loader:
            z_smiles = model.forward_smiles(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device)
            )
            z_graph = model.forward_graph(
                batch['x'].to(device),
                batch['edge_index'].to(device),
                batch['batch'].to(device)
            )

            loss = criterion(z_smiles, z_graph)
            alignment = criterion.get_alignment_score(z_smiles, z_graph)

            test_losses.append(loss.item())
            test_alignments.append(alignment.item())

    metrics = {
        'test_loss': np.mean(test_losses),
        'test_loss_std': np.std(test_losses),
        'test_alignment': np.mean(test_alignments),
        'test_alignment_std': np.std(test_alignments),
        'overfitting_gap': history['val_loss'][-1] - history['train_loss'][-1]
    }

    return metrics
```

### 消融实验

```python
def ablation_study():
    """
    消融实验
    """
    ablations = {
        'without_mlp_head': {
            'description': '移除MLP投影头',
            'config_changes': {'use_projection_head': False}
        },
        'temperature_0.07': {
            'description': '使用原始温度0.07',
            'config_changes': {'temperature': 0.07}
        },
        'no_augmentation': {
            'description': '不使用数据增强',
            'config_changes': {'use_augmentation': False}
        },
        'no_warmup': {
            'description': '不使用warmup',
            'config_changes': {'warmup_ratio': 0.0}
        },
        'smaller_batch': {
            'description': '使用更小的batch size',
            'config_changes': {'batch_size': 16}
        }
    }

    ablation_results = {}

    for ablation_name, ablation_config in ablations.items():
        print(f"\n运行消融实验: {ablation_config['description']}")

        # 修改配置
        config = base_config.copy()
        config.update(ablation_config['config_changes'])

        # 训练
        metrics = train_with_config(config, epochs=50)  # 减少epoch加速

        ablation_results[ablation_name] = {
            'description': ablation_config['description'],
            'metrics': metrics
        }

        # 保存结果
        with open(f'results/ablation/{ablation_name}.json', 'w') as f:
            json.dump(ablation_results[ablation_name], f, indent=2)

    return ablation_results
```

---

## ✅ 验证标准

### 核心指标必须满足：
- [ ] Train Loss < 0.65 (原0.74)
- [ ] Val Loss - Train Loss < 0.15 (减少过拟合)
- [ ] Test Alignment Score > 0.88 (原0.86)
- [ ] GPU Memory < 16GB

### 训练效率：
- [ ] 收敛速度提升 >= 20% (通过epoch数判断)
- [ ] 训练稳定性：loss方差 < 0.05

### 消融实验证明：
- [ ] MLP投影头贡献 > 3%
- [ ] 温度参数影响 > 2%
- [ ] 数据增强贡献 > 2%

---

## 📊 预期输出示例

```json
{
  "test_loss": 0.623,
  "test_loss_std": 0.032,
  "test_alignment": 0.892,
  "test_alignment_std": 0.018,
  "overfitting_gap": 0.087,
  "improvements": {
    "loss_reduction": "15.8%",
    "alignment_improvement": "3.5%",
    "convergence_speedup": "23.1%"
  },
  "ablation_summary": {
    "mlp_head_contribution": "4.2%",
    "temperature_effect": "2.8%",
    "augmentation_benefit": "3.1%"
  }
}
```

---

## ⏱️ 时间估计

| 步骤 | 预计时间 | GPU使用 |
|------|---------|---------|
| 数据准备 | 30分钟 | ❌ |
| 主模型训练 | 2.5小时 | ✅ |
| 消融实验 | 1.5小时 | ✅ |
| 结果分析与可视化 | 30分钟 | ❌ |
| **总计** | **4.5小时** | |

---

## 🔧 依赖包

```bash
pip install torch torch-geometric transformers matplotlib seaborn scikit-learn
```

---

## 🚨 潜在问题与解决

1. **GPU OOM**：
   - 减小batch_size到16
   - 使用gradient accumulation

2. **Loss不下降**：
   - 检查学习率（可能需要grid search）
   - 增加warmup步数

3. **对齐分数不提升**：
   - 增加投影头维度
   - 尝试更深的编码器

4. **过拟合严重**：
   - 增加dropout
   - 减少模型参数

---

## 📝 完成后汇报

请提供：
1. improved_metrics.json的完整内容
2. 最终的loss值和alignment score
3. 与原模型的对比（改进百分比）
4. 消融实验的关键发现
5. 训练曲线图
6. Exit code (0=成功达标, 1=部分达标, 2=失败)