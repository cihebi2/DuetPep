#!/usr/bin/env python3
"""
改进的双模态对比学习训练脚本

改进点:
1. MLP投影头 (3层)
2. GAT图编码器 (多头注意力)
3. NT-Xent损失函数
4. 数据增强 (SMILES masking, Graph edge dropping)
5. Warmup + Cosine Annealing学习率调度
6. 梯度裁剪
7. 消融实验

目标:
- Train Loss < 0.65 (从0.74降低)
- Test Alignment > 0.88 (从0.86提升)
"""

import sys
import json
import time
import math
import random
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.manifold import TSNE

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv, global_mean_pool, global_add_pool

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# 数据处理 (复用原始代码)
# =============================================================================

class SMILESTokenizer:
    """SMILES分词器"""
    def __init__(self):
        self.vocab = ['<PAD>', '<UNK>', '<CLS>', '<SEP>', '<MASK>'] + \
                     list("CNOSFPIBcnospKLMTRlmtr()[]=#-+@/\\123456789.")
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for i, c in enumerate(self.vocab)}
        self.max_len = 512
        self.mask_token_id = 4

    def encode(self, smiles):
        indices = []
        for char in smiles[:self.max_len]:
            indices.append(self.char2idx.get(char, 1))
        while len(indices) < self.max_len:
            indices.append(0)
        return torch.tensor(indices, dtype=torch.long)

    @property
    def vocab_size(self):
        return len(self.vocab)


def smiles_to_graph(smiles):
    """将SMILES转换为PyG Data对象"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)

        # 原子特征
        atom_features = []
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl']

        for atom in mol.GetAtoms():
            atom_symbol = atom.GetSymbol()
            atom_type_vec = [1 if atom_symbol == t else 0 for t in atom_types]
            charge = atom.GetFormalCharge()
            chirality = 0
            if atom.HasProp('_CIPCode'):
                cip = atom.GetProp('_CIPCode')
                if cip == 'R':
                    chirality = 1
                elif cip == 'S':
                    chirality = 2
            num_hs = atom.GetTotalNumHs()
            features = atom_type_vec + [charge, chirality, num_hs]
            atom_features.append(features)

        x = torch.tensor(atom_features, dtype=torch.float)

        # 边信息
        edge_indices = []
        edge_features = []
        bond_types = [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC
        ]

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_indices.append([i, j])
            edge_indices.append([j, i])

            bond_type = bond.GetBondType()
            bond_type_vec = [1 if bond_type == bt else 0 for bt in bond_types]
            edge_features.append(bond_type_vec)
            edge_features.append(bond_type_vec)

        if len(edge_indices) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    except Exception as e:
        return None


class DualModalDataset(Dataset):
    """双模态数据集"""
    def __init__(self, smiles_list, tokenizer):
        self.smiles_list = smiles_list
        self.tokenizer = tokenizer
        self.graphs = []
        self.valid_indices = []

        for i, smiles in enumerate(smiles_list):
            graph = smiles_to_graph(smiles)
            if graph is not None:
                self.graphs.append(graph)
                self.valid_indices.append(i)

        logger.info(f"Successfully converted {len(self.graphs)}/{len(smiles_list)} SMILES to graphs")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        smiles = self.smiles_list[self.valid_indices[idx]]
        graph = self.graphs[idx]
        smiles_tokens = self.tokenizer.encode(smiles)

        return {
            'smiles': smiles,
            'smiles_tokens': smiles_tokens,
            'graph': graph
        }


def collate_fn(batch):
    """自定义collate函数"""
    smiles_list = [item['smiles'] for item in batch]
    smiles_tokens = torch.stack([item['smiles_tokens'] for item in batch])
    graphs = [item['graph'] for item in batch]
    batched_graphs = Batch.from_data_list(graphs)

    return {
        'smiles': smiles_list,
        'smiles_tokens': smiles_tokens,
        'graph': batched_graphs
    }


# =============================================================================
# 数据增强
# =============================================================================

class SMILESAugmentation:
    """SMILES数据增强"""
    def __init__(self, vocab_size, mask_ratio=0.15):
        self.mask_ratio = mask_ratio
        self.mask_token_id = 4
        self.vocab_size = vocab_size

    def random_masking(self, input_ids):
        """随机掩码"""
        input_ids = input_ids.clone()
        batch_size, seq_len = input_ids.shape

        for i in range(batch_size):
            # 找到有效tokens (非padding)
            valid_mask = (input_ids[i] != 0)
            valid_indices = torch.where(valid_mask)[0]

            if len(valid_indices) == 0:
                continue

            # 随机选择要mask的位置
            num_mask = max(1, int(len(valid_indices) * self.mask_ratio))
            mask_indices = valid_indices[torch.randperm(len(valid_indices))[:num_mask]]

            # 80% -> [MASK], 10% -> random, 10% -> keep
            for idx in mask_indices:
                rand = random.random()
                if rand < 0.8:
                    input_ids[i, idx] = self.mask_token_id
                elif rand < 0.9:
                    input_ids[i, idx] = random.randint(5, self.vocab_size - 1)

        return input_ids


class GraphAugmentation:
    """图数据增强"""
    def __init__(self, drop_edge_ratio=0.1, noise_level=0.01):
        self.drop_edge_ratio = drop_edge_ratio
        self.noise_level = noise_level

    def augment(self, data):
        """增强图数据"""
        data = data.clone()

        # 随机删除边
        if random.random() > 0.5 and data.edge_index.size(1) > 0:
            num_edges = data.edge_index.size(1)
            keep_mask = torch.rand(num_edges) > self.drop_edge_ratio
            data.edge_index = data.edge_index[:, keep_mask]
            if hasattr(data, 'edge_attr') and data.edge_attr is not None:
                data.edge_attr = data.edge_attr[keep_mask]

        # 添加噪声到节点特征
        if random.random() > 0.5:
            noise = torch.randn_like(data.x) * self.noise_level
            data.x = data.x + noise

        return data


# =============================================================================
# 改进的模型架构
# =============================================================================

class ProjectionHead(nn.Module):
    """MLP投影头 (3层)"""
    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),

            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim, affine=False)
        )

    def forward(self, x):
        return self.net(x)


class ImprovedSMILESEncoder(nn.Module):
    """改进的SMILES编码器"""
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4,
                 hidden_dim=128, use_projection=True):
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, 512, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.use_projection = use_projection
        if use_projection:
            self.projection = ProjectionHead(d_model, hidden_dim * 2, hidden_dim)
        else:
            self.projection = nn.Linear(d_model, hidden_dim)

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens):
        x = self.embedding(tokens)
        # 确保位置编码在正确的设备上
        pos_enc = self.pos_encoding[:, :x.size(1), :].to(x.device)
        x = x + pos_enc

        padding_mask = (tokens == 0)
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)

        mask = (~padding_mask).float().unsqueeze(-1)
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        x = self.projection(x)
        x = self.norm(x)

        return x


class ImprovedGraphEncoder(nn.Module):
    """改进的Graph编码器 (使用GAT)"""
    def __init__(self, node_features=9, hidden_dim=128, use_projection=True):
        super().__init__()

        # 使用GAT替代GIN
        self.conv1 = GATConv(node_features, 64, heads=4, concat=True, dropout=0.1)
        self.conv2 = GATConv(256, 128, heads=2, concat=True, dropout=0.1)
        self.conv3 = GATConv(256, hidden_dim, heads=1, concat=False, dropout=0.1)

        self.use_projection = use_projection
        if use_projection:
            self.projection = ProjectionHead(hidden_dim, hidden_dim * 2, hidden_dim)
        else:
            self.projection = nn.Identity()

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)

        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)

        x = self.conv3(x, edge_index)

        x = global_mean_pool(x, batch)

        x = self.projection(x)
        x = self.norm(x)

        return x


class ImprovedDualModalEncoder(nn.Module):
    """改进的双模态编码器"""
    def __init__(self, vocab_size, use_projection=True):
        super().__init__()
        self.smiles_encoder = ImprovedSMILESEncoder(vocab_size, use_projection=use_projection)
        self.graph_encoder = ImprovedGraphEncoder(use_projection=use_projection)

    def forward_smiles(self, smiles_tokens):
        return self.smiles_encoder(smiles_tokens)

    def forward_graph(self, graph_data):
        return self.graph_encoder(graph_data)

    def forward(self, smiles_tokens, graph_data):
        h_smiles = self.forward_smiles(smiles_tokens)
        h_graph = self.forward_graph(graph_data)
        return h_smiles, h_graph


# =============================================================================
# NT-Xent损失函数
# =============================================================================

class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss"""
    def __init__(self, temperature=0.1, use_cosine=True):
        super().__init__()
        self.temperature = temperature
        self.use_cosine = use_cosine

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        device = z_i.device

        # L2 normalize
        if self.use_cosine:
            z_i = F.normalize(z_i, p=2, dim=1)
            z_j = F.normalize(z_j, p=2, dim=1)

        # 构造2N批次的表示
        representations = torch.cat([z_i, z_j], dim=0)

        # 计算相似度矩阵
        similarity_matrix = representations @ representations.T

        # 移除对角线
        mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))

        # 温度缩放
        similarity_matrix = similarity_matrix / self.temperature

        # 数值稳定性：夹紧相似度避免exp()溢出
        similarity_matrix = torch.clamp(similarity_matrix, min=-20, max=20)

        # 正样本掩码
        positives_mask = torch.zeros_like(similarity_matrix, dtype=torch.bool)
        for i in range(batch_size):
            positives_mask[i, batch_size + i] = 1
            positives_mask[batch_size + i, i] = 1

        # 计算loss
        exp_sim = torch.exp(similarity_matrix)
        log_prob = similarity_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True))
        mean_log_prob_pos = (positives_mask * log_prob).sum(1) / positives_mask.sum(1)
        loss = -mean_log_prob_pos.mean()

        return loss

    def get_alignment_score(self, z_i, z_j):
        """计算对齐分数"""
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)
        similarity = (z_i * z_j).sum(dim=1)
        return similarity.mean()


# =============================================================================
# 学习率调度器
# =============================================================================

class WarmupCosineSchedule:
    """Warmup + Cosine Annealing学习率调度器"""
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_step = 0

    def step(self):
        self.current_step += 1

        if self.current_step < self.warmup_steps:
            # Linear warmup
            lr_scale = self.current_step / self.warmup_steps
        else:
            # Cosine annealing
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))

        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = base_lr * lr_scale + self.min_lr * (1 - lr_scale)

    def get_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


# =============================================================================
# 训练和评估
# =============================================================================

def train_epoch(model, dataloader, optimizer, criterion, scheduler, device,
                tokenizer, use_augmentation=True):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    alignments = []

    smiles_aug = SMILESAugmentation(tokenizer.vocab_size) if use_augmentation else None
    graph_aug = GraphAugmentation() if use_augmentation else None

    pbar = tqdm(dataloader, desc='Training', leave=False)
    for batch in pbar:
        smiles_tokens = batch['smiles_tokens'].to(device)
        graph_data = batch['graph'].to(device)

        # 数据增强
        if use_augmentation and random.random() > 0.5:
            smiles_tokens = smiles_aug.random_masking(smiles_tokens)
        if use_augmentation and random.random() > 0.5:
            graph_data = graph_aug.augment(graph_data)

        # Forward
        h_smiles, h_graph = model(smiles_tokens, graph_data)

        # Loss
        loss = criterion(h_smiles, h_graph)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        # 使用config中的gradient_clip值
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()

        # Metrics
        alignment = criterion.get_alignment_score(h_smiles, h_graph)
        total_loss += loss.item()
        alignments.append(alignment.item())

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'align': f"{alignment.item():.4f}",
            'lr': f"{scheduler.get_lr()[0]:.6f}"
        })

    return total_loss / len(dataloader), np.mean(alignments)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_similarities = []

    for batch in dataloader:
        smiles_tokens = batch['smiles_tokens'].to(device)
        graph_data = batch['graph'].to(device)

        h_smiles, h_graph = model(smiles_tokens, graph_data)

        loss = criterion(h_smiles, h_graph)
        total_loss += loss.item()

        similarities = F.cosine_similarity(h_smiles, h_graph)
        all_similarities.append(similarities.cpu())

    avg_loss = total_loss / len(dataloader)
    alignment_score = torch.cat(all_similarities).mean().item()

    return avg_loss, alignment_score


# =============================================================================
# 主训练函数
# =============================================================================

def train_improved_contrastive(config=None, save_prefix='improved'):
    """主训练函数"""
    # 默认配置 (优化以避免NaN)
    if config is None:
        config = {
            'train_size': 1000,
            'val_size': 200,
            'test_size': 200,
            'batch_size': 16,  # 降低batch size提高稳定性
            'learning_rate': 1e-4,  # 降低学习率避免NaN
            'warmup_ratio': 0.15,  # 增加warmup比例
            'epochs': 50,  # 减少epochs加快实验
            'temperature': 0.2,  # 提高温度提高数值稳定性
            'device': 'cuda:1',  # 使用GPU 1
            'early_stopping_patience': 10,
            'seed': 42,
            'use_projection_head': True,
            'use_augmentation': True,
            'gradient_clip': 0.5,  # 更严格的梯度裁剪
        }

    # 设置随机种子
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])

    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    logger.info(f"Configuration: {json.dumps(config, indent=2)}")

    # 加载数据
    logger.info("Loading data...")
    train_df = pd.read_csv('data/ncaa_peptides/train.csv')
    valid_df = pd.read_csv('data/ncaa_peptides/valid.csv')
    test_df = pd.read_csv('data/ncaa_peptides/test.csv')

    train_smiles = train_df['smiles'].sample(n=config['train_size'], random_state=config['seed']).tolist()
    valid_smiles = valid_df['smiles'].sample(n=config['val_size'], random_state=config['seed']).tolist()
    test_smiles = test_df['smiles'].sample(n=config['test_size'], random_state=config['seed']).tolist()

    # 创建tokenizer和数据集
    tokenizer = SMILESTokenizer()
    train_dataset = DualModalDataset(train_smiles, tokenizer)
    valid_dataset = DualModalDataset(valid_smiles, tokenizer)
    test_dataset = DualModalDataset(test_smiles, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                              shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=config['batch_size'],
                              shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'],
                             shuffle=False, collate_fn=collate_fn)

    # 创建模型
    logger.info("Creating model...")
    model = ImprovedDualModalEncoder(
        vocab_size=tokenizer.vocab_size,
        use_projection=config.get('use_projection_head', True)
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params / 1e6:.2f}M")

    # 损失函数和优化器
    criterion = NTXentLoss(temperature=config['temperature'])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=0.01
    )

    # 学习率调度
    total_steps = config['epochs'] * len(train_loader)
    warmup_steps = int(total_steps * config['warmup_ratio'])
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps, total_steps)

    # 训练历史
    history = {
        'train_loss': [],
        'train_alignment': [],
        'val_loss': [],
        'val_alignment': [],
        'learning_rates': []
    }

    best_val_loss = float('inf')
    patience_counter = 0

    # 训练循环
    logger.info("Starting training...")
    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()

        # Training
        train_loss, train_align = train_epoch(
            model, train_loader, optimizer, criterion, scheduler, device,
            tokenizer, use_augmentation=config.get('use_augmentation', True)
        )

        # Validation
        val_loss, val_align = evaluate(model, valid_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        # Record history
        history['train_loss'].append(train_loss)
        history['train_alignment'].append(train_align)
        history['val_loss'].append(val_loss)
        history['val_alignment'].append(val_align)
        history['learning_rates'].append(scheduler.get_lr()[0])

        # Print progress
        logger.info(f"Epoch {epoch:3d}/{config['epochs']} | "
                   f"Train Loss: {train_loss:.4f} | "
                   f"Val Loss: {val_loss:.4f} | "
                   f"Train Align: {train_align:.4f} | "
                   f"Val Align: {val_align:.4f} | "
                   f"Time: {epoch_time:.1f}s")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), f'models/{save_prefix}_contrastive_model.pt')
            logger.info(f"  ⭐ Best model saved (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # 加载最佳模型进行最终评估
    model.load_state_dict(torch.load(f'models/{save_prefix}_contrastive_model.pt'))

    # 最终评估
    test_loss, test_alignment = evaluate(model, test_loader, criterion, device)
    final_train_loss = history['train_loss'][-patience_counter-1 if patience_counter > 0 else -1]
    final_val_loss = best_val_loss

    # GPU内存
    if torch.cuda.is_available():
        max_gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9
    else:
        max_gpu_mem = 0

    # 计算改进
    baseline_loss = 0.740
    baseline_alignment = 0.860

    metrics = {
        'test_loss': float(test_loss),
        'test_loss_std': float(np.std([val_loss for val_loss in history['val_loss'][-10:]])),
        'test_alignment': float(test_alignment),
        'test_alignment_std': float(np.std([val_align for val_align in history['val_alignment'][-10:]])),
        'final_train_loss': float(final_train_loss),
        'final_val_loss': float(final_val_loss),
        'overfitting_gap': float(final_val_loss - final_train_loss),
        'max_gpu_memory_gb': float(max_gpu_mem),
        'improvements': {
            'loss_reduction': f"{(baseline_loss - test_loss) / baseline_loss * 100:.1f}%",
            'alignment_improvement': f"{(test_alignment - baseline_alignment) / baseline_alignment * 100:.1f}%",
        },
        'config': config
    }

    # 保存结果
    with open(f'results/{save_prefix}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    with open(f'results/{save_prefix}_training_log.json', 'w') as f:
        json.dump(history, f, indent=2)

    logger.info(f"\nFinal Metrics:")
    logger.info(f"  Test Loss: {test_loss:.4f} (baseline: {baseline_loss:.4f})")
    logger.info(f"  Test Alignment: {test_alignment:.4f} (baseline: {baseline_alignment:.4f})")
    logger.info(f"  Max GPU Memory: {max_gpu_mem:.2f} GB")

    return metrics, history, model


# =============================================================================
# 消融实验
# =============================================================================

def ablation_study():
    """消融实验"""
    logger.info("\n" + "="*80)
    logger.info("Starting Ablation Study")
    logger.info("="*80)

    base_config = {
        'train_size': 1000,
        'val_size': 200,
        'test_size': 200,
        'batch_size': 32,
        'learning_rate': 5e-4,
        'warmup_ratio': 0.1,
        'epochs': 50,  # 减少epochs加速
        'temperature': 0.1,
        'device': 'cuda:0',
        'early_stopping_patience': 10,
        'seed': 42,
        'use_projection_head': True,
        'use_augmentation': True,
    }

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
    }

    ablation_results = {}

    for ablation_name, ablation_config in ablations.items():
        logger.info(f"\nRunning ablation: {ablation_config['description']}")

        # 修改配置
        config = base_config.copy()
        config.update(ablation_config['config_changes'])

        # 训练
        metrics, history, model = train_improved_contrastive(
            config=config,
            save_prefix=f'ablation_{ablation_name}'
        )

        ablation_results[ablation_name] = {
            'description': ablation_config['description'],
            'metrics': metrics
        }

        # 保存结果
        with open(f'results/ablation/{ablation_name}.json', 'w') as f:
            json.dump(ablation_results[ablation_name], f, indent=2)

        # 清理GPU内存
        del model
        torch.cuda.empty_cache()

    return ablation_results


# =============================================================================
# 可视化
# =============================================================================

def plot_training_curves(history, save_path='results/improved_loss_curves.png'):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Contrastive Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Alignment curves
    axes[0, 1].plot(history['train_alignment'], label='Train Alignment', linewidth=2)
    axes[0, 1].plot(history['val_alignment'], label='Val Alignment', linewidth=2)
    axes[0, 1].axhline(y=0.88, color='red', linestyle='--', alpha=0.5, label='Target (0.88)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Cosine Similarity')
    axes[0, 1].set_title('Embedding Alignment')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Learning rate
    axes[1, 0].plot(history['learning_rates'], linewidth=2, color='orange')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(alpha=0.3)

    # Overfitting gap
    overfitting_gap = np.array(history['val_loss']) - np.array(history['train_loss'])
    axes[1, 1].plot(overfitting_gap, linewidth=2, color='purple')
    axes[1, 1].axhline(y=0.15, color='red', linestyle='--', alpha=0.5, label='Target (<0.15)')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Val Loss - Train Loss')
    axes[1, 1].set_title('Overfitting Gap')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Training curves saved to {save_path}")


# =============================================================================
# 主程序
# =============================================================================

def main():
    print("="*80)
    print("Improved Dual-Modal Contrastive Learning")
    print("="*80)
    print()

    # 主模型训练
    logger.info("Training main improved model...")
    metrics, history, model = train_improved_contrastive()

    # 绘制训练曲线
    plot_training_curves(history)

    # 消融实验
    logger.info("\nStarting ablation study...")
    ablation_results = ablation_study()

    # 打印最终报告
    print("\n" + "="*80)
    print("FINAL REPORT")
    print("="*80)
    print(f"\nMain Model Metrics:")
    print(f"  Test Loss: {metrics['test_loss']:.4f} (target: <0.65)")
    print(f"  Test Alignment: {metrics['test_alignment']:.4f} (target: >0.88)")
    print(f"  Overfitting Gap: {metrics['overfitting_gap']:.4f} (target: <0.15)")
    print(f"  GPU Memory: {metrics['max_gpu_memory_gb']:.2f} GB")

    # 验证是否达标
    passed = (
        metrics['test_loss'] < 0.65 and
        metrics['test_alignment'] > 0.88 and
        metrics['overfitting_gap'] < 0.15 and
        metrics['max_gpu_memory_gb'] < 16
    )

    print(f"\nValidation:")
    print(f"  {'✓' if metrics['test_loss'] < 0.65 else '✗'} Test Loss < 0.65: {metrics['test_loss']:.4f}")
    print(f"  {'✓' if metrics['test_alignment'] > 0.88 else '✗'} Test Alignment > 0.88: {metrics['test_alignment']:.4f}")
    print(f"  {'✓' if metrics['overfitting_gap'] < 0.15 else '✗'} Overfitting Gap < 0.15: {metrics['overfitting_gap']:.4f}")
    print(f"  {'✓' if metrics['max_gpu_memory_gb'] < 16 else '✗'} GPU Memory < 16GB: {metrics['max_gpu_memory_gb']:.2f} GB")

    print(f"\n{'RESULT: PASS ✅' if passed else 'RESULT: PARTIAL ⚠️'}")

    # 保存配置
    with open('models/improved_contrastive_config.json', 'w') as f:
        json.dump(metrics['config'], f, indent=2)

    return 0 if passed else 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
