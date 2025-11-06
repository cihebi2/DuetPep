#!/usr/bin/env python3
"""
Test 4: Dual-Modal Contrastive Learning (1D+2D)

功能：
1. SMILES Encoder: Transformer (3层, 256d) → 投影到128d
2. Graph Encoder: GIN (2层) → 128d
3. 对比学习损失: InfoNCE (temperature=0.07)

训练配置：
- 训练集: 1,000条 (从train.csv抽样)
- 验证集: 200条 (从valid.csv抽样)
- 测试集: 200条 (从test.csv抽样)
- Batch size: 32
- Learning rate: 1e-4
- Epochs: 20 (early stopping patience=5)
- Device: cuda:0

验证标准：
- Train loss < 0.5
- |Val loss - Train loss| < 0.2
- Alignment score > 0.7
- GPU memory < 20 GB
"""

import sys
import json
import time
import logging
import pickle
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, global_mean_pool

# 设置日志
log_file = Path("tests/results/test4.log")
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# 数据处理
# ============================================================================

class SMILESTokenizer:
    """简单的SMILES分词器"""

    def __init__(self):
        # 常见SMILES字符
        self.vocab = ['<PAD>', '<UNK>'] + list("CNOSFClBr()[]=#-+@/\\123456789.")
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for i, c in enumerate(self.vocab)}
        self.max_len = 512

    def encode(self, smiles):
        """将SMILES转换为token索引"""
        indices = []
        for char in smiles[:self.max_len]:
            indices.append(self.char2idx.get(char, 1))  # 1 = <UNK>
        # Padding
        while len(indices) < self.max_len:
            indices.append(0)  # 0 = <PAD>
        return torch.tensor(indices, dtype=torch.long)

    @property
    def vocab_size(self):
        return len(self.vocab)


def smiles_to_graph(smiles):
    """
    将SMILES转换为PyG Data对象

    原子特征 (9维):
    - atom_type (6维): C, N, O, S, F, Cl one-hot
    - charge (1维): 形式电荷
    - chirality (1维): 手性
    - num_Hs (1维): 氢原子数

    边特征 (4维):
    - bond_type (4维): SINGLE, DOUBLE, TRIPLE, AROMATIC one-hot
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)

        # 原子特征
        atom_features = []
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl']

        for atom in mol.GetAtoms():
            # atom_type one-hot
            atom_symbol = atom.GetSymbol()
            atom_type_vec = [1 if atom_symbol == t else 0 for t in atom_types]

            # charge
            charge = atom.GetFormalCharge()

            # chirality
            chirality = 0
            if atom.HasProp('_CIPCode'):
                cip = atom.GetProp('_CIPCode')
                if cip == 'R':
                    chirality = 1
                elif cip == 'S':
                    chirality = 2

            # num_Hs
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

            # 双向边
            edge_indices.append([i, j])
            edge_indices.append([j, i])

            # bond_type one-hot
            bond_type = bond.GetBondType()
            bond_type_vec = [1 if bond_type == bt else 0 for bt in bond_types]

            edge_features.append(bond_type_vec)
            edge_features.append(bond_type_vec)

        if len(edge_indices) == 0:
            # 单原子分子
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    except Exception as e:
        logger.warning(f"Failed to convert SMILES to graph: {e}")
        return None


class DualModalDataset(Dataset):
    """双模态数据集"""

    def __init__(self, smiles_list, tokenizer):
        self.smiles_list = smiles_list
        self.tokenizer = tokenizer

        # 预处理graph数据
        self.graphs = []
        self.valid_indices = []

        logger.info(f"Processing {len(smiles_list)} SMILES into graphs...")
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

        # SMILES tokenization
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

    # 使用PyG的Batch来处理图数据
    batched_graphs = Batch.from_data_list(graphs)

    return {
        'smiles': smiles_list,
        'smiles_tokens': smiles_tokens,
        'graph': batched_graphs
    }


# ============================================================================
# 模型架构
# ============================================================================

class SMILESEncoder(nn.Module):
    """SMILES编码器: Transformer (3层, 256d) → 投影到128d"""

    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3, dim_feedforward=1024, max_len=512):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.projection = nn.Linear(d_model, 128)

    def forward(self, tokens):
        """
        Args:
            tokens: [batch_size, seq_len]
        Returns:
            embeddings: [batch_size, 128]
        """
        # Embedding + Position encoding
        x = self.embedding(tokens)  # [batch, seq_len, d_model]
        x = x + self.pos_encoding[:, :x.size(1), :]

        # Create padding mask
        padding_mask = (tokens == 0)  # [batch, seq_len]

        # Transformer encoding
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)

        # Global mean pooling (ignore padding)
        mask = (~padding_mask).float().unsqueeze(-1)  # [batch, seq_len, 1]
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # [batch, d_model]

        # Projection to shared space
        x = self.projection(x)  # [batch, 128]

        return x


class GraphEncoder(nn.Module):
    """Graph编码器: GIN (2层) → 128d"""

    def __init__(self, node_features=9, hidden_dim=128):
        super().__init__()

        # GIN layers
        self.conv1 = GINConv(
            nn.Sequential(
                nn.Linear(node_features, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        )

        self.conv2 = GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        )

    def forward(self, data):
        """
        Args:
            data: PyG Batch object
        Returns:
            embeddings: [batch_size, 128]
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # GIN layers
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)

        # Global mean pooling
        x = global_mean_pool(x, batch)  # [batch_size, hidden_dim]

        return x


class DualModalEncoder(nn.Module):
    """双模态编码器"""

    def __init__(self, vocab_size):
        super().__init__()

        self.smiles_encoder = SMILESEncoder(vocab_size)
        self.graph_encoder = GraphEncoder()

    def forward_smiles(self, smiles_tokens):
        return self.smiles_encoder(smiles_tokens)

    def forward_graph(self, graph_data):
        return self.graph_encoder(graph_data)

    def forward(self, smiles_tokens, graph_data):
        h_smiles = self.forward_smiles(smiles_tokens)
        h_graph = self.forward_graph(graph_data)
        return h_smiles, h_graph


class ContrastiveLoss(nn.Module):
    """InfoNCE对比学习损失"""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, h_smiles, h_graph):
        """
        Args:
            h_smiles: [batch_size, 128]
            h_graph: [batch_size, 128]
        Returns:
            loss: scalar
        """
        # L2 normalize
        h_smiles = F.normalize(h_smiles, dim=1)
        h_graph = F.normalize(h_graph, dim=1)

        # 相似度矩阵
        sim = torch.matmul(h_smiles, h_graph.T) / self.temperature  # [batch, batch]

        # InfoNCE loss (对称版本)
        labels = torch.arange(len(h_smiles), device=h_smiles.device)
        loss_smiles_to_graph = F.cross_entropy(sim, labels)
        loss_graph_to_smiles = F.cross_entropy(sim.T, labels)

        loss = (loss_smiles_to_graph + loss_graph_to_smiles) / 2

        return loss


# ============================================================================
# 训练和评估
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    for batch in dataloader:
        smiles_tokens = batch['smiles_tokens'].to(device)
        graph_data = batch['graph'].to(device)

        # Forward
        h_smiles, h_graph = model(smiles_tokens, graph_data)

        # Loss
        loss = criterion(h_smiles, h_graph)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_similarities = []

    for batch in dataloader:
        smiles_tokens = batch['smiles_tokens'].to(device)
        graph_data = batch['graph'].to(device)

        # Forward
        h_smiles, h_graph = model(smiles_tokens, graph_data)

        # Loss
        loss = criterion(h_smiles, h_graph)
        total_loss += loss.item()

        # Alignment score (cosine similarity)
        similarities = F.cosine_similarity(h_smiles, h_graph)
        all_similarities.append(similarities.cpu())

    avg_loss = total_loss / len(dataloader)
    alignment_score = torch.cat(all_similarities).mean().item()

    return avg_loss, alignment_score


# ============================================================================
# 主函数
# ============================================================================

def main():
    # 配置
    config = {
        'train_size': 1000,
        'val_size': 200,
        'test_size': 200,
        'batch_size': 64,  # 增加batch size
        'learning_rate': 3e-4,  # 适中的学习率
        'epochs': 100,  # 更多epochs
        'temperature': 0.1,  # 适中的temperature
        'device': 'cuda:0',
        'early_stopping_patience': 15,  # 更多patience
        'seed': 42,
        'use_scheduler': True  # 使用学习率调度器
    }

    # 设置随机种子
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    print("=" * 80)
    print("Test 4: Dual-Modal Contrastive Learning")
    print("=" * 80)
    print()

    print("Configuration:")
    print(f"  - Training samples: {config['train_size']:,}")
    print(f"  - Validation samples: {config['val_size']}")
    print(f"  - Test samples: {config['test_size']}")
    print(f"  - Batch size: {config['batch_size']}")
    print(f"  - Learning rate: {config['learning_rate']}")
    print(f"  - Device: {device}")
    print()

    # 加载数据
    logger.info("Loading data...")
    train_df = pd.read_csv('data/ncaa_peptides/train.csv')
    valid_df = pd.read_csv('data/ncaa_peptides/valid.csv')
    test_df = pd.read_csv('data/ncaa_peptides/test.csv')

    # 抽样
    train_smiles = train_df['smiles'].sample(n=config['train_size'], random_state=config['seed']).tolist()
    valid_smiles = valid_df['smiles'].sample(n=config['val_size'], random_state=config['seed']).tolist()
    test_smiles = test_df['smiles'].sample(n=config['test_size'], random_state=config['seed']).tolist()

    logger.info(f"Loaded {len(train_smiles)} train, {len(valid_smiles)} val, {len(test_smiles)} test samples")

    # 创建tokenizer
    tokenizer = SMILESTokenizer()
    logger.info(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # 创建数据集
    train_dataset = DualModalDataset(train_smiles, tokenizer)
    valid_dataset = DualModalDataset(valid_smiles, tokenizer)
    test_dataset = DualModalDataset(test_smiles, tokenizer)

    # 创建dataloader
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)

    # 创建模型
    logger.info("Creating model...")
    model = DualModalEncoder(vocab_size=tokenizer.vocab_size).to(device)

    # 计算参数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model:")
    print(f"  - SMILES Encoder: Transformer (3 layers, 256d)")
    print(f"  - Graph Encoder: GIN (2 layers, 128d)")
    print(f"  - Shared space: 128d")
    print(f"  - Total parameters: {num_params / 1e6:.1f}M")
    print()

    # 损失函数和优化器
    criterion = ContrastiveLoss(temperature=config['temperature'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

    # 学习率调度器
    if config.get('use_scheduler', False):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=1e-6)
    else:
        scheduler = None

    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_alignment': [],
        'epoch_times': []
    }

    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    # 训练循环
    print("Training...")
    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()

        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)

        # 验证
        val_loss, val_alignment = evaluate(model, valid_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        # GPU内存
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.max_memory_allocated() / 1e9
        else:
            gpu_mem = 0

        # 记录
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_alignment'].append(val_alignment)
        history['epoch_times'].append(epoch_time)

        # 打印
        print(f"Epoch {epoch:2d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.3f} | "
              f"Val Loss: {val_loss:.3f} | "
              f"Alignment: {val_alignment:.3f} | "
              f"Time: {epoch_time:.1f}s | "
              f"Mem: {gpu_mem:.1f}GB", end='')

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), 'tests/results/test4_model.pt')
            print(" ⭐")
        else:
            patience_counter += 1
            print()

        # 学习率调度
        if scheduler is not None:
            scheduler.step()

        if patience_counter >= config['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {config['early_stopping_patience']} epochs)")
            break

    print()
    print(f"Best model: Epoch {best_epoch}")
    print()

    # 加载最佳模型
    model.load_state_dict(torch.load('tests/results/test4_model.pt'))

    # 测试集评估
    test_loss, test_alignment = evaluate(model, test_loader, criterion, device)
    final_train_loss = history['train_loss'][best_epoch - 1]
    final_val_loss = best_val_loss

    # GPU内存
    if torch.cuda.is_available():
        max_gpu_mem = torch.cuda.max_memory_allocated() / 1e9
    else:
        max_gpu_mem = 0

    # 最终指标
    print("Final Metrics:")
    print(f"  - Train loss: {final_train_loss:.3f}")
    print(f"  - Val loss: {final_val_loss:.3f}")
    print(f"  - Test loss: {test_loss:.3f}")
    print(f"  - Test alignment score: {test_alignment:.3f}")
    print(f"  - Max GPU memory: {max_gpu_mem:.1f} GB")
    print()

    # 验证
    print("Validation:")
    passed = True

    # 1. Train loss < 0.5
    check1 = final_train_loss < 0.5
    print(f"  {'✓' if check1 else '✗'} Training loss < 0.5: {final_train_loss:.3f} {'✓' if check1 else '✗'}")
    passed = passed and check1

    # 2. |Val loss - Train loss| < 0.2
    overfitting = abs(final_val_loss - final_train_loss)
    check2 = overfitting < 0.2
    print(f"  {'✓' if check2 else '✗'} No overfitting (|val-train| < 0.2): {overfitting:.3f} {'✓' if check2 else '✗'}")
    passed = passed and check2

    # 3. Alignment score > 0.7
    check3 = test_alignment > 0.7
    print(f"  {'✓' if check3 else '✗'} Alignment score > 0.7: {test_alignment:.3f} {'✓' if check3 else '✗'}")
    passed = passed and check3

    # 4. GPU memory < 20GB
    check4 = max_gpu_mem < 20
    print(f"  {'✓' if check4 else '✗'} GPU memory < 20GB: {max_gpu_mem:.1f} GB {'✓' if check4 else '✗'}")
    passed = passed and check4

    print()

    if passed:
        print("RESULT: PASS ✅")
        exit_code = 0
    else:
        print("RESULT: FAIL ❌")
        exit_code = 1

    print()

    # 保存训练日志
    training_log = {
        'config': config,
        'history': {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_loss': [float(x) for x in history['val_loss']],
            'val_alignment': [float(x) for x in history['val_alignment']],
            'epoch_times': [float(x) for x in history['epoch_times']]
        },
        'best_epoch': best_epoch,
        'best_val_loss': float(best_val_loss),
        'final_metrics': {
            'train_loss': float(final_train_loss),
            'val_loss': float(final_val_loss),
            'test_loss': float(test_loss),
            'test_alignment': float(test_alignment),
            'max_gpu_memory_gb': float(max_gpu_mem),
            'convergence': check1 and check2
        },
        'validation': {
            'train_loss_ok': check1,
            'no_overfitting': check2,
            'alignment_ok': check3,
            'memory_ok': check4,
            'overall_pass': passed
        }
    }

    with open('tests/results/test4_training_log.json', 'w') as f:
        json.dump(training_log, f, indent=2)

    logger.info("Training log saved to tests/results/test4_training_log.json")

    # 绘制损失曲线
    plt.figure(figsize=(12, 4))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
    plt.axvline(x=best_epoch - 1, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch ({best_epoch})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Contrastive Loss')
    plt.legend()
    plt.grid(alpha=0.3)

    # Alignment曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['val_alignment'], label='Val Alignment', color='green', linewidth=2)
    plt.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='Target (0.7)')
    plt.axvline(x=best_epoch - 1, color='red', linestyle='--', alpha=0.5)
    plt.xlabel('Epoch')
    plt.ylabel('Cosine Similarity')
    plt.title('Embedding Alignment')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('tests/results/test4_loss_curve.png', dpi=150, bbox_inches='tight')
    logger.info("Loss curve saved to tests/results/test4_loss_curve.png")

    print("Outputs:")
    print("  - Training log: tests/results/test4_training_log.json")
    print("  - Best model: tests/results/test4_model.pt")
    print("  - Loss curves: tests/results/test4_loss_curve.png")
    print()

    return exit_code


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
