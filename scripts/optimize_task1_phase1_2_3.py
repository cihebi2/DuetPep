#!/usr/bin/env python3
"""
Phase 1.2 & 1.3: 架构优化和LLRD
- 深层任务头 (3-4层MLP)
- 注意力池化
- Layer-wise学习率衰减 (LLRD)
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from improved_heads import create_improved_model


class PermeabilityDataset(Dataset):
    """渗透性预测数据集"""

    def __init__(self, csv_path, vocab_path, max_length=512):
        self.df = pd.read_csv(csv_path)
        self.max_length = max_length

        # 加载词表
        with open(vocab_path, 'r') as f:
            vocab = json.load(f)
        self.token_to_id = vocab['token_to_id']
        self.pad_id = self.token_to_id['<PAD>']
        self.cls_id = self.token_to_id['<CLS>']
        self.unk_id = self.token_to_id['<UNK>']

    def tokenize_smiles(self, smiles):
        """SMILES tokenization"""
        pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
        tokens = re.findall(pattern, smiles)
        token_ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        return token_ids

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = row['SMILES']
        permeability = float(row['Permeability'])

        # Tokenize
        token_ids = self.tokenize_smiles(smiles)
        token_ids = [self.cls_id] + token_ids[:self.max_length-1]

        # Padding
        attention_mask = [1] * len(token_ids)
        padding_length = self.max_length - len(token_ids)
        token_ids += [self.pad_id] * padding_length
        attention_mask += [0] * padding_length

        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(permeability, dtype=torch.float)
        }


def get_llrd_optimizer(model, base_lr, llrd_decay=0.95, weight_decay=0.01):
    """
    创建带Layer-wise学习率衰减的优化器

    Args:
        model: 模型
        base_lr: 基础学习率（应用于任务头）
        llrd_decay: 层级衰减率 (每层学习率 = base_lr * llrd_decay^depth)
        weight_decay: 权重衰减

    Returns:
        optimizer: AdamW优化器
    """
    # 获取编码器层数
    num_layers = model.encoder.config.num_hidden_layers

    # 分组参数
    param_groups = []

    # 1. 任务头参数 (最高学习率)
    task_head_params = []
    for name, param in model.named_parameters():
        if 'task_head' in name or 'pooling' in name:
            task_head_params.append(param)

    if task_head_params:
        param_groups.append({
            'params': task_head_params,
            'lr': base_lr,
            'weight_decay': weight_decay
        })
        print(f"任务头学习率: {base_lr:.6f}")

    # 2. 编码器参数 (按层递减)
    for layer_idx in range(num_layers - 1, -1, -1):
        layer_params = []
        # 深度：越接近任务头的层，深度越小，学习率越高
        depth_from_top = num_layers - 1 - layer_idx
        layer_lr = base_lr * (llrd_decay ** depth_from_top)

        # 收集该层的参数
        for name, param in model.named_parameters():
            if f'encoder.layers.{layer_idx}.' in name:
                layer_params.append(param)

        if layer_params:
            param_groups.append({
                'params': layer_params,
                'lr': layer_lr,
                'weight_decay': weight_decay
            })
            print(f"Layer {layer_idx} 学习率: {layer_lr:.6f} (深度 {depth_from_top})")

    # 3. Embedding和其他参数
    other_params = []
    for name, param in model.named_parameters():
        if 'embeddings' in name or 'encoder.norm' in name:
            other_params.append(param)

    if other_params:
        # Embedding层使用最小学习率
        emb_lr = base_lr * (llrd_decay ** num_layers)
        param_groups.append({
            'params': other_params,
            'lr': emb_lr,
            'weight_decay': weight_decay
        })
        print(f"Embedding学习率: {emb_lr:.6f}")

    optimizer = AdamW(param_groups)
    return optimizer


def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.MSELoss()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            preds = model(input_ids, attention_mask, freeze_encoder=False)
            loss = criterion(preds, labels)

            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    mse = mean_squared_error(all_labels, all_preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(all_labels, all_preds)
    r2 = r2_score(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)

    return {
        'loss': avg_loss,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }


def train_epoch(model, train_loader, optimizer, scheduler, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    criterion = nn.MSELoss()

    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        preds = model(input_ids, attention_mask, freeze_encoder=False)
        loss = criterion(preds, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def train_with_config(config, train_loader, valid_loader, test_loader, device, output_dir):
    """使用特定配置训练模型"""

    print(f"\n{'='*80}")
    print(f"训练配置:")
    print(f"  任务头类型: {config['head_type']}")
    print(f"  MLP层数: {config.get('num_layers', 'N/A')}")
    print(f"  池化策略: {config['pooling_type']}")
    print(f"  使用LLRD: {config['use_llrd']}")
    print(f"  学习率: {config['lr']}")
    print(f"  LLRD衰减率: {config.get('llrd_decay', 'N/A')}")
    print(f"  Dropout: {config['dropout']}")
    print(f"{'='*80}\n")

    # 创建模型
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "teacher_stage2_ncaa" / "best_model.pt"
    model = create_improved_model(
        checkpoint_path=checkpoint_path,
        task_type='regression',
        freeze_encoder=False,
        dropout=config['dropout'],
        head_type=config['head_type'],
        num_layers=config.get('num_layers', 3),
        pooling_type=config['pooling_type'],
        use_residual=config.get('use_residual', True)
    )
    model = model.to(device)

    # 创建优化器
    if config['use_llrd']:
        optimizer = get_llrd_optimizer(
            model,
            base_lr=config['lr'],
            llrd_decay=config.get('llrd_decay', 0.95),
            weight_decay=config['weight_decay']
        )
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        print(f"标准优化器学习率: {config['lr']:.6f}")

    # 学习率调度器 (Warmup + Cosine)
    epochs = config['epochs']
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * config['warmup_ratio'])

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 训练循环
    best_valid_rmse = float('inf')
    best_epoch = 0
    history = {'train_loss': [], 'valid_rmse': [], 'valid_r2': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        valid_metrics = evaluate(model, valid_loader, device)

        history['train_loss'].append(train_loss)
        history['valid_rmse'].append(valid_metrics['rmse'])
        history['valid_r2'].append(valid_metrics['r2'])

        print(f"训练损失: {train_loss:.4f}")
        print(f"验证 RMSE: {valid_metrics['rmse']:.4f}, R²: {valid_metrics['r2']:.4f}")

        if valid_metrics['rmse'] < best_valid_rmse:
            best_valid_rmse = valid_metrics['rmse']
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_rmse': best_valid_rmse,
                'config': config
            }, output_dir / "best_model.pt")
            print(f"✓ 保存最佳模型")

        if epoch - best_epoch > 15:
            print(f"\n早停")
            break

    # 测试集评估
    checkpoint = torch.load(output_dir / "best_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, device)

    print(f"\n{'='*80}")
    print(f"最佳结果 (Epoch {best_epoch+1}):")
    print(f"  测试 RMSE: {test_metrics['rmse']:.4f}")
    print(f"  测试 R²: {test_metrics['r2']:.4f}")
    print(f"  测试 MAE: {test_metrics['mae']:.4f}")
    print(f"{'='*80}\n")

    results = {
        'config': config,
        'best_epoch': best_epoch,
        'best_valid_rmse': best_valid_rmse,
        'test_metrics': test_metrics,
        'history': history
    }

    with open(output_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)

    return test_metrics['rmse'], test_metrics['r2']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据路径
    data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
    vocab_path = PROJECT_ROOT / "data" / "vocab_ncaa.json"

    # 实验配置列表
    # 基于Phase 1.1的最佳超参数（假设lr=1e-4, warmup=0.1, dropout=0.15）
    base_config = {
        'lr': 1e-4,
        'warmup_ratio': 0.1,
        'dropout': 0.15,
        'batch_size': 32,
        'weight_decay': 0.01,
        'epochs': args.epochs
    }

    experiments = [
        # 1. Baseline: 标准2层MLP
        {**base_config, 'name': 'baseline', 'head_type': 'standard', 'pooling_type': 'cls', 'use_llrd': False},

        # 2. 深层MLP (3层)
        {**base_config, 'name': '3layer_mlp', 'head_type': 'deep', 'num_layers': 3, 'pooling_type': 'cls', 'use_llrd': False, 'use_residual': True},

        # 3. 深层MLP (4层)
        {**base_config, 'name': '4layer_mlp', 'head_type': 'deep', 'num_layers': 4, 'pooling_type': 'cls', 'use_llrd': False, 'use_residual': True},

        # 4. 注意力池化
        {**base_config, 'name': 'attention_pooling', 'head_type': 'deep', 'num_layers': 3, 'pooling_type': 'attention', 'use_llrd': False, 'use_residual': True},

        # 5. MeanMax池化
        {**base_config, 'name': 'meanmax_pooling', 'head_type': 'deep', 'num_layers': 3, 'pooling_type': 'meanmax', 'use_llrd': False, 'use_residual': True},

        # 6. LLRD (3层MLP)
        {**base_config, 'name': 'llrd_3layer', 'head_type': 'deep', 'num_layers': 3, 'pooling_type': 'cls', 'use_llrd': True, 'llrd_decay': 0.95, 'use_residual': True},

        # 7. LLRD + 注意力池化
        {**base_config, 'name': 'llrd_attention', 'head_type': 'deep', 'num_layers': 3, 'pooling_type': 'attention', 'use_llrd': True, 'llrd_decay': 0.95, 'use_residual': True},

        # 8. 最优组合：4层MLP + LLRD + 注意力池化
        {**base_config, 'name': 'best_combo', 'head_type': 'deep', 'num_layers': 4, 'pooling_type': 'attention', 'use_llrd': True, 'llrd_decay': 0.95, 'use_residual': True},
    ]

    print(f"\n总共 {len(experiments)} 个实验")
    print(f"预计总时间: {len(experiments) * 2:.1f} 小时\n")

    # 加载数据
    print("加载数据...")
    train_dataset = PermeabilityDataset(data_dir / "train.csv", vocab_path)
    valid_dataset = PermeabilityDataset(data_dir / "valid.csv", vocab_path)
    test_dataset = PermeabilityDataset(data_dir / "test.csv", vocab_path)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = PROJECT_ROOT / "results" / f"phase1_architecture_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 运行所有实验
    all_results = []

    for idx, config in enumerate(experiments, 1):
        print(f"\n{'#'*80}")
        print(f"实验 {idx}/{len(experiments)}: {config['name']}")
        print(f"{'#'*80}")

        exp_dir = results_dir / config['name']
        exp_dir.mkdir(exist_ok=True)

        try:
            test_rmse, test_r2 = train_with_config(
                config, train_loader, valid_loader, test_loader, device, exp_dir
            )

            all_results.append({
                'experiment': config['name'],
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                'head_type': config['head_type'],
                'pooling_type': config['pooling_type'],
                'use_llrd': config['use_llrd']
            })
        except Exception as e:
            print(f"实验 {config['name']} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 保存汇总结果
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('test_rmse')
    results_df.to_csv(results_dir / "summary.csv", index=False)

    print(f"\n{'='*80}")
    print(f"架构优化完成!")
    print(f"{'='*80}\n")
    print("所有结果:")
    print(results_df.to_string(index=False))

    best_result = results_df.iloc[0]
    print(f"\n最佳配置: {best_result['experiment']}")
    print(f"  测试 RMSE: {best_result['test_rmse']:.4f}")
    print(f"  测试 R²: {best_result['test_r2']:.4f}")

    baseline_rmse = 0.754
    gap = best_result['test_rmse'] - baseline_rmse
    print(f"\n与最佳baseline (0.754) 的差距: {gap:.4f} ({gap/baseline_rmse*100:.1f}%)")


if __name__ == "__main__":
    main()
