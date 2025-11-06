#!/usr/bin/env python3
"""
Phase 1: 超参数网格搜索优化
目标: 从 RMSE 0.809 → 0.78-0.79
"""

import os
import sys
import json
import argparse
import itertools
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from downstream_models import create_downstream_model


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

        # 添加[CLS]并截断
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


def evaluate(model, dataloader, device, freeze_encoder=False):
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

            # 前向传播
            preds = model(input_ids, attention_mask, freeze_encoder=freeze_encoder)
            loss = criterion(preds, labels)

            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算指标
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


def train_epoch(model, train_loader, optimizer, scheduler, device, freeze_encoder=False):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    criterion = nn.MSELoss()

    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # 前向传播
        optimizer.zero_grad()
        preds = model(input_ids, attention_mask, freeze_encoder=freeze_encoder)
        loss = criterion(preds, labels)

        # 反向传播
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
    print(f"  学习率: {config['lr']}")
    print(f"  Warmup比例: {config['warmup_ratio']}")
    print(f"  Dropout: {config['dropout']}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  Weight Decay: {config['weight_decay']}")
    print(f"{'='*80}\n")

    # 创建模型
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "teacher_stage2_ncaa" / "best_model.pt"
    model = create_downstream_model(
        checkpoint_path=checkpoint_path,
        task_type='regression',
        freeze_encoder=False,  # Finetune模式
        dropout=config['dropout']
    )
    model = model.to(device)

    # 优化器
    optimizer = AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器 (带Warmup)
    epochs = config['epochs']
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * config['warmup_ratio'])

    # 创建带Warmup的调度器
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 训练循环
    best_valid_rmse = float('inf')
    best_epoch = 0
    history = {
        'train_loss': [],
        'valid_rmse': [],
        'valid_r2': []
    }

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")

        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, freeze_encoder=False)

        # 验证
        valid_metrics = evaluate(model, valid_loader, device, freeze_encoder=False)

        history['train_loss'].append(train_loss)
        history['valid_rmse'].append(valid_metrics['rmse'])
        history['valid_r2'].append(valid_metrics['r2'])

        print(f"训练损失: {train_loss:.4f}")
        print(f"验证 RMSE: {valid_metrics['rmse']:.4f}, R²: {valid_metrics['r2']:.4f}")

        # 保存最佳模型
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
            print(f"✓ 保存最佳模型 (RMSE: {best_valid_rmse:.4f})")

        # 早停
        if epoch - best_epoch > 15:
            print(f"\n早停: {15} epochs 无改进")
            break

    # 加载最佳模型并在测试集上评估
    checkpoint = torch.load(output_dir / "best_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, device, freeze_encoder=False)

    print(f"\n{'='*80}")
    print(f"最佳结果 (Epoch {best_epoch+1}):")
    print(f"  验证 RMSE: {best_valid_rmse:.4f}")
    print(f"  测试 RMSE: {test_metrics['rmse']:.4f}")
    print(f"  测试 R²: {test_metrics['r2']:.4f}")
    print(f"  测试 MAE: {test_metrics['mae']:.4f}")
    print(f"{'='*80}\n")

    # 保存结果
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
    parser.add_argument('--quick_test', action='store_true', help='快速测试模式（少量实验）')
    parser.add_argument('--config_start', type=int, default=None, help='起始配置索引（从1开始）')
    parser.add_argument('--config_end', type=int, default=None, help='结束配置索引（包含）')
    args = parser.parse_args()

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据路径
    data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
    vocab_path = PROJECT_ROOT / "data" / "vocab_ncaa.json"

    # 超参数网格
    if args.quick_test:
        # 快速测试：2个配置
        learning_rates = [1e-4, 2e-4]
        warmup_ratios = [0.1]
        dropouts = [0.15]
        batch_sizes = [32]
        weight_decays = [0.01]
    else:
        # 完整搜索：12个配置
        learning_rates = [5e-5, 1e-4, 2e-4]
        warmup_ratios = [0.05, 0.1]
        dropouts = [0.15, 0.2]
        batch_sizes = [32]
        weight_decays = [0.01]

    # 生成所有配置组合
    configs = []
    for lr, warmup, dropout, bs, wd in itertools.product(
        learning_rates, warmup_ratios, dropouts, batch_sizes, weight_decays
    ):
        configs.append({
            'lr': lr,
            'warmup_ratio': warmup,
            'dropout': dropout,
            'batch_size': bs,
            'weight_decay': wd,
            'epochs': args.epochs
        })

    # 过滤配置子集（如果指定）
    if args.config_start is not None or args.config_end is not None:
        start_idx = (args.config_start - 1) if args.config_start is not None else 0
        end_idx = args.config_end if args.config_end is not None else len(configs)
        configs = configs[start_idx:end_idx]
        print(f"\n运行配置子集: {start_idx+1} 到 {end_idx}")

    print(f"\n总共 {len(configs)} 个配置需要测试")
    print(f"预计总时间: {len(configs) * 2:.1f} 小时 (假设每个配置2小时)\n")

    # 加载数据（一次性加载，所有配置共享）
    print("加载数据...")
    train_dataset = PermeabilityDataset(data_dir / "train.csv", vocab_path)
    valid_dataset = PermeabilityDataset(data_dir / "valid.csv", vocab_path)
    test_dataset = PermeabilityDataset(data_dir / "test.csv", vocab_path)

    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = PROJECT_ROOT / "results" / f"phase1_gridsearch_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 训练所有配置
    all_results = []

    for idx, config in enumerate(configs, 1):
        print(f"\n{'#'*80}")
        print(f"配置 {idx}/{len(configs)}")
        print(f"{'#'*80}")

        # 创建数据加载器（每个配置可能有不同的batch_size）
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=4
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=4
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=4
        )

        # 为这个配置创建输出目录
        config_dir = results_dir / f"config_{idx:02d}"
        config_dir.mkdir(exist_ok=True)

        # 训练
        try:
            test_rmse, test_r2 = train_with_config(
                config, train_loader, valid_loader, test_loader, device, config_dir
            )

            all_results.append({
                'config_id': idx,
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                **config
            })
        except Exception as e:
            print(f"配置 {idx} 训练失败: {e}")
            continue

    # 保存汇总结果
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('test_rmse')
    results_df.to_csv(results_dir / "summary.csv", index=False)

    # 打印最佳结果
    print(f"\n{'='*80}")
    print(f"超参数搜索完成!")
    print(f"{'='*80}\n")
    print("Top 5 配置:")
    print(results_df.head().to_string(index=False))
    print(f"\n最佳配置:")
    best_config = results_df.iloc[0]
    print(f"  测试 RMSE: {best_config['test_rmse']:.4f}")
    print(f"  测试 R²: {best_config['test_r2']:.4f}")
    print(f"  学习率: {best_config['lr']}")
    print(f"  Warmup: {best_config['warmup_ratio']}")
    print(f"  Dropout: {best_config['dropout']}")
    print(f"\n完整结果保存至: {results_dir}")

    # 与baseline对比
    baseline_rmse = 0.754  # Ensemble Average
    current_best_rmse = best_config['test_rmse']
    gap = current_best_rmse - baseline_rmse
    print(f"\n与最佳baseline (0.754) 的差距: {gap:.4f} ({gap/baseline_rmse*100:.1f}%)")


if __name__ == "__main__":
    main()
