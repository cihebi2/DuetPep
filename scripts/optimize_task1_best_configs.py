#!/usr/bin/env python3
"""
Phase 2: 最佳架构配置优化
基于修复后的improved_heads.py，运行最有前景的配置：
1. Deep MLP (3层)
2. Attention Pooling
3. Deep MLP + LLRD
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
from scipy.stats import spearmanr, pearsonr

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
        return tokens

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = str(row['SMILES'])
        label = float(row['Permeability'])

        # Tokenize
        tokens = self.tokenize_smiles(smiles)
        token_ids = [self.cls_id] + [
            self.token_to_id.get(t, self.unk_id) for t in tokens
        ]

        # Truncate and pad
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]

        attention_mask = [1] * len(token_ids)

        # Pad
        padding_length = self.max_length - len(token_ids)
        token_ids += [self.pad_id] * padding_length
        attention_mask += [0] * padding_length

        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.float)
        }


def get_llrd_optimizer(model, base_lr, llrd_decay=0.95, weight_decay=0.01):
    """
    Layer-wise学习率衰减优化器
    上层学习率高，下层学习率低
    """
    # 分组参数
    param_groups = []

    # 任务头使用base_lr
    task_head_params = {
        "params": [p for n, p in model.named_parameters() if "task_head" in n and p.requires_grad],
        "lr": base_lr,
        "weight_decay": weight_decay
    }
    if task_head_params["params"]:
        param_groups.append(task_head_params)

    # 池化层使用base_lr (如果有)
    pooling_params = {
        "params": [p for n, p in model.named_parameters() if "pooling" in n and p.requires_grad],
        "lr": base_lr,
        "weight_decay": weight_decay
    }
    if pooling_params["params"]:
        param_groups.append(pooling_params)

    # 编码器层使用LLRD
    if hasattr(model.encoder, 'layers'):
        num_layers = len(model.encoder.layers)
        for i in range(num_layers -1, -1, -1):
            # 上层(i大)学习率高，下层(i小)学习率低
            layer_lr = base_lr * (llrd_decay ** (num_layers - 1 - i))
            layer_params = {
                "params": [p for n, p in model.encoder.layers[i].named_parameters() if p.requires_grad],
                "lr": layer_lr,
                "weight_decay": weight_decay
            }
            if layer_params["params"]:
                param_groups.append(layer_params)

    # Embedding层使用最低学习率
    embedding_params = {
        "params": [p for n, p in model.named_parameters()
                   if "embeddings" in n and p.requires_grad],
        "lr": base_lr * (llrd_decay ** num_layers),
        "weight_decay": weight_decay
    }
    if embedding_params["params"]:
        param_groups.append(embedding_params)

    optimizer = AdamW(param_groups)
    return optimizer


def train_one_epoch(model, dataloader, optimizer, scheduler, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    criterion = nn.MSELoss()

    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        outputs = model(input_ids, attention_mask)

        all_preds.extend(outputs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算指标
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    mae = mean_absolute_error(all_labels, all_preds)
    r2 = r2_score(all_labels, all_preds)
    spearman = spearmanr(all_labels, all_preds)[0]
    pearson = pearsonr(all_labels, all_preds)[0]

    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': spearman,
        'pearson': pearson
    }


def run_experiment(config_name, model_config, args, device):
    """运行单个实验"""
    print(f"\n{'='*70}")
    print(f"实验: {config_name}")
    print(f"{'='*70}")
    print(f"配置: {model_config}")

    # 数据路径
    data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
    vocab_path = PROJECT_ROOT / "data" / "vocab_ncaa.json"

    # 创建数据集
    train_dataset = PermeabilityDataset(data_dir / "train.csv", vocab_path, max_length=128)
    valid_dataset = PermeabilityDataset(data_dir / "valid.csv", vocab_path, max_length=128)
    test_dataset = PermeabilityDataset(data_dir / "test.csv", vocab_path, max_length=128)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=2)

    # 准备模型配置 - 移除优化器相关参数
    model_kwargs = {k: v for k, v in model_config.items()
                    if k not in ['use_llrd', 'llrd_decay']}

    # 创建模型
    model = create_improved_model(
        checkpoint_path=args.checkpoint,
        task_type="regression",
        freeze_encoder=False,
        **model_kwargs
    )
    model = model.to(device)

    # 优化器
    if model_config.get('use_llrd', False):
        optimizer = get_llrd_optimizer(model, args.lr, llrd_decay=model_config.get('llrd_decay', 0.95))
        print(f"✓ 使用LLRD优化器 (decay={model_config.get('llrd_decay', 0.95)})")
    else:
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        print(f"✓ 使用标准AdamW优化器")

    # 学习率调度器
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)

    # 训练
    best_valid_rmse = float('inf')
    best_epoch = 0
    patience_counter = 0
    test_results = None

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        valid_metrics = evaluate(model, valid_loader, device)

        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Valid RMSE: {valid_metrics['rmse']:.4f}, "
              f"Valid R²: {valid_metrics['r2']:.4f}")

        # Early stopping
        if valid_metrics['rmse'] < best_valid_rmse:
            best_valid_rmse = valid_metrics['rmse']
            best_epoch = epoch + 1
            patience_counter = 0

            # 评估测试集
            test_results = evaluate(model, test_loader, device)
            print(f"  ⭐ 新最佳! Test RMSE: {test_results['rmse']:.4f}, R²: {test_results['r2']:.4f}")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\n✅ 实验完成!")
    print(f"最佳Epoch: {best_epoch}")
    print(f"最佳验证RMSE: {best_valid_rmse:.4f}")
    print(f"测试RMSE: {test_results['rmse']:.4f}")
    print(f"测试R²: {test_results['r2']:.4f}")
    print(f"测试MAE: {test_results['mae']:.4f}")

    return {
        'config_name': config_name,
        'best_epoch': best_epoch,
        'valid_rmse': best_valid_rmse,
        'test_rmse': test_results['rmse'],
        'test_r2': test_results['r2'],
        'test_mae': test_results['mae'],
        'test_spearman': test_results['spearman'],
        'test_pearson': test_results['pearson']
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='/root/private_data/aa_peptide/student/checkpoints/teacher_stage2_ncaa/best_model.pt')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-4)  # Phase 1.1最佳配置
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--config', type=str, default='all', help='运行哪个配置: all, baseline, deep3, deep4, attention, llrd')
    args = parser.parse_args()

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 定义实验配置
    configs = {
        'baseline': {
            'head_type': 'standard',
            'pooling_type': 'cls',
            'dropout': 0.15
        },
        'deep3': {
            'head_type': 'deep',
            'num_layers': 3,
            'pooling_type': 'cls',
            'use_residual': True,
            'dropout': 0.15
        },
        'deep4': {
            'head_type': 'deep',
            'num_layers': 4,
            'pooling_type': 'cls',
            'use_residual': True,
            'dropout': 0.15
        },
        'attention': {
            'head_type': 'standard',
            'pooling_type': 'attention',
            'dropout': 0.15
        },
        'deep3_llrd': {
            'head_type': 'deep',
            'num_layers': 3,
            'pooling_type': 'cls',
            'use_residual': True,
            'dropout': 0.15,
            'use_llrd': True,
            'llrd_decay': 0.95
        },
        'attention_llrd': {
            'head_type': 'standard',
            'pooling_type': 'attention',
            'dropout': 0.15,
            'use_llrd': True,
            'llrd_decay': 0.95
        }
    }

    # 选择要运行的配置
    if args.config == 'all':
        selected_configs = configs
    else:
        selected_configs = {args.config: configs[args.config]}

    # 运行实验
    results = []
    for config_name, config in selected_configs.items():
        try:
            result = run_experiment(config_name, config, args, device)
            results.append(result)
        except Exception as e:
            print(f"\n❌ 实验 {config_name} 失败: {str(e)}")
            import traceback
            traceback.print_exc()

    # 保存结果
    if results:
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('test_rmse')

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "results" / f"phase2_architecture_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)

        results_df.to_csv(output_dir / "summary.csv", index=False)

        print(f"\n{'='*70}")
        print(f"所有实验完成！结果汇总：")
        print(f"{'='*70}")
        print(results_df[['config_name', 'test_rmse', 'test_r2', 'test_mae']].to_string(index=False))
        print(f"\n结果已保存至: {output_dir}")

        # 与baseline对比
        baseline_rmse = 0.7544  # Ensemble Average
        phase1_1_rmse = 0.8202  # Phase 1.1最佳

        best_result = results_df.iloc[0]
        print(f"\n🎯 最佳配置: {best_result['config_name']}")
        print(f"   测试RMSE: {best_result['test_rmse']:.4f}")
        print(f"   vs Phase 1.1: {((best_result['test_rmse'] - phase1_1_rmse) / phase1_1_rmse * 100):+.2f}%")
        print(f"   vs Baseline: {((best_result['test_rmse'] - baseline_rmse) / baseline_rmse * 100):+.2f}%")


if __name__ == "__main__":
    main()
