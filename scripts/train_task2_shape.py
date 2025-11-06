#!/usr/bin/env python3
"""
任务2: nc-CPP分子形状分类 (二分类: Circle vs Lariat)
支持freeze和fine-tune两种策略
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
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from downstream_models import create_downstream_model


class ShapeDataset(Dataset):
    """分子形状分类数据集"""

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

        # 标签映射
        self.label_map = {'Circle': 0, 'Lariat': 1}
        self.id_to_label = {0: 'Circle', 1: 'Lariat'}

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
        shape = row['Molecule_Shape']
        label = self.label_map[shape]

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
            'labels': torch.tensor(label, dtype=torch.long)
        }


def evaluate(model, dataloader, device, freeze_encoder=False):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # 前向传播
            logits = model(input_ids, attention_mask, freeze_encoder=freeze_encoder)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }


def train_epoch(model, train_loader, optimizer, device, freeze_encoder=False):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # 前向传播
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, freeze_encoder=freeze_encoder)
        loss = criterion(logits, labels)

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            avg_loss = total_loss / (batch_idx + 1)
            print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {avg_loss:.4f}")

    return total_loss / len(train_loader)


def main(args):
    """主训练函数"""
    print("=" * 80)
    print(f"任务2: nc-CPP分子形状分类 ({args.strategy}策略)")
    print("=" * 80)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "results" / f"task2_{args.strategy}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 保存配置
    config = vars(args)
    with open(output_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # 数据路径
    data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task2_shape"
    vocab_path = PROJECT_ROOT / "data" / "vocab_ncaa.json"

    print(f"\n加载数据集...")
    train_dataset = ShapeDataset(data_dir / "train.csv", vocab_path)
    valid_dataset = ShapeDataset(data_dir / "valid.csv", vocab_path)
    test_dataset = ShapeDataset(data_dir / "test.csv", vocab_path)

    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(valid_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")

    # 打印类别分布
    train_df = pd.read_csv(data_dir / "train.csv")
    print(f"\n类别分布:")
    print(train_df['Molecule_Shape'].value_counts())

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 创建模型
    print(f"\n创建模型...")
    checkpoint_path = PROJECT_ROOT / args.checkpoint
    freeze_encoder = (args.strategy == 'freeze')

    model = create_downstream_model(
        checkpoint_path=checkpoint_path,
        task_type='classification',
        num_classes=2,  # Circle vs Lariat
        freeze_encoder=freeze_encoder,
        dropout=args.dropout
    )
    model = model.to(device)

    # 优化器和调度器
    if freeze_encoder:
        # 只优化任务头
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )
    else:
        # Fine-tune: 编码器用较小学习率
        optimizer = AdamW([
            {'params': model.encoder.parameters(), 'lr': args.learning_rate * 0.1},
            {'params': model.task_head.parameters(), 'lr': args.learning_rate}
        ], weight_decay=args.weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练循环
    print(f"\n开始训练 ({args.epochs} epochs)...")
    best_valid_f1 = 0.0
    best_epoch = 0
    history = []

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)

        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, device, freeze_encoder)

        # 验证
        valid_metrics = evaluate(model, valid_loader, device, freeze_encoder)

        # 学习率衰减
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # 记录
        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'valid_loss': valid_metrics['loss'],
            'valid_accuracy': valid_metrics['accuracy'],
            'valid_precision': valid_metrics['precision'],
            'valid_recall': valid_metrics['recall'],
            'valid_f1': valid_metrics['f1'],
            'learning_rate': current_lr
        }
        history.append(epoch_info)

        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Valid Loss: {valid_metrics['loss']:.4f}, "
              f"Acc: {valid_metrics['accuracy']:.4f}, "
              f"F1: {valid_metrics['f1']:.4f}")
        print(f"  Precision: {valid_metrics['precision']:.4f}, "
              f"Recall: {valid_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.2e}")

        # 保存最佳模型
        if valid_metrics['f1'] > best_valid_f1:
            best_valid_f1 = valid_metrics['f1']
            best_epoch = epoch + 1

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_f1': valid_metrics['f1'],
                'config': config
            }, output_dir / "best_model.pt")

            print(f"  ✓ 保存最佳模型 (F1: {best_valid_f1:.4f})")

    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history.csv", index=False)

    # 加载最佳模型并在测试集上评估
    print(f"\n加载最佳模型 (Epoch {best_epoch})...")
    checkpoint = torch.load(output_dir / "best_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"\n在测试集上评估...")
    test_metrics = evaluate(model, test_loader, device, freeze_encoder)

    print(f"\n测试集结果:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1: {test_metrics['f1']:.4f}")
    print(f"\n混淆矩阵:")
    print(f"  {test_metrics['confusion_matrix']}")

    # 保存最终结果
    final_results = {
        'strategy': args.strategy,
        'best_epoch': best_epoch,
        'best_valid_f1': best_valid_f1,
        'test_metrics': test_metrics,
        'config': config
    }

    with open(output_dir / "final_results.json", 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\n训练完成! 结果保存至: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="任务2: 分子形状分类训练")

    # 训练策略
    parser.add_argument('--strategy', type=str, required=True, choices=['freeze', 'finetune'],
                        help='训练策略: freeze或finetune')

    # 模型参数
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/teacher_stage2_ncaa/best_model.pt',
                        help='Stage2预训练模型路径')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout率')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='权重衰减')

    # 设备参数
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU设备ID')

    args = parser.parse_args()
    main(args)
