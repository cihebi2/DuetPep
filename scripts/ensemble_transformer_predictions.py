#!/usr/bin/env python3
"""
生成Transformer预测用于集成
使用最佳Finetune模型
"""

import os
import sys
import json
import re
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr, pearsonr

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from student_model import PeptideStudentModel, StudentConfig

# 路径设置
DATA_DIR = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
CHECKPOINT_PATH = PROJECT_ROOT / "results" / "task1_finetune_20251029_103040" / "best_model.pt"
VOCAB_PATH = PROJECT_ROOT / "data" / "vocab_ncaa.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ensemble"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


class TaskHeadedModel(torch.nn.Module):
    """带任务头的模型"""

    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = torch.nn.Dropout(dropout)
        self.task_head = torch.nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        # 获取编码器输出
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # 提取last_hidden_state
        if isinstance(encoder_outputs, dict):
            sequence_output = encoder_outputs["last_hidden_state"]
        else:
            sequence_output = encoder_outputs[0]

        # CLS token pooling
        pooled_output = sequence_output[:, 0, :]  # [batch, hidden_size]

        # 任务头
        pooled_output = self.dropout(pooled_output)
        logits = self.task_head(pooled_output).squeeze(-1)  # [batch]

        return logits


def load_model(checkpoint_path, vocab_size, device):
    """加载模型"""
    print(f"\n加载模型: {checkpoint_path}")

    # 创建配置
    config = StudentConfig(
        vocab_size=vocab_size,
        hidden_size=768,
        num_hidden_layers=9,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512
    )

    # 创建编码器
    encoder = PeptideStudentModel(config)

    # 创建带任务头的模型
    model = TaskHeadedModel(encoder, dropout=0.1)

    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(f"  ✓ 模型加载成功")

    return model


@torch.no_grad()
def generate_predictions(model, dataloader, device):
    """生成预测"""
    print(f"\n生成Transformer预测...")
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

    print(f"  ✓ 预测范围: [{all_preds.min():.4f}, {all_preds.max():.4f}]")
    print(f"  ✓ 预测均值: {all_preds.mean():.4f}")
    print(f"  ✓ 标签均值: {all_labels.mean():.4f}")

    return all_preds, all_labels


def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred)[0]
    pearson = pearsonr(y_true, y_pred)[0]

    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': spearman,
        'pearson': pearson
    }


def main():
    print("="*70)
    print("生成Transformer预测用于集成")
    print("="*70)

    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 1. 加载词表
    print("\n[1/4] 加载词表...")
    with open(VOCAB_PATH, 'r') as f:
        vocab = json.load(f)
    vocab_size = len(vocab['token_to_id'])
    print(f"  ✓ 词表大小: {vocab_size}")

    # 2. 创建数据集
    print("\n[2/4] 加载测试数据...")
    test_dataset = PermeabilityDataset(DATA_DIR / "test.csv", VOCAB_PATH, max_length=128)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)
    print(f"  ✓ 测试集样本数: {len(test_dataset)}")

    # 3. 加载模型
    print("\n[3/4] 加载模型...")
    model = load_model(CHECKPOINT_PATH, vocab_size, device)

    # 4. 生成预测
    print("\n[4/4] 生成预测...")
    y_pred, y_true = generate_predictions(model, test_loader, device)

    # 5. 计算指标
    print("\n计算评估指标...")
    metrics = calculate_metrics(y_true, y_pred)

    print(f"\n{'='*70}")
    print(f"Transformer测试集性能")
    print(f"{'='*70}")
    print(f"RMSE:     {metrics['rmse']:.4f}")
    print(f"MAE:      {metrics['mae']:.4f}")
    print(f"R²:       {metrics['r2']:.4f}")
    print(f"Spearman: {metrics['spearman']:.4f}")
    print(f"Pearson:  {metrics['pearson']:.4f}")

    # 6. 保存结果
    print(f"\n保存结果...")

    # 保存预测
    pred_path = OUTPUT_DIR / "transformer_test_predictions.npy"
    np.save(pred_path, y_pred)
    print(f"  ✓ 测试预测已保存: {pred_path}")

    label_path = OUTPUT_DIR / "transformer_test_labels.npy"
    np.save(label_path, y_true)
    print(f"  ✓ 测试标签已保存: {label_path}")

    # 保存详细CSV
    csv_path = OUTPUT_DIR / "transformer_test_predictions_detailed.csv"
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    results_df = pd.DataFrame({
        'SMILES': test_df['SMILES'].values,
        'true_permeability': y_true,
        'transformer_pred': y_pred,
        'residual': y_true - y_pred
    })
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ 详细结果CSV已保存: {csv_path}")

    # 保存指标
    metrics_path = OUTPUT_DIR / "transformer_metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write(f"Transformer测试集性能\n")
        f.write(f"="*50 + "\n")
        f.write(f"RMSE:     {metrics['rmse']:.4f}\n")
        f.write(f"MAE:      {metrics['mae']:.4f}\n")
        f.write(f"R²:       {metrics['r2']:.4f}\n")
        f.write(f"Spearman: {metrics['spearman']:.4f}\n")
        f.write(f"Pearson:  {metrics['pearson']:.4f}\n")
    print(f"  ✓ 指标已保存: {metrics_path}")

    print(f"\n{'='*70}")
    print(f"✅ Transformer预测生成完成！")
    print(f"{'='*70}")

    return metrics['rmse']


if __name__ == "__main__":
    main()
