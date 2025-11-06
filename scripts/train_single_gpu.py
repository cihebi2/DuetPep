#!/usr/bin/env python3
"""
单GPU预训练测试脚本
用于快速测试学生模型的训练流程
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
from pathlib import Path
from tqdm import tqdm
import json
import time
import numpy as np

# 导入自定义模块
from src.models.student_model import create_student_model, StudentConfig
from src.data.dataloader import SMILESTokenizer, create_dataloader
from src.utils.metrics import MetricsTracker


def print_gpu_memory():
    """打印GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        print(f"GPU内存: {allocated:.2f}GB / 缓存: {cached:.2f}GB")


def train_step(model, batch, optimizer, scaler, device, mask_token_id):
    """单步训练"""
    model.train()

    # 移动数据到GPU
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)

    # 保存原始标签
    labels = input_ids.clone()

    # 混合精度训练
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        # 实现BERT风格的MLM masking
        # 随机选择15%的tokens进行masking
        mask_prob = 0.15
        rand = torch.rand(input_ids.shape, device=device)
        # 不mask特殊tokens (PAD=0, CLS=2, SEP=3)
        mask_positions = (rand < mask_prob) & (input_ids != 0) & (input_ids != 2) & (input_ids != 3)

        # 对选中的位置应用BERT策略:
        # 80% -> [MASK], 10% -> random token, 10% -> keep original
        mask_indices = mask_positions.nonzero(as_tuple=True)
        if len(mask_indices[0]) > 0:
            # 为每个mask位置生成随机数决定策略
            strategy_rand = torch.rand(len(mask_indices[0]), device=device)

            # 80%: 替换为[MASK] token
            mask_with_mask_token = strategy_rand < 0.8
            # 10%: 替换为随机token (0.8 <= rand < 0.9)
            mask_with_random = (strategy_rand >= 0.8) & (strategy_rand < 0.9)
            # 10%: 保持原始token (rand >= 0.9)

            # 应用masking
            for i, (batch_idx, seq_idx) in enumerate(zip(mask_indices[0], mask_indices[1])):
                if mask_with_mask_token[i]:
                    input_ids[batch_idx, seq_idx] = mask_token_id
                elif mask_with_random[i]:
                    # 随机token (避免特殊tokens 0,1,2,3)
                    input_ids[batch_idx, seq_idx] = torch.randint(4, 600, (1,), device=device)

        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # 计算masked语言模型损失 - 只在masked位置计算
        logits = outputs['logits']

        # 创建loss mask: 只计算被mask的位置
        loss_mask = mask_positions.view(-1)

        # 计算loss
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1))[loss_mask],
            labels.view(-1)[loss_mask]
        )

    # 反向传播
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return loss.item()


@torch.no_grad()
def evaluate(model, dataloader, device, mask_token_id):
    """评估函数"""
    model.eval()
    total_loss = 0
    num_batches = 0
    total_correct = 0
    total_masked = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        # 保存原始标签
        labels = input_ids.clone()

        # 应用相同的masking逻辑
        mask_prob = 0.15
        rand = torch.rand(input_ids.shape, device=device)
        mask_positions = (rand < mask_prob) & (input_ids != 0) & (input_ids != 2) & (input_ids != 3)

        mask_indices = mask_positions.nonzero(as_tuple=True)
        if len(mask_indices[0]) > 0:
            strategy_rand = torch.rand(len(mask_indices[0]), device=device)
            mask_with_mask_token = strategy_rand < 0.8
            mask_with_random = (strategy_rand >= 0.8) & (strategy_rand < 0.9)

            for i, (batch_idx, seq_idx) in enumerate(zip(mask_indices[0], mask_indices[1])):
                if mask_with_mask_token[i]:
                    input_ids[batch_idx, seq_idx] = mask_token_id
                elif mask_with_random[i]:
                    input_ids[batch_idx, seq_idx] = torch.randint(4, 600, (1,), device=device)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs['logits']
            loss_mask = mask_positions.view(-1)

            if loss_mask.sum() > 0:
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1))[loss_mask],
                    labels.view(-1)[loss_mask]
                )

                # 计算准确率
                preds = logits.view(-1, logits.size(-1))[loss_mask].argmax(dim=-1)
                correct = (preds == labels.view(-1)[loss_mask]).sum().item()
                total_correct += correct
                total_masked += loss_mask.sum().item()

                total_loss += loss.item()
                num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    accuracy = total_correct / total_masked if total_masked > 0 else 0

    return avg_loss, accuracy


def main():
    print("="*60)
    print("单GPU预训练测试")
    print("="*60)

    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # 加载配置
    config_path = 'config/training_config_single_gpu.yaml'
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)

    # 创建输出目录
    output_dir = Path('checkpoints/full_pretrain')  # 使用新的输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建Tokenizer并预先构建词表
    print("\n创建Tokenizer...")
    tokenizer = SMILESTokenizer(vocab_size=600)
    tokenizer.build_vocab_from_file('data/uniref50_smiles/train.csv', smiles_column='smiles')

    # 获取mask token ID
    mask_token_id = tokenizer.token_to_id.get('<MASK>', 1)  # 默认使用UNK
    print(f"MASK token ID: {mask_token_id}")
    print(f"词表大小: {len(tokenizer.token_to_id)}")

    # 创建数据加载器
    print("\n加载数据...")
    train_loader = create_dataloader(
        'data/uniref50_smiles/train.csv',
        tokenizer,
        batch_size=train_config['batch_size']['per_device_train_batch_size'],
        max_length=512,
        shuffle=True,
        num_workers=train_config['training']['dataloader']['num_workers']
    )

    valid_loader = create_dataloader(
        'data/uniref50_smiles/valid.csv',
        tokenizer,
        batch_size=train_config['batch_size']['per_device_eval_batch_size'],
        max_length=512,
        shuffle=False,
        num_workers=train_config['training']['dataloader']['num_workers']
    )

    print(f"训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(valid_loader)}")

    # 创建模型
    print("\n创建学生模型...")
    student_config = StudentConfig.from_yaml('config/student_config.yaml')
    # 添加一个简单的预测头用于MLM
    model = create_student_model(config_path='config/student_config.yaml')

    # 添加MLM头
    class MLMHead(nn.Module):
        def __init__(self, hidden_size, vocab_size):
            super().__init__()
            self.dense = nn.Linear(hidden_size, hidden_size)
            self.layer_norm = nn.LayerNorm(hidden_size)
            self.decoder = nn.Linear(hidden_size, vocab_size)

        def forward(self, hidden_states):
            hidden_states = self.dense(hidden_states)
            hidden_states = torch.nn.functional.gelu(hidden_states)
            hidden_states = self.layer_norm(hidden_states)
            return self.decoder(hidden_states)

    # 修改模型添加MLM头
    mlm_head = MLMHead(student_config.hidden_size, student_config.vocab_size)

    class StudentWithMLM(nn.Module):
        def __init__(self, base_model, mlm_head):
            super().__init__()
            self.base_model = base_model
            self.mlm_head = mlm_head

        def forward(self, input_ids, attention_mask=None):
            outputs = self.base_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            hidden_states = outputs['last_hidden_state']
            logits = self.mlm_head(hidden_states)
            outputs['logits'] = logits
            return outputs

    model = StudentWithMLM(model, mlm_head)
    model = model.to(device)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print_gpu_memory()

    # 创建优化器
    print("\n创建优化器...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config['optimizer']['learning_rate'],
        betas=train_config['optimizer']['betas'],
        eps=train_config['optimizer']['eps'],
        weight_decay=train_config['optimizer']['weight_decay']
    )

    # 学习率调度器
    from torch.optim.lr_scheduler import CosineAnnealingLR
    num_epochs = train_config['training']['num_epochs']
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=len(train_loader) * num_epochs,
        eta_min=train_config['optimizer']['learning_rate'] * train_config['lr_scheduler']['min_lr_ratio']
    )

    # 混合精度Scaler
    scaler = torch.cuda.amp.GradScaler()

    # 训练循环
    print(f"\n开始训练 ({num_epochs} epochs)...")
    print("="*60)

    training_history = []
    best_val_loss = float('inf')
    gradient_accumulation_steps = train_config['batch_size']['gradient_accumulation_steps']

    for epoch in range(num_epochs):
        epoch_start = time.time()
        train_losses = []

        # 训练阶段
        model.train()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for batch_idx, batch in enumerate(progress_bar):
            loss = train_step(model, batch, optimizer, scaler, device, mask_token_id)
            train_losses.append(loss)

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss:.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })

            scheduler.step()

            # 定期显示GPU内存
            if (batch_idx + 1) % 100 == 0:
                print_gpu_memory()

        # 计算平均训练损失
        avg_train_loss = np.mean(train_losses)

        # 验证阶段
        print(f"\nEpoch {epoch+1} 验证中...")
        val_loss, val_accuracy = evaluate(model, valid_loader, device, mask_token_id)

        # 记录历史
        epoch_time = time.time() - epoch_start
        history_entry = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'learning_rate': scheduler.get_last_lr()[0],
            'epoch_time': epoch_time
        }
        training_history.append(history_entry)

        # 打印epoch总结
        print(f"\nEpoch {epoch+1} 完成:")
        print(f"  训练损失: {avg_train_loss:.4f}")
        print(f"  验证损失: {val_loss:.4f}")
        print(f"  验证准确率: {val_accuracy:.4f}")
        print(f"  耗时: {epoch_time:.2f}秒")
        print_gpu_memory()

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'config': train_config
            }
            torch.save(checkpoint, output_dir / 'best_model.pt')
            print(f"✓ 保存最佳模型 (val_loss: {val_loss:.4f})")

        # 保存最新检查点
        torch.save(checkpoint, output_dir / 'latest_model.pt')

        # 保存训练历史
        with open(output_dir / 'training_history.json', 'w') as f:
            json.dump(training_history, f, indent=2)

    print("\n" + "="*60)
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print(f"模型保存在: {output_dir}")

    # 清理GPU缓存
    torch.cuda.empty_cache()
    print("\n最终GPU状态:")
    print_gpu_memory()


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)

    main()