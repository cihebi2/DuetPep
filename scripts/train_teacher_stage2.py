"""
Stage 2: ncAA迁移训练
从Stage 1预训练的teacher模型迁移到ncAA数据
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import json
import argparse
from datetime import datetime

from src.data.dataloader import SMILESTokenizer, PeptideDataset
from src.models.student_model import PeptideTransformer


def train_step(model, batch, optimizer, scaler, device, mask_token_id, vocab_size):
    """单步训练"""
    model.train()

    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)

    # MLM masking (15% tokens)
    mask_prob = 0.15
    rand = torch.rand(input_ids.shape, device=device)

    # 不mask特殊tokens
    mask_positions = (
        (rand < mask_prob) &
        (input_ids != 0) &  # PAD
        (input_ids != 2) &  # CLS
        (input_ids != 3)    # SEP
    )

    # 保存原始labels
    labels = input_ids.clone()
    labels[~mask_positions] = -100

    # 应用masking: 80% mask, 10% random, 10% keep
    mask_indices = mask_positions.nonzero(as_tuple=True)

    if len(mask_indices[0]) > 0:
        mask_80 = torch.rand(len(mask_indices[0]), device=device) < 0.8
        input_ids[mask_indices[0][mask_80], mask_indices[1][mask_80]] = mask_token_id

        remaining_indices = (~mask_80).nonzero(as_tuple=True)[0]
        if len(remaining_indices) > 0:
            random_10 = torch.rand(len(remaining_indices), device=device) < 0.5
            random_indices = remaining_indices[random_10]
            batch_idx = mask_indices[0][remaining_indices[random_10]]
            seq_idx = mask_indices[1][remaining_indices[random_10]]
            input_ids[batch_idx, seq_idx] = torch.randint(
                4, vocab_size, (len(batch_idx),), device=device
            )

    # Forward pass with mixed precision
    with autocast():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, vocab_size), labels.view(-1))

    # Backward pass
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()

    # Calculate accuracy
    with torch.no_grad():
        predictions = torch.argmax(logits, dim=-1)
        mask_acc = (predictions == labels) & (labels != -100)
        accuracy = mask_acc.sum().item() / (labels != -100).sum().item()

    return loss.item(), accuracy


@torch.no_grad()
def evaluate(model, dataloader, device, mask_token_id, vocab_size):
    """评估模型"""
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    num_batches = 0

    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        # MLM masking
        mask_prob = 0.15
        rand = torch.rand(input_ids.shape, device=device)
        mask_positions = (
            (rand < mask_prob) &
            (input_ids != 0) &
            (input_ids != 2) &
            (input_ids != 3)
        )

        labels = input_ids.clone()
        labels[~mask_positions] = -100

        mask_indices = mask_positions.nonzero(as_tuple=True)
        if len(mask_indices[0]) > 0:
            mask_80 = torch.rand(len(mask_indices[0]), device=device) < 0.8
            input_ids[mask_indices[0][mask_80], mask_indices[1][mask_80]] = mask_token_id

            remaining_indices = (~mask_80).nonzero(as_tuple=True)[0]
            if len(remaining_indices) > 0:
                random_10 = torch.rand(len(remaining_indices), device=device) < 0.5
                random_indices = remaining_indices[random_10]
                batch_idx = mask_indices[0][remaining_indices[random_10]]
                seq_idx = mask_indices[1][remaining_indices[random_10]]
                input_ids[batch_idx, seq_idx] = torch.randint(
                    4, vocab_size, (len(batch_idx),), device=device
                )

        # Forward pass
        logits = model(input_ids=input_ids, attention_mask=attention_mask)

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, vocab_size), labels.view(-1))

        predictions = torch.argmax(logits, dim=-1)
        mask_acc = (predictions == labels) & (labels != -100)
        accuracy = mask_acc.sum().item() / (labels != -100).sum().item()

        total_loss += loss.item()
        total_accuracy += accuracy
        num_batches += 1

    return total_loss / num_batches, total_accuracy / num_batches


def main():
    parser = argparse.ArgumentParser(description='Stage 2: ncAA迁移训练')
    parser.add_argument('--pretrained_model', type=str, required=True,
                        help='Stage 1预训练模型checkpoint路径')
    parser.add_argument('--data_path', type=str, default='data/ncaa_peptides')
    parser.add_argument('--vocab_json', type=str, default='data/vocab_ncaa.json',
                        help='ncAA词表JSON文件')
    parser.add_argument('--old_vocab_size', type=int, default=19,
                        help='Stage 1词表大小')
    parser.add_argument('--new_vocab_size', type=int, default=31,
                        help='ncAA词表大小')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                        help='迁移学习学习率(比预训练低10x)')
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/teacher_stage2_ncaa')
    parser.add_argument('--log_file', type=str, default='logs/teacher_stage2.log')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--early_stopping_patience', type=int, default=10)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建目录
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Stage 2: ncAA迁移训练")
    print("=" * 80)

    # 1. 加载Stage 1 checkpoint
    print(f"\n1. 加载Stage 1预训练模型: {args.pretrained_model}")
    checkpoint = torch.load(args.pretrained_model, map_location=device)
    print(f"   - Epoch: {checkpoint['epoch']}")
    print(f"   - Validation accuracy: {checkpoint['valid_accuracy']*100:.2f}%")

    # 2. 创建模型（使用Stage 1的配置）
    from src.models.student_model import StudentConfig
    config_dict = checkpoint['config']
    config = StudentConfig(**config_dict)
    model = PeptideTransformer(config).to(device)

    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"   ✓ 模型加载成功")

    # 3. 扩展词表 15→31
    print(f"\n2. 扩展词表: {args.old_vocab_size} → {args.new_vocab_size}")
    model.extend_vocabulary(
        new_vocab_size=args.new_vocab_size,
        old_vocab_size=args.old_vocab_size,
        initialization_strategy="xavier"
    )

    # 4. 构建ncAA tokenizer
    print(f"\n3. 构建ncAA tokenizer...")
    with open(args.vocab_json, 'r', encoding='utf-8') as f:
        vocab_info = json.load(f)

    tokenizer = SMILESTokenizer(vocab_size=args.new_vocab_size)
    tokenizer.token_to_id = vocab_info['token_to_id']
    tokenizer.id_to_token = vocab_info['id_to_token']
    print(f"   ✓ 词表大小: {len(tokenizer.token_to_id)}")
    print(f"   - 新增tokens: {vocab_info['statistics']['new_tokens_vs_natural']}")

    # 5. 加载ncAA数据
    print(f"\n4. 加载ncAA数据: {args.data_path}")
    train_dataset = PeptideDataset(
        f'{args.data_path}/train.csv',
        tokenizer,
        max_length=512,
        smiles_column='smiles'
    )
    valid_dataset = PeptideDataset(
        f'{args.data_path}/valid.csv',
        tokenizer,
        max_length=512,
        smiles_column='smiles'
    )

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

    print(f"   - 训练集: {len(train_dataset)} 条")
    print(f"   - 验证集: {len(valid_dataset)} 条")

    # 6. 优化器（使用更低的学习率）
    print(f"\n5. 配置优化器...")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )
    print(f"   - Learning rate: {args.learning_rate} (10x lower than Stage 1)")

    scaler = GradScaler()

    # Training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'valid_loss': [],
        'valid_accuracy': [],
    }

    best_valid_accuracy = 0.0
    patience_counter = 0
    mask_token_id = tokenizer.token_to_id.get('<MASK>', 4)

    # Training loop
    print("\n" + "="*80)
    print("开始Stage 2训练 (ncAA迁移)")
    print("="*80)

    for epoch in range(args.max_epochs):
        epoch_start_time = datetime.now()

        # Training
        model.train()
        train_losses = []
        train_accuracies = []

        for batch_idx, batch in enumerate(train_loader):
            loss, accuracy = train_step(
                model, batch, optimizer, scaler, device,
                mask_token_id, args.new_vocab_size
            )

            train_losses.append(loss)
            train_accuracies.append(accuracy)

            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{args.max_epochs} | "
                      f"Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss:.4f} | "
                      f"Acc: {accuracy*100:.2f}%")

        # Validation
        valid_loss, valid_accuracy = evaluate(
            model, valid_loader, device, mask_token_id, args.new_vocab_size
        )

        # Update history
        avg_train_loss = np.mean(train_losses)
        avg_train_accuracy = np.mean(train_accuracies)
        history['train_loss'].append(avg_train_loss)
        history['train_accuracy'].append(avg_train_accuracy)
        history['valid_loss'].append(valid_loss)
        history['valid_accuracy'].append(valid_accuracy)

        epoch_time = (datetime.now() - epoch_start_time).total_seconds()

        print(f"\nEpoch {epoch+1}/{args.max_epochs} | Time: {epoch_time:.1f}s")
        print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_accuracy*100:.2f}%")
        print(f"Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_accuracy*100:.2f}%")

        # Save best model
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config.__dict__,
                'tokenizer': {
                    'token_to_id': tokenizer.token_to_id,
                    'id_to_token': tokenizer.id_to_token,
                },
                'vocab_info': vocab_info,
                'valid_accuracy': valid_accuracy,
                'stage': 'stage2_ncaa',
            }, f'{args.checkpoint_dir}/best_model.pt')

            print(f"✓ Saved best model (accuracy: {valid_accuracy*100:.2f}%)")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{args.early_stopping_patience}")

        # Early stopping
        if patience_counter >= args.early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

        print("-" * 80)

    # Save training history
    with open(f'{args.checkpoint_dir}/training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "="*80)
    print("Stage 2 Training Completed!")
    print("="*80)
    print(f"Best validation accuracy: {best_valid_accuracy*100:.2f}%")
    print(f"Model saved to: {args.checkpoint_dir}/best_model.pt")
    print(f"\nReady for Progressive Distillation!")


if __name__ == '__main__':
    main()
