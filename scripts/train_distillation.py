#!/usr/bin/env python3
"""
知识蒸馏训练脚本
支持从SMI-TED到学生模型的两阶段渐进式蒸馏
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

# 导入自定义模块
from src.models.student_model import create_student_model, StudentConfig
from src.models.distillation import create_distillation_trainer
from src.data.dataloader import SMILESTokenizer, create_dataloader
from src.utils.metrics import MetricsTracker, compute_metrics
from src.utils.distributed import (
    setup_distributed, cleanup_distributed,
    is_main_process, print_once, save_on_master,
    barrier, reduce_dict
)


def parse_args():
    parser = argparse.ArgumentParser(description='训练学生模型')

    # 配置文件
    parser.add_argument('--student_config', type=str, default='config/student_config.yaml',
                        help='学生模型配置文件')
    parser.add_argument('--distillation_config', type=str, default='config/distillation_config.yaml',
                        help='蒸馏配置文件')
    parser.add_argument('--training_config', type=str, default='config/training_config.yaml',
                        help='训练配置文件')

    # 数据路径
    parser.add_argument('--train_data', type=str, default='data/pretrained/train.csv',
                        help='训练数据路径')
    parser.add_argument('--val_data', type=str, default='data/pretrained/valid.csv',
                        help='验证数据路径')
    parser.add_argument('--test_data', type=str, default='data/pretrained/test.csv',
                        help='测试数据路径')

    # 教师特征
    parser.add_argument('--teacher_features_dir', type=str, default=None,
                        help='预提取的SMI-TED特征目录')

    # 输出目录
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='输出目录')

    # 训练参数覆盖
    parser.add_argument('--batch_size', type=int, default=None,
                        help='批次大小(覆盖配置文件)')
    parser.add_argument('--num_epochs', type=int, default=None,
                        help='训练轮数(覆盖配置文件)')
    parser.add_argument('--learning_rate', type=float, default=None,
                        help='学习率(覆盖配置文件)')

    # 分布式
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='DDP local rank')

    # 其他
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复训练')
    parser.add_argument('--eval_only', action='store_true',
                        help='只评估不训练')

    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_configs(args):
    """加载所有配置文件"""
    configs = {}

    # 学生模型配置
    with open(args.student_config, 'r') as f:
        configs['student'] = yaml.safe_load(f)

    # 蒸馏配置
    with open(args.distillation_config, 'r') as f:
        configs['distillation'] = yaml.safe_load(f)

    # 训练配置
    with open(args.training_config, 'r') as f:
        configs['training'] = yaml.safe_load(f)

    return configs


def create_optimizer(model: nn.Module, config: dict):
    """创建优化器"""
    optimizer_config = config['optimizer']
    lr = optimizer_config['learning_rate']
    weight_decay = optimizer_config['weight_decay']

    # 参数分组
    no_decay = ['bias', 'norm', 'LayerNorm', 'RMSNorm']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters()
                      if not any(nd in n for nd in no_decay) and 'distillation' not in n],
            'weight_decay': weight_decay,
            'lr': lr
        },
        {
            'params': [p for n, p in model.named_parameters()
                      if any(nd in n for nd in no_decay) and 'distillation' not in n],
            'weight_decay': 0.0,
            'lr': lr
        },
        {
            'params': [p for n, p in model.named_parameters()
                      if 'distillation' in n],
            'weight_decay': 0.0,
            'lr': lr * 0.1
        }
    ]

    # 选择优化器类型
    optimizer_type = optimizer_config.get('type', 'adamw')

    if optimizer_type == 'adamw_8bit':
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                optimizer_grouped_parameters,
                betas=optimizer_config['betas'],
                eps=optimizer_config['eps']
            )
        except ImportError:
            print_once("bitsandbytes未安装,使用标准AdamW")
            optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                betas=optimizer_config['betas'],
                eps=optimizer_config['eps']
            )
    else:
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            betas=optimizer_config['betas'],
            eps=optimizer_config['eps']
        )

    return optimizer


def create_scheduler(optimizer, config: dict, num_training_steps: int):
    """创建学习率调度器"""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
    from torch.optim.lr_scheduler import SequentialLR

    scheduler_config = config['lr_scheduler']

    # Warmup阶段
    warmup_steps = int(num_training_steps * scheduler_config['warmup_ratio'])

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_steps
    )

    # 主调度器
    main_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_training_steps - warmup_steps,
        eta_min=optimizer.param_groups[0]['lr'] * scheduler_config['min_lr_ratio']
    )

    # 组合
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_steps]
    )

    return scheduler


def train_epoch(
    model: nn.Module,
    trainer,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    epoch: int,
    device: str,
    config: dict
) -> dict:
    """训练一个epoch"""
    model.train()
    metrics_tracker = MetricsTracker()

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=not is_main_process())

    for step, batch in enumerate(progress_bar):
        # 前向传播
        loss, loss_dict = trainer.training_step(
            batch,
            teacher_logits=batch.get('teacher_logits'),
            teacher_hidden_states=batch.get('teacher_hidden_states')
        )

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        if config['training']['max_grad_norm'] > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['max_grad_norm']
            )

        optimizer.step()
        scheduler.step()

        # 更新指标
        if 'labels' in batch:
            with torch.no_grad():
                outputs = model(
                    input_ids=batch['input_ids'].to(device),
                    attention_mask=batch['attention_mask'].to(device)
                )
                preds = outputs['logits'].argmax(dim=-1)
                metrics_tracker.update(
                    preds,
                    batch['labels'].to(device),
                    loss=loss.item()
                )

        # 更新进度条
        progress_bar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'lr': f"{scheduler.get_last_lr()[0]:.2e}"
        })

    # 计算epoch指标
    epoch_metrics = metrics_tracker.compute()

    # 分布式平均
    if torch.distributed.is_initialized():
        epoch_metrics = reduce_dict(epoch_metrics, average=True)

    return epoch_metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str
) -> dict:
    """评估模型"""
    model.eval()
    metrics_tracker = MetricsTracker()

    progress_bar = tqdm(dataloader, desc="Evaluating", disable=not is_main_process())

    for batch in progress_bar:
        outputs = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device)
        )

        preds = outputs['logits'].argmax(dim=-1)
        probs = torch.softmax(outputs['logits'], dim=-1)

        if 'labels' in batch:
            metrics_tracker.update(
                preds,
                batch['labels'].to(device),
                probs
            )

    # 计算指标
    metrics = metrics_tracker.compute()

    # 分布式平均
    if torch.distributed.is_initialized():
        metrics = reduce_dict(metrics, average=True)

    return metrics


def main():
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 初始化分布式
    is_distributed = setup_distributed()

    # 设置设备
    if torch.cuda.is_available():
        if is_distributed:
            device = torch.device(f'cuda:{args.local_rank}')
        else:
            device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')

    print_once(f"Using device: {device}")

    # 加载配置
    configs = load_configs(args)

    # 覆盖配置(如果提供)
    if args.batch_size:
        configs['training']['batch_size']['per_device_train_batch_size'] = args.batch_size
    if args.num_epochs:
        configs['training']['training']['num_epochs'] = args.num_epochs
    if args.learning_rate:
        configs['training']['optimizer']['learning_rate'] = args.learning_rate

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置
    if is_main_process():
        with open(output_dir / 'training_args.json', 'w') as f:
            json.dump(vars(args), f, indent=2)

    # 创建Tokenizer
    print_once("创建Tokenizer...")
    tokenizer = SMILESTokenizer(vocab_size=configs['student']['vocab_size'])

    # 创建数据加载器
    print_once("加载数据...")
    train_loader = create_dataloader(
        args.train_data,
        tokenizer,
        batch_size=configs['training']['batch_size']['per_device_train_batch_size'],
        max_length=configs['student']['max_position_embeddings'],
        shuffle=True,
        num_workers=configs['training']['training']['dataloader']['num_workers']
    )

    val_loader = create_dataloader(
        args.val_data,
        tokenizer,
        batch_size=configs['training']['batch_size']['per_device_eval_batch_size'],
        max_length=configs['student']['max_position_embeddings'],
        shuffle=False,
        num_workers=configs['training']['training']['dataloader']['num_workers']
    )

    print_once(f"训练样本数: {len(train_loader.dataset)}")
    print_once(f"验证样本数: {len(val_loader.dataset)}")

    # 创建模型
    print_once("创建学生模型...")
    student_config = StudentConfig(**configs['student'])
    model = create_student_model()
    model = model.to(device)

    # 分布式包装
    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank
        )

    # 创建蒸馏训练器
    print_once("创建蒸馏训练器...")
    trainer = create_distillation_trainer(
        model,
        args.distillation_config,
        args.teacher_features_dir,
        device=str(device)
    )

    # 创建优化器和调度器
    num_epochs = configs['training']['training']['num_epochs']
    num_training_steps = len(train_loader) * num_epochs

    optimizer = create_optimizer(model, configs['training'])
    scheduler = create_scheduler(optimizer, configs['training'], num_training_steps)

    # 恢复训练(如果指定)
    start_epoch = 0
    best_mcc = -1.0

    if args.resume:
        print_once(f"从检查点恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_mcc = checkpoint.get('best_mcc', -1.0)

    # 只评估
    if args.eval_only:
        print_once("仅评估模式...")
        val_metrics = evaluate(model, val_loader, device)
        print_once(f"Validation Metrics: {val_metrics}")
        cleanup_distributed()
        return

    # 训练循环
    print_once(f"\n{'='*50}")
    print_once("开始训练")
    print_once(f"{'='*50}\n")

    training_history = []

    for epoch in range(start_epoch, num_epochs):
        # 更新蒸馏调度器
        scheduler_state = trainer.update_schedulers(epoch)
        print_once(f"\nEpoch {epoch}: {scheduler_state}")

        # 训练
        train_metrics = train_epoch(
            model, trainer, train_loader,
            optimizer, scheduler, epoch,
            device, configs['training']
        )

        print_once(f"Train Metrics: {train_metrics}")

        # 验证
        val_metrics = evaluate(model, val_loader, device)
        print_once(f"Val Metrics: {val_metrics}")

        # 记录历史
        history_entry = {
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'scheduler': scheduler_state
        }
        training_history.append(history_entry)

        # 保存检查点
        if is_main_process():
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if is_distributed else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'best_mcc': best_mcc,
                'config': configs
            }

            # 总是保存最新
            torch.save(checkpoint, output_dir / 'latest.pt')

            # 保存最佳
            if val_metrics.get('mcc', -1) > best_mcc:
                best_mcc = val_metrics['mcc']
                torch.save(checkpoint, output_dir / 'best.pt')
                print_once(f"✓ 保存最佳模型 (MCC: {best_mcc:.4f})")

            # 保存历史
            with open(output_dir / 'training_history.json', 'w') as f:
                json.dump(training_history, f, indent=2)

        barrier()

    print_once(f"\n{'='*50}")
    print_once("训练完成!")
    print_once(f"最佳MCC: {best_mcc:.4f}")
    print_once(f"{'='*50}\n")

    cleanup_distributed()


if __name__ == "__main__":
    main()
