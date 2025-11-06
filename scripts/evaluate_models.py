#!/usr/bin/env python3
"""
评估已训练的下游任务模型
"""

import os
import sys
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from downstream_models import create_downstream_model
from train_task1_permeability import PermeabilityDataset, evaluate as evaluate_regression
from train_task2_shape import ShapeDataset, evaluate as evaluate_classification
from train_task3_affinity import AffinityDataset


def evaluate_model(result_dir):
    """评估单个模型"""
    result_dir = Path(result_dir)

    # 加载配置
    with open(result_dir / "config.json") as f:
        config = json.load(f)

    task_name = result_dir.name.split('_')[0]  # task1, task2, task3
    strategy = result_dir.name.split('_')[1]  # freeze, finetune

    print(f"\n{'='*80}")
    print(f"评估: {task_name.upper()} ({strategy}策略)")
    print(f"结果目录: {result_dir}")
    print(f"{'='*80}")

    # 加载训练历史
    history_path = result_dir / "training_history.csv"
    if not history_path.exists():
        print(f"⚠ 训练未完成（缺少training_history.csv），跳过")
        return None

    history_df = pd.read_csv(history_path)
    print(f"\n训练epochs: {len(history_df)}")

    # 找到最佳epoch
    if task_name == 'task2':
        best_epoch_idx = history_df['valid_f1'].idxmax()
        best_metric_name = 'F1'
        best_metric_value = history_df.loc[best_epoch_idx, 'valid_f1']
    else:
        best_epoch_idx = history_df['valid_rmse'].idxmin()
        best_metric_name = 'RMSE'
        best_metric_value = history_df.loc[best_epoch_idx, 'valid_rmse']

    best_epoch = best_epoch_idx + 1
    print(f"最佳Epoch: {best_epoch} (Valid {best_metric_name}: {best_metric_value:.4f})")

    # 加载最佳模型
    checkpoint_path = result_dir / "best_model.pt"
    if not checkpoint_path.exists():
        print(f"⚠ 未找到best_model.pt，跳过测试评估")
        return None

    try:
        checkpoint = torch.load(checkpoint_path, weights_only=False)
    except Exception as e:
        print(f"⚠ 加载模型失败: {e}")
        return None

    # 创建数据集和加载器
    device = torch.device(f"cuda:{config['gpu']}" if torch.cuda.is_available() else 'cpu')
    vocab_path = PROJECT_ROOT / "data" / "vocab_ncaa.json"

    if task_name == 'task1':
        data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
        test_dataset = PermeabilityDataset(data_dir / "test.csv", vocab_path)
        task_type = 'regression'
        num_classes = None
        evaluate_fn = evaluate_regression
    elif task_name == 'task2':
        data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task2_shape"
        test_dataset = ShapeDataset(data_dir / "test.csv", vocab_path)
        task_type = 'classification'
        num_classes = 2
        evaluate_fn = evaluate_classification
    elif task_name == 'task3':
        data_dir = PROJECT_ROOT / "data" / "downstream_tasks" / "task3_affinity"
        test_dataset = AffinityDataset(data_dir / "test.csv", vocab_path)
        task_type = 'regression'
        num_classes = None
        evaluate_fn = evaluate_regression

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )

    # 重建模型
    freeze_encoder = (strategy == 'freeze')
    encoder_checkpoint = PROJECT_ROOT / config['checkpoint']

    model = create_downstream_model(
        checkpoint_path=encoder_checkpoint,
        task_type=task_type,
        num_classes=num_classes,
        freeze_encoder=freeze_encoder,
        dropout=config['dropout']
    )

    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    # 在测试集上评估
    print(f"\n在测试集上评估 ({len(test_dataset)} 样本)...")
    test_metrics = evaluate_fn(model, test_loader, device, freeze_encoder)

    # 打印结果
    print(f"\n{'='*40}")
    print(f"测试集结果:")
    print(f"{'='*40}")
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {metric}: {value:.4f}")

    # 保存结果
    final_results = {
        'task': task_name,
        'strategy': strategy,
        'best_epoch': best_epoch,
        f'best_valid_{best_metric_name.lower()}': float(best_metric_value),
        'test_metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else v
                        for k, v in test_metrics.items()},
        'config': config
    }

    with open(result_dir / "test_results.json", 'w') as f:
        json.dump(final_results, f, indent=2, default=str)

    print(f"\n✓ 测试结果已保存: {result_dir / 'test_results.json'}")

    return final_results


def main():
    parser = argparse.ArgumentParser(description="评估已训练的模型")
    parser.add_argument('--result_dir', type=str, help='结果目录路径')
    parser.add_argument('--all', action='store_true', help='评估所有最新的模型')
    args = parser.parse_args()

    if args.all:
        # 找到所有最新的结果目录
        results_root = PROJECT_ROOT / "results"

        # 找到每个任务+策略组合的最新目录
        task_strategy_dirs = {}
        for dir_path in results_root.glob("task*_*_*"):
            if dir_path.is_dir():
                parts = dir_path.name.split('_')
                if len(parts) >= 3:
                    task = parts[0]  # task1, task2, task3
                    strategy = parts[1]  # freeze, finetune
                    key = f"{task}_{strategy}"

                    # 保留最新的
                    if key not in task_strategy_dirs or dir_path.stat().st_mtime > task_strategy_dirs[key].stat().st_mtime:
                        task_strategy_dirs[key] = dir_path

        print(f"\n找到 {len(task_strategy_dirs)} 个模型待评估")

        # 按task和strategy排序
        sorted_keys = sorted(task_strategy_dirs.keys())

        all_results = []
        for key in sorted_keys:
            dir_path = task_strategy_dirs[key]
            result = evaluate_model(dir_path)
            if result:
                all_results.append(result)

        # 保存汇总
        summary_path = results_root / "evaluation_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)

        print(f"\n\n{'='*80}")
        print(f"评估汇总已保存: {summary_path}")
        print(f"{'='*80}")

    elif args.result_dir:
        evaluate_model(args.result_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
