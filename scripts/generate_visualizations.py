#!/usr/bin/env python3
"""
生成数据增强和模型性能的可视化图表
"""

import json
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10


def load_augmentation_stats():
    """加载数据增强统计信息"""
    base_dir = Path(__file__).parent.parent / "data/augmented"

    stats = {}

    # 训练集
    with open(base_dir / "statistics.json", 'r') as f:
        stats['train'] = json.load(f)

    # 测试集和验证集
    with open(base_dir / "test_valid_statistics.json", 'r') as f:
        test_valid = json.load(f)
        stats['test'] = test_valid['test']
        stats['valid'] = test_valid['valid']

    return stats


def load_model_results():
    """加载模型结果"""
    results_file = Path(__file__).parent.parent / "results/phase2/phase2_baseline_results.json"

    with open(results_file, 'r') as f:
        return json.load(f)


def plot_augmentation_overview(stats, save_path):
    """绘制数据增强概览"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Data Augmentation Overview', fontsize=16, fontweight='bold')

    # 1. 数据集大小对比
    ax = axes[0, 0]
    splits = ['train', 'valid', 'test']
    original = [stats[s]['dataset_info']['original_molecules'] if 'dataset_info' in stats[s]
                else stats[s]['original_molecules'] for s in splits]
    augmented = [stats[s]['dataset_info']['total_graphs'] if 'dataset_info' in stats[s]
                 else stats[s]['total_graphs'] for s in splits]

    x = np.arange(len(splits))
    width = 0.35

    bars1 = ax.bar(x - width/2, original, width, label='Original', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, augmented, width, label='Augmented', color='coral', alpha=0.8)

    ax.set_xlabel('Dataset Split')
    ax.set_ylabel('Number of Molecules')
    ax.set_title('Dataset Size: Original vs Augmented')
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height):,}',
                   ha='center', va='bottom', fontsize=8)

    # 2. 增强倍数
    ax = axes[0, 1]
    augmentation_factors = [
        augmented[i] / original[i] if original[i] > 0 else 0
        for i in range(len(splits))
    ]

    bars = ax.bar(splits, augmentation_factors, color=['steelblue', 'coral', 'mediumseagreen'], alpha=0.8)
    ax.set_xlabel('Dataset Split')
    ax.set_ylabel('Augmentation Factor (x)')
    ax.set_title('Augmentation Factor by Split')
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5, label='No augmentation')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}x',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 3. 原子数分布
    ax = axes[1, 0]

    for split in splits:
        key = 'dataset_info' if 'dataset_info' in stats['train'] else None
        if key:
            graph_stats = stats[split][key]['graph_stats'] if key in stats[split] else stats[split]['graph_stats']
        else:
            graph_stats = stats[split]['graph_stats']

        avg_atoms = graph_stats['avg_atoms']
        min_atoms = graph_stats['min_atoms']
        max_atoms = graph_stats['max_atoms']

        ax.scatter([split], [avg_atoms], s=100, label=f'{split.capitalize()} (avg)', alpha=0.7)
        ax.plot([split, split], [min_atoms, max_atoms], 'k-', alpha=0.3, linewidth=2)

    ax.set_xlabel('Dataset Split')
    ax.set_ylabel('Number of Atoms')
    ax.set_title('Atom Count Distribution (Range and Average)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 4. 数据总览表
    ax = axes[1, 1]
    ax.axis('tight')
    ax.axis('off')

    table_data = []
    table_data.append(['Metric', 'Train', 'Valid', 'Test'])
    table_data.append(['Original Molecules',
                      f"{stats['train']['dataset_info']['original_molecules'] if 'dataset_info' in stats['train'] else stats['train']['original_molecules']:,}",
                      f"{stats['valid']['original_molecules']:,}",
                      f"{stats['test']['original_molecules']:,}"])
    table_data.append(['Augmented Graphs',
                      f"{stats['train']['dataset_info']['total_graphs'] if 'dataset_info' in stats['train'] else stats['train']['total_graphs']:,}",
                      f"{stats['valid']['total_graphs']:,}",
                      f"{stats['test']['total_graphs']:,}"])
    table_data.append(['Avg Atoms',
                      f"{stats['train']['dataset_info']['graph_stats']['avg_atoms'] if 'dataset_info' in stats['train'] else stats['train']['graph_stats']['avg_atoms']:.1f}",
                      f"{stats['valid']['graph_stats']['avg_atoms']:.1f}",
                      f"{stats['test']['graph_stats']['avg_atoms']:.1f}"])
    table_data.append(['Avg Edges',
                      f"{stats['train']['dataset_info']['graph_stats']['avg_edges'] if 'dataset_info' in stats['train'] else stats['train']['graph_stats']['avg_edges']:.1f}",
                      f"{stats['valid']['graph_stats']['avg_edges']:.1f}",
                      f"{stats['test']['graph_stats']['avg_edges']:.1f}"])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.3, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # 设置表头样式
    for i in range(4):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    ax.set_title('Data Augmentation Summary', pad=20, fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved augmentation overview to {save_path}")
    plt.close()


def plot_model_performance(results, save_path):
    """绘制模型性能对比"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

    models = list(results.keys())

    # 1. RMSE对比
    ax = axes[0, 0]
    train_rmse = [results[m]['train']['rmse'] for m in models]
    valid_rmse = [results[m]['valid']['rmse'] for m in models]
    test_rmse = [results[m]['test']['rmse'] for m in models]

    x = np.arange(len(models))
    width = 0.25

    ax.bar(x - width, train_rmse, width, label='Train', color='steelblue', alpha=0.8)
    ax.bar(x, valid_rmse, width, label='Valid', color='coral', alpha=0.8)
    ax.bar(x + width, test_rmse, width, label='Test', color='mediumseagreen', alpha=0.8)

    ax.set_xlabel('Model')
    ax.set_ylabel('RMSE (Lower is Better)')
    ax.set_title('Root Mean Square Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 2. R² Score对比
    ax = axes[0, 1]
    train_r2 = [results[m]['train']['r2'] for m in models]
    valid_r2 = [results[m]['valid']['r2'] for m in models]
    test_r2 = [results[m]['test']['r2'] for m in models]

    ax.bar(x - width, train_r2, width, label='Train', color='steelblue', alpha=0.8)
    ax.bar(x, valid_r2, width, label='Valid', color='coral', alpha=0.8)
    ax.bar(x + width, test_r2, width, label='Test', color='mediumseagreen', alpha=0.8)

    ax.set_xlabel('Model')
    ax.set_ylabel('R² Score (Higher is Better)')
    ax.set_title('R² Score Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    # 3. 训练时间对比
    ax = axes[1, 0]
    train_times = [results[m].get('training_time', 0) for m in models]

    bars = ax.bar(models, train_times, color=['steelblue', 'coral', 'mediumseagreen'], alpha=0.8)
    ax.set_xlabel('Model')
    ax.set_ylabel('Training Time (seconds)')
    ax.set_title('Training Time Comparison')
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}s',
               ha='center', va='bottom', fontsize=9)

    # 4. 性能总览表
    ax = axes[1, 1]
    ax.axis('tight')
    ax.axis('off')

    table_data = []
    table_data.append(['Model', 'Test RMSE', 'Test R²', 'Train Time (s)'])

    for model in models:
        table_data.append([
            model,
            f"{results[model]['test']['rmse']:.4f}",
            f"{results[model]['test']['r2']:.4f}",
            f"{results[model].get('training_time', 0):.1f}"
        ])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.35, 0.2, 0.2, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # 设置表头样式
    for i in range(4):
        table[(0, i)].set_facecolor('#2196F3')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 高亮最佳性能
    best_rmse_idx = np.argmin([results[m]['test']['rmse'] for m in models]) + 1
    best_r2_idx = np.argmax([results[m]['test']['r2'] for m in models]) + 1

    table[(best_rmse_idx, 1)].set_facecolor('#90EE90')
    table[(best_r2_idx, 2)].set_facecolor('#90EE90')

    ax.set_title('Model Performance Summary', pad=20, fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved model performance comparison to {save_path}")
    plt.close()


def plot_correlation_heatmap(results, save_path):
    """绘制模型性能指标相关性热图"""
    fig, ax = plt.subplots(figsize=(10, 8))

    models = list(results.keys())
    metrics = ['rmse', 'mae', 'r2', 'pearson', 'spearman']

    # 提取测试集指标
    data = []
    for model in models:
        row = [results[model]['test'][m] for m in metrics]
        data.append(row)

    df = pd.DataFrame(data, columns=metrics, index=models)

    # 归一化以便比较（RMSE和MAE取负值，因为越小越好）
    df_normalized = df.copy()
    df_normalized['rmse'] = -df_normalized['rmse']
    df_normalized['mae'] = -df_normalized['mae']

    # 绘制热图
    sns.heatmap(df_normalized, annot=df, fmt='.3f', cmap='RdYlGn',
                center=0, cbar_kws={'label': 'Performance (normalized)'},
                linewidths=1, linecolor='white', ax=ax)

    ax.set_title('Model Performance Heatmap\n(Test Set Metrics)',
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved performance heatmap to {save_path}")
    plt.close()


def main():
    """主函数"""
    print("="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)

    vis_dir = Path(__file__).parent.parent / "visualizations"
    vis_dir.mkdir(exist_ok=True)

    # 1. 数据增强可视化
    print("\n[1/3] Creating data augmentation visualizations...")
    try:
        stats = load_augmentation_stats()
        plot_augmentation_overview(stats, vis_dir / "data_augmentation_overview.png")
    except Exception as e:
        print(f"⚠️  Warning: Could not create augmentation plots: {e}")

    # 2. 模型性能可视化
    print("\n[2/3] Creating model performance visualizations...")
    try:
        results = load_model_results()
        plot_model_performance(results, vis_dir / "model_performance_comparison.png")
    except Exception as e:
        print(f"⚠️  Warning: Could not create model performance plots: {e}")

    # 3. 性能热图
    print("\n[3/3] Creating performance heatmap...")
    try:
        results = load_model_results()
        plot_correlation_heatmap(results, vis_dir / "performance_heatmap.png")
    except Exception as e:
        print(f"⚠️  Warning: Could not create heatmap: {e}")

    print("\n" + "="*80)
    print("✅ VISUALIZATIONS COMPLETED")
    print("="*80)
    print(f"\nGenerated visualizations in: {vis_dir}")
    print("  - data_augmentation_overview.png")
    print("  - model_performance_comparison.png")
    print("  - performance_heatmap.png")


if __name__ == "__main__":
    main()
