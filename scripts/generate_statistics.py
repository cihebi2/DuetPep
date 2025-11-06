#!/usr/bin/env python3
"""
生成Phase 3的完整统计报告
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime


def load_all_statistics():
    """加载所有统计数据"""
    base_dir = Path(__file__).parent.parent

    stats = {}

    # 数据增强统计
    aug_dir = base_dir / "data/augmented"

    with open(aug_dir / "statistics.json") as f:
        stats['train_augmentation'] = json.load(f)

    with open(aug_dir / "test_valid_statistics.json") as f:
        test_valid = json.load(f)
        stats['test_augmentation'] = test_valid['test']
        stats['valid_augmentation'] = test_valid['valid']

    # 模型性能统计
    results_file = base_dir / "results/phase2/phase2_baseline_results.json"
    if results_file.exists():
        with open(results_file) as f:
            stats['model_results'] = json.load(f)
    else:
        stats['model_results'] = {}

    return stats


def print_section_header(title):
    """打印章节标题"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def print_subsection_header(title):
    """打印小节标题"""
    print(f"\n{title}")
    print("-"*80)


def print_data_augmentation_stats(stats):
    """打印数据增强统计"""
    print_section_header("DATA AUGMENTATION STATISTICS")

    splits = ['train', 'valid', 'test']

    for split in splits:
        print_subsection_header(f"{split.upper()} SET")

        if split == 'train':
            aug_stats = stats['train_augmentation']
            original = aug_stats['dataset_info']['original_molecules']
            variants = aug_stats['dataset_info']['total_smiles_variants']
            graphs = aug_stats['dataset_info']['total_graphs']
            avg_atoms = aug_stats['graph_stats']['avg_atoms']
            avg_edges = aug_stats['graph_stats']['avg_edges']
            min_atoms = aug_stats['graph_stats']['min_atoms']
            max_atoms = aug_stats['graph_stats']['max_atoms']
        else:
            aug_stats = stats[f'{split}_augmentation']
            original = aug_stats['original_molecules']
            variants = aug_stats['total_smiles_variants']
            graphs = aug_stats['total_graphs']
            avg_atoms = aug_stats['graph_stats']['avg_atoms']
            avg_edges = aug_stats['graph_stats']['avg_edges']
            min_atoms = aug_stats['graph_stats']['min_atoms']
            max_atoms = aug_stats['graph_stats']['max_atoms']

        augmentation_factor = variants / original if original > 0 else 0

        print(f"  Original molecules:       {original:,}")
        print(f"  SMILES variants:          {variants:,}")
        print(f"  Total graphs generated:   {graphs:,}")
        print(f"  Augmentation factor:      {augmentation_factor:.1f}x")
        print(f"\n  Graph Statistics:")
        print(f"    Average atoms per graph:  {avg_atoms:.1f}")
        print(f"    Average edges per graph:  {avg_edges:.1f}")
        print(f"    Atom count range:         {min_atoms} - {max_atoms}")

    # 总览
    print_subsection_header("OVERALL SUMMARY")

    total_original = sum([
        stats['train_augmentation']['dataset_info']['original_molecules'],
        stats['valid_augmentation']['original_molecules'],
        stats['test_augmentation']['original_molecules']
    ])

    total_graphs = sum([
        stats['train_augmentation']['dataset_info']['total_graphs'],
        stats['valid_augmentation']['total_graphs'],
        stats['test_augmentation']['total_graphs']
    ])

    print(f"  Total original molecules:  {total_original:,}")
    print(f"  Total augmented graphs:    {total_graphs:,}")
    print(f"  Overall augmentation:      {total_graphs / total_original:.1f}x")
    print(f"  Total storage required:    ~{total_graphs * 15 / 1024:.1f} MB")


def print_model_performance_stats(stats):
    """打印模型性能统计"""
    print_section_header("MODEL PERFORMANCE STATISTICS")

    if not stats['model_results']:
        print("  No model results available yet.")
        return

    results = stats['model_results']
    models = list(results.keys())

    # 对每个模型打印详细信息
    for model in models:
        print_subsection_header(model.upper())

        res = results[model]

        print(f"  Training Set:")
        print(f"    RMSE:     {res['train']['rmse']:.4f}")
        print(f"    MAE:      {res['train']['mae']:.4f}")
        print(f"    R²:       {res['train']['r2']:.4f}")
        print(f"    Pearson:  {res['train']['pearson']:.4f}")
        print(f"    Spearman: {res['train']['spearman']:.4f}")

        print(f"\n  Validation Set:")
        print(f"    RMSE:     {res['valid']['rmse']:.4f}")
        print(f"    MAE:      {res['valid']['mae']:.4f}")
        print(f"    R²:       {res['valid']['r2']:.4f}")
        print(f"    Pearson:  {res['valid']['pearson']:.4f}")
        print(f"    Spearman: {res['valid']['spearman']:.4f}")

        print(f"\n  Test Set:")
        print(f"    RMSE:     {res['test']['rmse']:.4f}")
        print(f"    MAE:      {res['test']['mae']:.4f}")
        print(f"    R²:       {res['test']['r2']:.4f}")
        print(f"    Pearson:  {res['test']['pearson']:.4f}")
        print(f"    Spearman: {res['test']['spearman']:.4f}")

        print(f"\n  Training Time: {res.get('training_time', 0):.2f} seconds")

        if 'cv_mean' in res and res['cv_mean'] is not None:
            print(f"  CV RMSE: {res['cv_mean']:.4f} ± {res.get('cv_std', 0):.4f}")

    # 最佳模型总结
    print_subsection_header("BEST MODEL SUMMARY")

    test_rmse = {m: results[m]['test']['rmse'] for m in models}
    test_r2 = {m: results[m]['test']['r2'] for m in models}

    best_rmse_model = min(test_rmse, key=test_rmse.get)
    best_r2_model = max(test_r2, key=test_r2.get)

    print(f"  Best RMSE (Test):  {best_rmse_model} ({test_rmse[best_rmse_model]:.4f})")
    print(f"  Best R² (Test):    {best_r2_model} ({test_r2[best_r2_model]:.4f})")

    # 性能对比表
    print_subsection_header("PERFORMANCE COMPARISON TABLE")

    print(f"  {'Model':<20} {'Test RMSE':<12} {'Test R²':<12} {'Train Time':<15}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*15}")

    for model in models:
        res = results[model]
        print(f"  {model:<20} {res['test']['rmse']:<12.4f} {res['test']['r2']:<12.4f} {res.get('training_time', 0):<15.2f}")


def print_file_sizes():
    """打印生成文件大小"""
    print_section_header("GENERATED FILES")

    base_dir = Path(__file__).parent.parent

    # 数据文件
    print_subsection_header("DATA FILES")

    data_dir = base_dir / "data/augmented"
    if data_dir.exists():
        for file in sorted(data_dir.glob("*.pkl")):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"  {file.name:<35} {size_mb:>10.2f} MB")

        for file in sorted(data_dir.glob("*.json")):
            size_kb = file.stat().st_size / 1024
            print(f"  {file.name:<35} {size_kb:>10.2f} KB")

        for file in sorted(data_dir.glob("*.csv")):
            size_kb = file.stat().st_size / 1024
            print(f"  {file.name:<35} {size_kb:>10.2f} KB")

    # 可视化文件
    print_subsection_header("VISUALIZATION FILES")

    vis_dir = base_dir / "visualizations"
    if vis_dir.exists():
        for file in sorted(vis_dir.glob("*.png")):
            size_kb = file.stat().st_size / 1024
            print(f"  {file.name:<35} {size_kb:>10.2f} KB")


def print_validation_checklist():
    """打印验证清单"""
    print_section_header("VALIDATION CHECKLIST")

    base_dir = Path(__file__).parent.parent

    checklist = [
        ("Test data processing complete", (base_dir / "data/augmented/test_graphs.pkl").exists()),
        ("Validation data processing complete", (base_dir / "data/augmented/valid_graphs.pkl").exists()),
        ("Augmentation statistics generated", (base_dir / "data/augmented/statistics.json").exists()),
        ("Model performance visualizations", (base_dir / "visualizations/model_performance_comparison.png").exists()),
        ("Performance heatmap", (base_dir / "visualizations/performance_heatmap.png").exists()),
    ]

    for item, status in checklist:
        status_str = "✅ PASS" if status else "❌ FAIL"
        print(f"  {status_str:<12} {item}")


def main():
    """主函数"""
    print("="*80)
    print("  PHASE 3 STATISTICS REPORT")
    print("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*80)

    try:
        # 加载所有统计数据
        stats = load_all_statistics()

        # 打印各部分统计
        print_data_augmentation_stats(stats)
        print_model_performance_stats(stats)
        print_file_sizes()
        print_validation_checklist()

        # 结尾
        print_section_header("REPORT COMPLETE")
        print(f"\nReport generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("All statistics have been successfully compiled.")

    except Exception as e:
        print(f"\n❌ Error generating report: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
