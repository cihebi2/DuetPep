#!/usr/bin/env python3
"""
XGBoost集成预测生成
加载5个不同seed的XGBoost模型，生成测试集预测并取平均
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# 项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 数据路径
MODELS_DIR = PROJECT_ROOT / "teacher" / "base" / "artifacts" / "models"
CACHE_DIR = PROJECT_ROOT / "teacher" / "base" / "cache"
DATA_DIR = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ensemble"

# XGBoost模型seeds
SEEDS = [42, 202, 404, 777, 1314]

def load_xgboost_models():
    """加载所有XGBoost模型"""
    models = {}
    for seed in SEEDS:
        model_path = MODELS_DIR / f"xgboost_ncaa_cpp_seed{seed}.pkl"
        print(f"加载模型: {model_path.name}")

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        models[seed] = model
        print(f"  ✓ Seed {seed} 加载成功")

    return models

def load_test_features():
    """加载测试集特征"""
    features_path = CACHE_DIR / "ncaa_cpp_test_features_scaled.parquet"
    print(f"\n加载测试特征: {features_path.name}")

    df = pd.read_parquet(features_path)

    # 移除最后一列(Permeability标签)，只保留前30个特征
    if 'Permeability' in df.columns:
        print(f"  ✓ 移除标签列: Permeability")
        feature_cols = [col for col in df.columns if col != 'Permeability']
        df = df[feature_cols]

    print(f"  ✓ 特征维度: {df.shape}")
    print(f"  ✓ 特征列数: {len(df.columns)}")
    print(f"  ✓ 特征列: {list(df.columns[:5])}...{list(df.columns[-2:])}")

    return df.values

def load_test_labels():
    """
    加载测试集标签
    注意：XGBoost特征来自teacher/data/splits/ncaa_cpp_test.csv
          但为了与Transformer集成，需要同时加载两个CSV
    """
    # 加载Teacher CSV（与parquet特征对齐）
    teacher_csv_path = PROJECT_ROOT / "teacher" / "data" / "splits" / "ncaa_cpp_test.csv"
    print(f"\n加载Teacher测试标签: {teacher_csv_path.name}")
    df_teacher = pd.read_csv(teacher_csv_path)

    # 加载Student CSV（用于Transformer，需要对齐）
    student_csv_path = DATA_DIR / "test.csv"
    print(f"加载Student测试标签: {student_csv_path.name}")
    df_student = pd.read_csv(student_csv_path)

    # 使用Teacher CSV的标签（与XGBoost特征对齐）
    labels_teacher = df_teacher['Permeability'].values

    print(f"\n  ✓ Teacher标签数量: {len(labels_teacher)}")
    print(f"  ✓ Teacher标签范围: [{labels_teacher.min():.4f}, {labels_teacher.max():.4f}]")
    print(f"  ✓ Teacher标签均值: {labels_teacher.mean():.4f}")

    print(f"\n  ✓ Student标签数量: {len(df_student)}")

    return labels_teacher, df_teacher, df_student

def generate_predictions(models, X_test):
    """生成预测"""
    print(f"\n生成XGBoost预测...")

    all_predictions = []

    for seed in SEEDS:
        model = models[seed]
        preds = model.predict(X_test)
        all_predictions.append(preds)

        print(f"  Seed {seed}: 预测范围 [{preds.min():.4f}, {preds.max():.4f}], "
              f"均值 {preds.mean():.4f}")

    # 转换为数组并取平均
    all_predictions = np.array(all_predictions)  # [5, 1101]
    avg_predictions = all_predictions.mean(axis=0)  # [1101]
    std_predictions = all_predictions.std(axis=0)   # [1101]

    print(f"\n集成预测统计:")
    print(f"  ✓ 平均预测范围: [{avg_predictions.min():.4f}, {avg_predictions.max():.4f}]")
    print(f"  ✓ 平均预测均值: {avg_predictions.mean():.4f}")
    print(f"  ✓ 预测标准差均值: {std_predictions.mean():.4f}")
    print(f"  ✓ 预测标准差范围: [{std_predictions.min():.4f}, {std_predictions.max():.4f}]")

    return avg_predictions, all_predictions

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from scipy.stats import spearmanr, pearsonr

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

def align_predictions_to_student(avg_predictions, all_predictions, df_teacher, df_student):
    """
    将XGBoost预测从Teacher CSV顺序重排到Student CSV顺序
    通过SMILES匹配进行对齐
    """
    print(f"\n对齐预测到Student CSV顺序...")

    # 创建Teacher SMILES到预测的映射
    teacher_smiles = df_teacher['SMILES'].values
    pred_map = {smiles: (avg_predictions[i], all_predictions[:, i])
                for i, smiles in enumerate(teacher_smiles)}

    # 按Student CSV顺序重排
    student_smiles = df_student['SMILES'].values
    aligned_avg_preds = []
    aligned_all_preds = []

    missing_count = 0
    for smiles in student_smiles:
        if smiles in pred_map:
            avg_pred, all_pred = pred_map[smiles]
            aligned_avg_preds.append(avg_pred)
            aligned_all_preds.append(all_pred)
        else:
            print(f"  ⚠️  Student CSV中的SMILES在Teacher中找不到: {smiles[:50]}...")
            missing_count += 1
            # 使用nan占位
            aligned_avg_preds.append(np.nan)
            aligned_all_preds.append([np.nan] * len(SEEDS))

    aligned_avg_preds = np.array(aligned_avg_preds)
    aligned_all_preds = np.array(aligned_all_preds).T  # [5, N]

    if missing_count > 0:
        print(f"  ⚠️  {missing_count} 个样本未能匹配")
    else:
        print(f"  ✓ 所有 {len(student_smiles)} 个样本成功对齐")

    return aligned_avg_preds, aligned_all_preds


def save_predictions(avg_predictions, all_predictions, y_true, df_teacher,
                    aligned_avg_preds, aligned_all_preds, df_student):
    """保存预测结果（Teacher顺序和Student顺序都保存）"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # === 保存Teacher CSV顺序（用于XGBoost单独评估）===
    # 保存平均预测
    avg_pred_path = OUTPUT_DIR / "xgb_test_predictions_teacher_order.npy"
    np.save(avg_pred_path, avg_predictions)
    print(f"\n✓ 平均预测（Teacher顺序）已保存: {avg_pred_path}")

    # 保存所有模型预测
    all_pred_path = OUTPUT_DIR / "xgb_test_predictions_all_seeds_teacher_order.npy"
    np.save(all_pred_path, all_predictions)
    print(f"✓ 所有模型预测（Teacher顺序）已保存: {all_pred_path}")

    # 保存标签
    labels_path = OUTPUT_DIR / "xgb_test_labels_teacher_order.npy"
    np.save(labels_path, y_true)
    print(f"✓ 测试标签（Teacher顺序）已保存: {labels_path}")

    # === 保存Student CSV顺序（用于集成）===
    aligned_avg_path = OUTPUT_DIR / "xgb_test_predictions.npy"
    np.save(aligned_avg_path, aligned_avg_preds)
    print(f"\n✓ 平均预测（Student顺序，用于集成）已保存: {aligned_avg_path}")

    aligned_all_path = OUTPUT_DIR / "xgb_test_predictions_all_seeds.npy"
    np.save(aligned_all_path, aligned_all_preds)
    print(f"✓ 所有模型预测（Student顺序）已保存: {aligned_all_path}")

    student_labels_path = OUTPUT_DIR / "xgb_test_labels.npy"
    np.save(student_labels_path, df_student['Permeability'].values)
    print(f"✓ 测试标签（Student顺序）已保存: {student_labels_path}")

    # 保存详细CSV（Teacher顺序）
    csv_path = OUTPUT_DIR / "xgb_test_predictions_teacher_order_detailed.csv"
    results_df = pd.DataFrame({
        'SMILES': df_teacher['SMILES'].values,
        'true_permeability': y_true,
        'xgb_pred': avg_predictions,
        'xgb_std': all_predictions.std(axis=0)
    })
    results_df.to_csv(csv_path, index=False)
    print(f"\n✓ 详细结果CSV（Teacher顺序）已保存: {csv_path}")

    # 保存详细CSV（Student顺序）
    csv_path_student = OUTPUT_DIR / "xgb_test_predictions_detailed.csv"
    results_df_student = pd.DataFrame({
        'SMILES': df_student['SMILES'].values,
        'true_permeability': df_student['Permeability'].values,
        'xgb_pred': aligned_avg_preds,
        'xgb_std': aligned_all_preds.std(axis=0)
    })
    results_df_student.to_csv(csv_path_student, index=False)
    print(f"✓ 详细结果CSV（Student顺序）已保存: {csv_path_student}")

def main():
    print("="*70)
    print("XGBoost集成预测生成")
    print("="*70)

    # 1. 加载模型
    print("\n[1/5] 加载XGBoost模型...")
    models = load_xgboost_models()

    # 2. 加载数据
    print("\n[2/5] 加载测试数据...")
    X_test = load_test_features()
    y_true_teacher, df_teacher, df_student = load_test_labels()

    # 验证数据对齐
    if len(X_test) != len(y_true_teacher):
        print(f"\n⚠️  警告: 特征数量({len(X_test)}) != Teacher标签数量({len(y_true_teacher)})")
    else:
        print(f"\n✓ 数据对齐检查通过: {len(X_test)} 样本")

    # 3. 生成预测
    print("\n[3/5] 生成预测...")
    avg_predictions, all_predictions = generate_predictions(models, X_test)

    # 4. 对齐到Student CSV顺序
    print("\n[4/5] 对齐预测到Student CSV顺序...")
    aligned_avg_preds, aligned_all_preds = align_predictions_to_student(
        avg_predictions, all_predictions, df_teacher, df_student
    )

    # 5. 计算指标（使用Teacher顺序）
    print("\n[5/5] 计算评估指标...")
    metrics = calculate_metrics(y_true_teacher, avg_predictions)

    print(f"\n{'='*70}")
    print(f"XGBoost集成性能 (测试集 - Teacher CSV顺序)")
    print(f"{'='*70}")
    print(f"RMSE:     {metrics['rmse']:.4f}")
    print(f"MAE:      {metrics['mae']:.4f}")
    print(f"R²:       {metrics['r2']:.4f}")
    print(f"Spearman: {metrics['spearman']:.4f}")
    print(f"Pearson:  {metrics['pearson']:.4f}")

    # 与单模型对比
    print(f"\n单模型性能对比:")
    for seed in SEEDS:
        seed_preds = all_predictions[SEEDS.index(seed)]
        seed_rmse = np.sqrt(mean_squared_error(y_true_teacher, seed_preds))
        print(f"  Seed {seed}: RMSE {seed_rmse:.4f}")

    improvement = all_predictions.mean(axis=0)
    single_best_rmse = min([np.sqrt(mean_squared_error(y_true_teacher, all_predictions[i]))
                            for i in range(len(SEEDS))])
    print(f"\n集成 vs 最佳单模型: {metrics['rmse']:.4f} vs {single_best_rmse:.4f} "
          f"({'提升' if metrics['rmse'] < single_best_rmse else '下降'} "
          f"{abs((metrics['rmse'] - single_best_rmse) / single_best_rmse * 100):.2f}%)")

    # 6. 保存结果
    save_predictions(avg_predictions, all_predictions, y_true_teacher, df_teacher,
                    aligned_avg_preds, aligned_all_preds, df_student)

    # 保存指标
    metrics_path = OUTPUT_DIR / "xgb_metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write(f"XGBoost集成性能 (测试集)\n")
        f.write(f"="*50 + "\n")
        f.write(f"RMSE:     {metrics['rmse']:.4f}\n")
        f.write(f"MAE:      {metrics['mae']:.4f}\n")
        f.write(f"R²:       {metrics['r2']:.4f}\n")
        f.write(f"Spearman: {metrics['spearman']:.4f}\n")
        f.write(f"Pearson:  {metrics['pearson']:.4f}\n")
    print(f"\n✓ 指标已保存: {metrics_path}")

    print(f"\n{'='*70}")
    print(f"✅ XGBoost预测生成完成!")
    print(f"{'='*70}")

    return metrics

if __name__ == "__main__":
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from scipy.stats import spearmanr, pearsonr

    main()
