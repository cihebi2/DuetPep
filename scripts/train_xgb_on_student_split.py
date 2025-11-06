#!/usr/bin/env python3
"""
在Student数据划分上快速训练XGBoost模型
从SMILES生成分子描述符，训练XGBoost用于集成
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import Descriptors
import joblib
import warnings
warnings.filterwarnings('ignore')

# 路径设置
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "downstream_tasks" / "task1_permeability"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ensemble"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_rdkit_descriptors(smiles):
    """从SMILES提取RDKit 2D描述符"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 提取关键描述符（与Teacher baseline一致）
    desc = {
        'MolWt': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'TPSA': Descriptors.TPSA(mol),
        'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
        'NumHDonors': Descriptors.NumHDonors(mol),
        'NumHAcceptors': Descriptors.NumHAcceptors(mol),
        'NumHeteroatoms': Descriptors.NumHeteroatoms(mol),
        'NumAromaticRings': Descriptors.NumAromaticRings(mol),
        'NumSaturatedRings': Descriptors.NumSaturatedRings(mol),
        'NumAliphaticRings': Descriptors.NumAliphaticRings(mol),
        'BertzCT': Descriptors.BertzCT(mol),
        'Chi0': Descriptors.Chi0(mol),
        'Chi1': Descriptors.Chi1(mol),
        'Chi0n': Descriptors.Chi0n(mol),
        'Chi1n': Descriptors.Chi1n(mol),
        'Chi2n': Descriptors.Chi2n(mol),
        'Chi3n': Descriptors.Chi3n(mol),
        'Chi4n': Descriptors.Chi4n(mol),
        'HallKierAlpha': Descriptors.HallKierAlpha(mol),
        'Kappa1': Descriptors.Kappa1(mol),
        'Kappa2': Descriptors.Kappa2(mol),
        'Kappa3': Descriptors.Kappa3(mol),
        'NumValenceElectrons': Descriptors.NumValenceElectrons(mol),
        'MaxPartialCharge': Descriptors.MaxPartialCharge(mol) if hasattr(Descriptors, 'MaxPartialCharge') else 0.0,
        'MinPartialCharge': Descriptors.MinPartialCharge(mol) if hasattr(Descriptors, 'MinPartialCharge') else 0.0,
        'NumAtoms': mol.GetNumAtoms(),
        'NumBonds': mol.GetNumBonds(),
        'NumRings': Descriptors.RingCount(mol),
        'FractionCSP3': Descriptors.FractionCSP3(mol),
        'MolarRefractivity': Descriptors.MolMR(mol),
    }

    return desc

def process_dataset(csv_path):
    """处理数据集，提取特征"""
    print(f"\n处理: {csv_path.name}")
    df = pd.read_csv(csv_path)
    print(f"  加载 {len(df)} 个样本")

    # 提取描述符
    features_list = []
    valid_indices = []

    for idx, row in df.iterrows():
        smiles = row['SMILES']
        desc = extract_rdkit_descriptors(smiles)

        if desc is not None:
            features_list.append(desc)
            valid_indices.append(idx)

    # 创建特征DataFrame
    features_df = pd.DataFrame(features_list)
    labels = df.loc[valid_indices, 'Permeability'].values

    print(f"  ✓ 成功提取 {len(features_df)} 个样本的特征")
    print(f"  ✓ 特征维度: {features_df.shape}")

    return features_df, labels, df.loc[valid_indices]

def train_xgboost(X_train, y_train, X_valid, y_valid):
    """训练XGBoost模型"""
    print("\n训练XGBoost模型...")

    # XGBoost参数（参考Teacher baseline）
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 200,
        'min_child_weight': 1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'random_state': 42,
        'n_jobs': -1
    }

    # 训练
    model = xgb.XGBRegressor(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False
    )

    # 验证集评估
    y_pred_valid = model.predict(X_valid)
    rmse = np.sqrt(mean_squared_error(y_valid, y_pred_valid))
    r2 = r2_score(y_valid, y_pred_valid)

    print(f"  ✓ 验证集 RMSE: {rmse:.4f}")
    print(f"  ✓ 验证集 R²: {r2:.4f}")

    return model

def main():
    print("="*70)
    print("在Student数据划分上训练XGBoost")
    print("="*70)

    # 1. 加载并提取特征
    print("\n[1/4] 提取分子描述符...")
    X_train, y_train, df_train = process_dataset(DATA_DIR / "train.csv")
    X_valid, y_valid, df_valid = process_dataset(DATA_DIR / "valid.csv")
    X_test, y_test, df_test = process_dataset(DATA_DIR / "test.csv")

    # 2. 特征标准化
    print("\n[2/4] 标准化特征...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    X_test_scaled = scaler.transform(X_test)

    print(f"  ✓ 训练集: {X_train_scaled.shape}")
    print(f"  ✓ 验证集: {X_valid_scaled.shape}")
    print(f"  ✓ 测试集: {X_test_scaled.shape}")

    # 3. 训练XGBoost
    print("\n[3/4] 训练XGBoost...")
    model = train_xgboost(X_train_scaled, y_train, X_valid_scaled, y_valid)

    # 4. 测试集评估
    print("\n[4/4] 测试集评估...")
    y_pred_test = model.predict(X_test_scaled)

    from sklearn.metrics import mean_absolute_error
    from scipy.stats import spearmanr, pearsonr

    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    spearman = spearmanr(y_test, y_pred_test)[0]
    pearson = pearsonr(y_test, y_pred_test)[0]

    print(f"\n{'='*70}")
    print(f"XGBoost测试集性能")
    print(f"{'='*70}")
    print(f"RMSE:     {rmse:.4f}")
    print(f"MAE:      {mae:.4f}")
    print(f"R²:       {r2:.4f}")
    print(f"Spearman: {spearman:.4f}")
    print(f"Pearson:  {pearson:.4f}")

    # 5. 保存模型和预测
    print(f"\n保存结果...")

    # 保存模型
    model_path = OUTPUT_DIR / "xgboost_student_split.pkl"
    joblib.dump(model, model_path)
    print(f"  ✓ 模型已保存: {model_path}")

    # 保存scaler
    scaler_path = OUTPUT_DIR / "scaler_student_split.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"  ✓ Scaler已保存: {scaler_path}")

    # 保存预测
    pred_path = OUTPUT_DIR / "xgb_test_predictions.npy"
    np.save(pred_path, y_pred_test)
    print(f"  ✓ 测试预测已保存: {pred_path}")

    label_path = OUTPUT_DIR / "xgb_test_labels.npy"
    np.save(label_path, y_test)
    print(f"  ✓ 测试标签已保存: {label_path}")

    # 保存详细CSV
    csv_path = OUTPUT_DIR / "xgb_test_predictions_detailed.csv"
    results_df = pd.DataFrame({
        'SMILES': df_test['SMILES'].values,
        'true_permeability': y_test,
        'xgb_pred': y_pred_test,
        'residual': y_test - y_pred_test
    })
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ 详细结果CSV已保存: {csv_path}")

    # 保存指标
    metrics_path = OUTPUT_DIR / "xgb_metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write(f"XGBoost测试集性能 (Student数据划分)\n")
        f.write(f"="*50 + "\n")
        f.write(f"RMSE:     {rmse:.4f}\n")
        f.write(f"MAE:      {mae:.4f}\n")
        f.write(f"R²:       {r2:.4f}\n")
        f.write(f"Spearman: {spearman:.4f}\n")
        f.write(f"Pearson:  {pearson:.4f}\n")
    print(f"  ✓ 指标已保存: {metrics_path}")

    print(f"\n{'='*70}")
    print(f"✅ 完成！XGBoost模型已训练并保存")
    print(f"{'='*70}")

    return rmse

if __name__ == "__main__":
    main()
