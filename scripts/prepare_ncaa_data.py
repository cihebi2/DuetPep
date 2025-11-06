"""
准备ncAA肽链数据集
从nc-CPP和further_training数据中提取SMILES，验证并划分train/valid/test
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List
import json


def load_and_validate_smiles(
    nc_cpp_path: str,
    further_training_paths: List[str]
) -> pd.DataFrame:
    """
    加载并验证所有SMILES数据

    Args:
        nc_cpp_path: nc-CPP.csv路径
        further_training_paths: further_training数据路径列表

    Returns:
        df: 包含所有SMILES的DataFrame
    """
    print("=" * 80)
    print("加载ncAA数据")
    print("=" * 80)

    all_smiles = []
    all_sources = []

    # 1. 加载nc-CPP数据
    print(f"\n1. 加载nc-CPP数据: {nc_cpp_path}")
    try:
        df_nc_cpp = pd.read_csv(nc_cpp_path, low_memory=False)
        if 'SMILES' in df_nc_cpp.columns:
            nc_cpp_smiles = df_nc_cpp['SMILES'].dropna()
            all_smiles.extend(nc_cpp_smiles.tolist())
            all_sources.extend(['nc-CPP'] * len(nc_cpp_smiles))
            print(f"   ✓ 成功加载 {len(nc_cpp_smiles)} 条")
        else:
            print("   ✗ 未找到SMILES列")
    except Exception as e:
        print(f"   ✗ 错误: {e}")

    # 2. 加载further_training数据
    print(f"\n2. 加载further_training数据:")
    for ft_path in further_training_paths:
        try:
            df_ft = pd.read_csv(ft_path)
            smiles_col = 'smiles' if 'smiles' in df_ft.columns else 'SMILES'
            if smiles_col in df_ft.columns:
                ft_smiles = df_ft[smiles_col].dropna()
                all_smiles.extend(ft_smiles.tolist())
                all_sources.extend([Path(ft_path).stem] * len(ft_smiles))
                print(f"   ✓ {Path(ft_path).name}: {len(ft_smiles)} 条")
        except Exception as e:
            print(f"   ✗ {Path(ft_path).name}: {e}")

    # 3. 创建DataFrame
    df = pd.DataFrame({
        'smiles': all_smiles,
        'source': all_sources
    })

    print(f"\n总计: {len(df)} 条SMILES")

    # 4. 基本验证
    print("\n3. 数据验证:")

    # 检查空值
    null_count = df['smiles'].isnull().sum()
    print(f"   - 空值: {null_count} 条")

    # 检查长度
    df['length'] = df['smiles'].str.len()
    print(f"   - 长度范围: {df['length'].min():.0f} - {df['length'].max():.0f}")
    print(f"   - 平均长度: {df['length'].mean():.1f}")
    print(f"   - 中位数长度: {df['length'].median():.0f}")

    # 删除异常值（长度<50或>5000）
    original_len = len(df)
    df = df[(df['length'] >= 50) & (df['length'] <= 5000)]
    removed = original_len - len(df)
    if removed > 0:
        print(f"   - 移除异常样本: {removed} 条 (长度<50或>5000)")

    print(f"\n最终有效数据: {len(df)} 条")

    return df


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    划分数据集为train/valid/test

    Args:
        df: 包含所有数据的DataFrame
        train_ratio: 训练集比例
        valid_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子

    Returns:
        train_df, valid_df, test_df: 划分后的三个数据集
    """
    print("\n" + "=" * 80)
    print("划分数据集")
    print("=" * 80)

    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, \
        "比例之和必须为1"

    # 设置随机种子
    np.random.seed(random_seed)

    # 随机打乱
    df_shuffled = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    # 计算分割点
    n = len(df_shuffled)
    train_end = int(n * train_ratio)
    valid_end = train_end + int(n * valid_ratio)

    # 分割
    train_df = df_shuffled.iloc[:train_end].copy()
    valid_df = df_shuffled.iloc[train_end:valid_end].copy()
    test_df = df_shuffled.iloc[valid_end:].copy()

    print(f"总数据量: {n}")
    print(f"  - 训练集: {len(train_df)} ({len(train_df)/n*100:.1f}%)")
    print(f"  - 验证集: {len(valid_df)} ({len(valid_df)/n*100:.1f}%)")
    print(f"  - 测试集: {len(test_df)} ({len(test_df)/n*100:.1f}%)")

    return train_df, valid_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str
):
    """
    保存划分后的数据集

    Args:
        train_df: 训练集
        valid_df: 验证集
        test_df: 测试集
        output_dir: 输出目录
    """
    print("\n" + "=" * 80)
    print("保存数据集")
    print("=" * 80)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 只保存smiles列
    train_df[['smiles']].to_csv(output_path / 'train.csv', index=False)
    valid_df[['smiles']].to_csv(output_path / 'valid.csv', index=False)
    test_df[['smiles']].to_csv(output_path / 'test.csv', index=False)

    print(f"✓ 训练集: {output_path / 'train.csv'} ({len(train_df)} 条)")
    print(f"✓ 验证集: {output_path / 'valid.csv'} ({len(valid_df)} 条)")
    print(f"✓ 测试集: {output_path / 'test.csv'} ({len(test_df)} 条)")

    # 保存统计信息
    statistics = {
        "total_samples": len(train_df) + len(valid_df) + len(test_df),
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df),
        "train_ratio": len(train_df) / (len(train_df) + len(valid_df) + len(test_df)),
        "valid_ratio": len(valid_df) / (len(train_df) + len(valid_df) + len(test_df)),
        "test_ratio": len(test_df) / (len(train_df) + len(valid_df) + len(test_df)),
        "length_stats": {
            "train_mean": float(train_df['length'].mean()),
            "valid_mean": float(valid_df['length'].mean()),
            "test_mean": float(test_df['length'].mean()),
        },
        "source_distribution": {
            "train": train_df['source'].value_counts().to_dict(),
            "valid": valid_df['source'].value_counts().to_dict(),
            "test": test_df['source'].value_counts().to_dict(),
        }
    }

    with open(output_path / 'statistics.json', 'w', encoding='utf-8') as f:
        json.dump(statistics, f, indent=2, ensure_ascii=False)

    print(f"✓ 统计信息: {output_path / 'statistics.json'}")

    # 打印来源分布
    print("\n数据来源分布:")
    print("  训练集:")
    for source, count in statistics['source_distribution']['train'].items():
        print(f"    - {source}: {count} 条")
    print("  验证集:")
    for source, count in statistics['source_distribution']['valid'].items():
        print(f"    - {source}: {count} 条")
    print("  测试集:")
    for source, count in statistics['source_distribution']['test'].items():
        print(f"    - {source}: {count} 条")


def main():
    """主函数"""
    # 设置路径
    base_path = Path("/root/private_data/aa_peptide/student")

    nc_cpp_path = base_path / "data/eval/nc-CPP.csv"
    further_training_paths = [
        base_path / "data/further_training/train.csv",
        base_path / "data/further_training/valid.csv",
        base_path / "data/further_training/test.csv",
    ]
    output_dir = base_path / "data/ncaa_peptides"

    # 1. 加载数据
    df = load_and_validate_smiles(
        str(nc_cpp_path),
        [str(p) for p in further_training_paths]
    )

    # 2. 划分数据集
    train_df, valid_df, test_df = split_dataset(
        df,
        train_ratio=0.8,
        valid_ratio=0.1,
        test_ratio=0.1,
        random_seed=42
    )

    # 3. 保存
    save_splits(train_df, valid_df, test_df, str(output_dir))

    print("\n" + "=" * 80)
    print("数据准备完成！")
    print("=" * 80)
    print(f"输出目录: {output_dir}")
    print(f"  - train.csv: {len(train_df)} 条")
    print(f"  - valid.csv: {len(valid_df)} 条")
    print(f"  - test.csv: {len(test_df)} 条")
    print(f"  - statistics.json: 数据统计")


if __name__ == "__main__":
    main()
