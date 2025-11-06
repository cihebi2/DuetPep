#!/usr/bin/env python3
"""
准备下游任务数据集
- 任务1: nc-CPP渗透性预测 (回归)
- 任务2: nc-CPP分子形状分类 (二分类)
- 任务3: nc-binding结合亲和力预测 (回归)
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import re

# 路径配置
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
OUTPUT_DIR = DATA_DIR / "downstream_tasks"
VOCAB_PATH = DATA_DIR / "vocab_ncaa.json"


def load_vocab():
    """加载31-token ncAA词表"""
    with open(VOCAB_PATH, 'r') as f:
        vocab = json.load(f)
    return vocab


def tokenize_smiles(smiles, vocab):
    """
    使用正则表达式tokenize SMILES字符串
    """
    pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    tokens = re.findall(pattern, smiles)

    # 使用token_to_id字典
    token2id = vocab['token_to_id']
    unk_id = token2id.get('<UNK>', 1)

    token_ids = [token2id.get(token, unk_id) for token in tokens]
    return token_ids, tokens


def prepare_nc_cpp_data():
    """
    准备nc-CPP数据集 (任务1: 渗透性回归 + 任务2: 形状分类)

    数据集信息:
    - 总样本: 7,334
    - Permeability: -10.0 ~ -3.9 (连续值)
    - Molecule_Shape: Circle (5,009) vs Lariat (2,325)
    """
    print("=" * 80)
    print("准备任务1+2数据集: nc-CPP (Permeability + Shape)")
    print("=" * 80)

    # 加载数据
    nc_cpp_path = EVAL_DIR / "nc-CPP.csv"
    df = pd.read_csv(nc_cpp_path)

    print(f"\n原始数据: {len(df)} 样本")
    print(f"列名: {df.columns.tolist()}")

    # 检查数据质量
    print(f"\nPermeability统计:")
    print(df['Permeability'].describe())

    print(f"\nMolecule_Shape分布:")
    print(df['Molecule_Shape'].value_counts())

    # 检查缺失值
    missing = df[['SMILES', 'Permeability', 'Molecule_Shape']].isnull().sum()
    print(f"\n缺失值:")
    print(missing)

    # 移除缺失值
    df_clean = df.dropna(subset=['SMILES', 'Permeability', 'Molecule_Shape'])
    print(f"\n清洗后数据: {len(df_clean)} 样本")

    # 加载词表
    vocab = load_vocab()
    print(f"\n词表大小: {vocab['vocab_size']} tokens")

    # Tokenize SMILES
    print("\nTokenizing SMILES...")
    df_clean['tokens'] = df_clean['SMILES'].apply(
        lambda x: tokenize_smiles(x, vocab)[1]
    )
    df_clean['token_ids'] = df_clean['SMILES'].apply(
        lambda x: tokenize_smiles(x, vocab)[0]
    )
    df_clean['seq_length'] = df_clean['tokens'].apply(len)

    print(f"序列长度统计:")
    print(df_clean['seq_length'].describe())

    # 70/15/15划分
    train_df, temp_df = train_test_split(
        df_clean,
        test_size=0.3,
        random_state=42,
        stratify=df_clean['Molecule_Shape']  # 按Shape分层
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        stratify=temp_df['Molecule_Shape']
    )

    print(f"\n数据划分:")
    print(f"  训练集: {len(train_df)} ({len(train_df)/len(df_clean)*100:.1f}%)")
    print(f"  验证集: {len(valid_df)} ({len(valid_df)/len(df_clean)*100:.1f}%)")
    print(f"  测试集: {len(test_df)} ({len(test_df)/len(df_clean)*100:.1f}%)")

    # 保存任务1数据 (Permeability回归)
    task1_dir = OUTPUT_DIR / "task1_permeability"
    task1_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in [('train', train_df), ('valid', valid_df), ('test', test_df)]:
        save_df = split_df[['SMILES', 'Permeability', 'seq_length', 'Molecule_Shape']].copy()
        save_path = task1_dir / f"{split_name}.csv"
        save_df.to_csv(save_path, index=False)
        print(f"  保存: {save_path}")

    # 保存任务2数据 (Shape分类) - 软链接到任务1
    task2_dir = OUTPUT_DIR / "task2_shape"
    task2_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ['train', 'valid', 'test']:
        src = task1_dir / f"{split_name}.csv"
        dst = task2_dir / f"{split_name}.csv"
        if dst.exists():
            dst.unlink()
        os.symlink(src, dst)
        print(f"  链接: {dst} -> {src}")

    # 保存统计信息
    stats = {
        "total_samples": len(df_clean),
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df),
        "permeability_stats": {
            "min": float(df_clean['Permeability'].min()),
            "max": float(df_clean['Permeability'].max()),
            "mean": float(df_clean['Permeability'].mean()),
            "std": float(df_clean['Permeability'].std()),
        },
        "shape_distribution": {
            "train": train_df['Molecule_Shape'].value_counts().to_dict(),
            "valid": valid_df['Molecule_Shape'].value_counts().to_dict(),
            "test": test_df['Molecule_Shape'].value_counts().to_dict(),
        },
        "seq_length_stats": {
            "min": int(df_clean['seq_length'].min()),
            "max": int(df_clean['seq_length'].max()),
            "mean": float(df_clean['seq_length'].mean()),
            "median": float(df_clean['seq_length'].median()),
        }
    }

    stats_path = task1_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n统计信息保存至: {stats_path}")

    return stats


def prepare_nc_binding_data():
    """
    准备nc-binding数据集 (任务3: 结合亲和力预测)

    数据集信息:
    - 总样本: 304
    - Merge_SMILES可用: 299 (98.4%)
    - Affinity: 2.80 ~ 13.77 (pIC50/pKd)
    """
    print("\n" + "=" * 80)
    print("准备任务3数据集: nc-binding (Affinity)")
    print("=" * 80)

    # 加载数据
    nc_binding_path = EVAL_DIR / "nc-binding.csv"
    df = pd.read_csv(nc_binding_path)

    print(f"\n原始数据: {len(df)} 样本")

    # 使用Merge_SMILES列 (98.4%可用)
    print(f"\nMerge_SMILES可用: {df['Merge_SMILES'].notna().sum()} / {len(df)} ({df['Merge_SMILES'].notna().sum()/len(df)*100:.1f}%)")
    print(f"Affinity可用: {df['affinity'].notna().sum()} / {len(df)}")

    # 清洗数据
    df_clean = df.dropna(subset=['Merge_SMILES', 'affinity'])
    print(f"\n清洗后数据: {len(df_clean)} 样本")

    print(f"\nAffinity统计:")
    print(df_clean['affinity'].describe())

    # 加载词表
    vocab = load_vocab()

    # Tokenize Merge_SMILES
    print("\nTokenizing Merge_SMILES...")
    df_clean['tokens'] = df_clean['Merge_SMILES'].apply(
        lambda x: tokenize_smiles(x, vocab)[1]
    )
    df_clean['token_ids'] = df_clean['Merge_SMILES'].apply(
        lambda x: tokenize_smiles(x, vocab)[0]
    )
    df_clean['seq_length'] = df_clean['tokens'].apply(len)

    print(f"序列长度统计:")
    print(df_clean['seq_length'].describe())

    # 70/15/15划分
    train_df, temp_df = train_test_split(
        df_clean,
        test_size=0.3,
        random_state=42
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42
    )

    print(f"\n数据划分:")
    print(f"  训练集: {len(train_df)} ({len(train_df)/len(df_clean)*100:.1f}%)")
    print(f"  验证集: {len(valid_df)} ({len(valid_df)/len(df_clean)*100:.1f}%)")
    print(f"  测试集: {len(test_df)} ({len(test_df)/len(df_clean)*100:.1f}%)")

    # 保存数据
    task3_dir = OUTPUT_DIR / "task3_affinity"
    task3_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in [('train', train_df), ('valid', valid_df), ('test', test_df)]:
        # 保存关键列
        save_df = split_df[['Merge_SMILES', 'affinity', 'seq_length', 'PDB_id']].copy()
        save_df.rename(columns={'Merge_SMILES': 'SMILES'}, inplace=True)

        save_path = task3_dir / f"{split_name}.csv"
        save_df.to_csv(save_path, index=False)
        print(f"  保存: {save_path}")

    # 保存统计信息
    stats = {
        "total_samples": len(df_clean),
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df),
        "affinity_stats": {
            "min": float(df_clean['affinity'].min()),
            "max": float(df_clean['affinity'].max()),
            "mean": float(df_clean['affinity'].mean()),
            "std": float(df_clean['affinity'].std()),
        },
        "seq_length_stats": {
            "min": int(df_clean['seq_length'].min()),
            "max": int(df_clean['seq_length'].max()),
            "mean": float(df_clean['seq_length'].mean()),
            "median": float(df_clean['seq_length'].median()),
        }
    }

    stats_path = task3_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n统计信息保存至: {stats_path}")

    return stats


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("ncAA肽段模型下游任务数据准备")
    print("=" * 80)

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 准备任务1+2数据
    stats_task12 = prepare_nc_cpp_data()

    # 准备任务3数据
    stats_task3 = prepare_nc_binding_data()

    # 保存总体统计
    overall_stats = {
        "task1_permeability": stats_task12,
        "task2_shape": {
            "note": "共享task1数据",
            "num_classes": 2,
            "classes": ["Circle", "Lariat"]
        },
        "task3_affinity": stats_task3,
    }

    overall_stats_path = OUTPUT_DIR / "overall_statistics.json"
    with open(overall_stats_path, 'w') as f:
        json.dump(overall_stats, f, indent=2)

    print("\n" + "=" * 80)
    print(f"数据准备完成！总体统计保存至: {overall_stats_path}")
    print("=" * 80)

    print("\n下游任务数据集:")
    print(f"  任务1 (Permeability): {stats_task12['total_samples']} 样本")
    print(f"  任务2 (Shape): {stats_task12['total_samples']} 样本 (共享)")
    print(f"  任务3 (Affinity): {stats_task3['total_samples']} 样本")
    print(f"\n数据保存位置: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
