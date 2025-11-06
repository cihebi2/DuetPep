"""
构建ncAA肽链词表
从nc-CPP和further_training数据中提取所有SMILES tokens，构建27-token词表
"""

import pandas as pd
import re
import json
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set

# SMILES tokenizer pattern (标准化学SMILES pattern)
SMILES_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"


def tokenize_smiles(smiles: str) -> List[str]:
    """将SMILES字符串分词"""
    tokens = re.findall(SMILES_PATTERN, smiles)
    return tokens


def build_vocab_from_files(
    nc_cpp_path: str,
    further_training_paths: List[str],
    output_path: str
) -> Dict:
    """
    从nc-CPP和further_training数据构建词表

    Args:
        nc_cpp_path: nc-CPP.csv文件路径
        further_training_paths: further_training数据文件列表
        output_path: 输出词表JSON路径

    Returns:
        vocab_info: 词表信息字典
    """
    print("=" * 80)
    print("开始构建ncAA词表")
    print("=" * 80)

    all_tokens = []
    all_smiles = []

    # 1. 加载nc-CPP数据
    print(f"\n1. 加载nc-CPP数据: {nc_cpp_path}")
    try:
        df_nc_cpp = pd.read_csv(nc_cpp_path, low_memory=False)
        if 'SMILES' in df_nc_cpp.columns:
            nc_cpp_smiles = df_nc_cpp['SMILES'].dropna().tolist()
            all_smiles.extend(nc_cpp_smiles)
            print(f"   - 成功加载 {len(nc_cpp_smiles)} 条SMILES")
        else:
            print("   - 警告: 未找到SMILES列")
    except Exception as e:
        print(f"   - 错误: {e}")

    # 2. 加载further_training数据
    print(f"\n2. 加载further_training数据:")
    for ft_path in further_training_paths:
        try:
            df_ft = pd.read_csv(ft_path)
            if 'smiles' in df_ft.columns:
                ft_smiles = df_ft['smiles'].dropna().tolist()
                all_smiles.extend(ft_smiles)
                print(f"   - {ft_path}: {len(ft_smiles)} 条")
            elif 'SMILES' in df_ft.columns:
                ft_smiles = df_ft['SMILES'].dropna().tolist()
                all_smiles.extend(ft_smiles)
                print(f"   - {ft_path}: {len(ft_smiles)} 条")
        except Exception as e:
            print(f"   - {ft_path}: 错误 - {e}")

    print(f"\n总SMILES数量: {len(all_smiles)}")

    # 3. Tokenize所有SMILES
    print("\n3. Tokenizing所有SMILES...")
    unique_tokens = set()
    token_counts = Counter()

    for i, smiles in enumerate(all_smiles):
        if pd.notna(smiles):
            tokens = tokenize_smiles(str(smiles))
            all_tokens.extend(tokens)
            unique_tokens.update(tokens)
            token_counts.update(tokens)

        if (i + 1) % 1000 == 0:
            print(f"   处理进度: {i+1}/{len(all_smiles)}")

    # 移除空字符串
    unique_tokens.discard('')

    print(f"\n4. Token统计:")
    print(f"   - 总token数: {len(all_tokens)}")
    print(f"   - 唯一token数: {len(unique_tokens)}")
    print(f"   - 唯一tokens: {sorted(unique_tokens)}")

    # 5. 构建词表
    print("\n5. 构建词表...")

    # 特殊tokens
    special_tokens = ["<PAD>", "<UNK>", "<CLS>", "<SEP>", "<MASK>"]

    # 按频率排序tokens
    sorted_tokens = [token for token, _ in token_counts.most_common() if token != '']

    # 合并特殊tokens和普通tokens
    all_vocab_tokens = special_tokens + sorted_tokens

    # 创建token到ID的映射
    token_to_id = {token: idx for idx, token in enumerate(all_vocab_tokens)}
    id_to_token = {idx: token for token, idx in token_to_id.items()}

    vocab_size = len(all_vocab_tokens)

    print(f"   - 词表大小: {vocab_size}")
    print(f"   - 特殊tokens: {special_tokens}")
    print(f"   - 化学tokens: {sorted_tokens[:20]}...")

    # 6. 分析新增tokens (vs 天然肽链15 tokens)
    natural_aa_tokens = {'(', ')', '1', '2', '=', 'C', 'N', 'O', 'S',
                         '[C@@H]', '[C@H]', '[nH]', 'c', 'n'}

    new_tokens = unique_tokens - natural_aa_tokens
    print(f"\n6. 相比天然AA新增的tokens ({len(new_tokens)}个):")
    print(f"   {sorted(new_tokens)}")

    # 7. 保存词表
    vocab_info = {
        "vocab_size": vocab_size,
        "num_special_tokens": len(special_tokens),
        "num_chemical_tokens": len(sorted_tokens),
        "special_tokens": special_tokens,
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
        "statistics": {
            "total_smiles": len(all_smiles),
            "total_tokens": len(all_tokens),
            "unique_tokens": len(unique_tokens),
            "new_tokens_vs_natural": sorted(list(new_tokens)),
            "top_10_tokens": [
                {"token": token, "count": count}
                for token, count in token_counts.most_common(10)
            ]
        }
    }

    print(f"\n7. 保存词表到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_info, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("词表构建完成！")
    print("=" * 80)
    print(f"词表大小: {vocab_size}")
    print(f"唯一化学tokens: {len(unique_tokens)}")
    print(f"新增tokens（vs天然AA）: {len(new_tokens)}")
    print(f"输出文件: {output_path}")

    return vocab_info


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
    output_path = base_path / "data/vocab_ncaa.json"

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 构建词表
    vocab_info = build_vocab_from_files(
        str(nc_cpp_path),
        [str(p) for p in further_training_paths],
        str(output_path)
    )

    # 打印详细统计
    print("\n" + "=" * 80)
    print("详细统计:")
    print("=" * 80)
    stats = vocab_info['statistics']
    print(f"总SMILES数量: {stats['total_smiles']}")
    print(f"总token数量: {stats['total_tokens']}")
    print(f"唯一token数量: {stats['unique_tokens']}")
    print(f"\nTop 10最常见tokens:")
    for item in stats['top_10_tokens']:
        print(f"  {item['token']:12s}: {item['count']:>8,} 次")

    print(f"\n新增tokens（相比天然AA）:")
    for token in stats['new_tokens_vs_natural']:
        print(f"  - {token}")


if __name__ == "__main__":
    main()
