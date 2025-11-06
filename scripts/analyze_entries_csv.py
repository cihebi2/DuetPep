#!/usr/bin/env python3
"""
分析entries.csv数据集的可用性
检查SMILES质量、词表覆盖率、与现有词表的兼容性
"""

import csv
import re
import json
from collections import Counter
from pathlib import Path

# SMILES tokenization pattern (与build_vocab_ncaa.py保持一致)
SMILES_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"

def tokenize_smiles(smiles):
    """Tokenize SMILES string"""
    tokens = re.findall(SMILES_PATTERN, smiles)
    return tokens

def load_current_vocab(vocab_path):
    """加载当前31-token词表"""
    with open(vocab_path, 'r') as f:
        vocab_data = json.load(f)
    # 提取token_to_id字典中的tokens（排除特殊tokens）
    all_tokens = set(vocab_data['token_to_id'].keys())
    special_tokens = set(vocab_data['special_tokens'])
    chemical_tokens = all_tokens - special_tokens
    return chemical_tokens, special_tokens, all_tokens

def analyze_entries_csv(csv_path, vocab_path):
    """分析entries.csv数据集"""

    print("="*80)
    print("entries.csv数据集分析")
    print("="*80)
    print()

    # 加载当前词表
    chemical_tokens, special_tokens, all_vocab_tokens = load_current_vocab(vocab_path)
    print(f"当前词表大小: {len(all_vocab_tokens)} tokens")
    print(f"  - 特殊tokens: {len(special_tokens)}")
    print(f"  - 化学tokens: {len(chemical_tokens)}")
    print(f"化学tokens: {sorted(chemical_tokens)[:15]}...")
    print()

    # 读取CSV文件
    smiles_list = []
    empty_smiles = 0
    invalid_lines = 0

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')

        for i, row in enumerate(reader, 1):
            try:
                smiles = row.get('ncAA SMILES notation', '').strip().strip('"')

                if not smiles or smiles == 'not available':
                    empty_smiles += 1
                    continue

                smiles_list.append(smiles)

            except Exception as e:
                print(f"警告: 第{i}行解析失败: {e}")
                invalid_lines += 1

    print(f"1. 数据统计:")
    print(f"   - 总记录数: {i}")
    print(f"   - 有效SMILES: {len(smiles_list)}")
    print(f"   - 空SMILES: {empty_smiles}")
    print(f"   - 解析失败: {invalid_lines}")
    print()

    # Tokenize所有SMILES
    all_tokens = []
    token_counter = Counter()

    for smiles in smiles_list:
        tokens = tokenize_smiles(smiles)
        all_tokens.extend(tokens)
        token_counter.update(tokens)

    unique_tokens = set(all_tokens)

    print(f"2. Token统计:")
    print(f"   - 总token数: {len(all_tokens):,}")
    print(f"   - 唯一token数: {len(unique_tokens)}")
    print()

    # 词表覆盖率分析（只与化学tokens比较）
    tokens_in_vocab = unique_tokens & chemical_tokens
    tokens_not_in_vocab = unique_tokens - chemical_tokens

    print(f"3. 词表覆盖率分析:")
    print(f"   - 已覆盖tokens: {len(tokens_in_vocab)}/{len(unique_tokens)} ({len(tokens_in_vocab)/len(unique_tokens)*100:.1f}%)")
    print(f"   - 未覆盖tokens: {len(tokens_not_in_vocab)}")
    print()

    if tokens_not_in_vocab:
        print(f"   未覆盖的tokens (按频次排序):")
        not_covered_counts = {token: token_counter[token] for token in tokens_not_in_vocab}
        sorted_not_covered = sorted(not_covered_counts.items(), key=lambda x: x[1], reverse=True)

        for token, count in sorted_not_covered[:20]:
            print(f"     - '{token}': {count:,} 次 ({count/len(all_tokens)*100:.2f}%)")

    print()

    # Top tokens
    print(f"4. Top 20 最常见tokens:")
    for token, count in token_counter.most_common(20):
        in_vocab = "✓" if token in chemical_tokens else "✗"
        print(f"   {in_vocab} '{token}': {count:,} 次 ({count/len(all_tokens)*100:.1f}%)")
    print()

    # 数据质量检查
    print(f"5. 数据质量检查:")

    length_stats = [len(s) for s in smiles_list]
    print(f"   - SMILES长度范围: {min(length_stats)} - {max(length_stats)}")
    print(f"   - 平均长度: {sum(length_stats)/len(length_stats):.1f}")
    print(f"   - 中位数长度: {sorted(length_stats)[len(length_stats)//2]}")

    # 检查异常样本
    short_smiles = [s for s in smiles_list if len(s) < 10]
    long_smiles = [s for s in smiles_list if len(s) > 200]

    print(f"   - 过短样本 (<10): {len(short_smiles)}")
    print(f"   - 过长样本 (>200): {len(long_smiles)}")
    print()

    # 推荐
    print("="*80)
    print("6. 可用性评估:")
    print("="*80)

    coverage_rate = len(tokens_in_vocab) / len(unique_tokens)

    if coverage_rate >= 0.95:
        print(f"✓ 推荐使用: 词表覆盖率 {coverage_rate*100:.1f}% ≥ 95%")
        print(f"✓ 数据量: {len(smiles_list)} 条ncAA记录")
        print(f"✓ 可直接整合到当前训练pipeline")
    elif coverage_rate >= 0.90:
        print(f"⚠ 可以使用但需扩展词表: 当前覆盖率 {coverage_rate*100:.1f}%")
        print(f"  需要添加 {len(tokens_not_in_vocab)} 个新tokens")
        print(f"  数据量: {len(smiles_list)} 条记录")
    else:
        print(f"✗ 不推荐直接使用: 词表覆盖率仅 {coverage_rate*100:.1f}%")
        print(f"  需要重新构建词表")

    print()

    # 与nc-CPP对比
    print("="*80)
    print("7. 与nc-CPP数据对比:")
    print("="*80)
    print(f"nc-CPP数据集:")
    print(f"  - 样本数: 7,540")
    print(f"  - 唯一tokens: 26")
    print(f"  - 用途: 细胞穿透肽")
    print()
    print(f"entries.csv数据集:")
    print(f"  - 样本数: {len(smiles_list)}")
    print(f"  - 唯一tokens: {len(unique_tokens)}")
    print(f"  - 用途: 通用ncAA数据库 (光交联、点击化学、氧化还原等)")
    print()

    if len(smiles_list) < 7540:
        print(f"建议整合策略:")
        print(f"  1. 将entries.csv作为补充数据源")
        print(f"  2. 与nc-CPP合并训练 (总计: {len(smiles_list) + 7540} 样本)")
        print(f"  3. 优先使用nc-CPP进行初步验证")

    print()
    print("="*80)
    print("分析完成!")
    print("="*80)

if __name__ == "__main__":
    csv_path = "/root/private_data/aa_peptide/student/data/entries.csv"
    vocab_path = "/root/private_data/aa_peptide/student/data/vocab_ncaa.json"

    analyze_entries_csv(csv_path, vocab_path)
