#!/usr/bin/env python3
"""
简化版SMI-TED特征提取脚本
使用SMI-TED提取SMILES特征用于蒸馏训练
"""

import sys
import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
import time

# 禁用RDKit rendering
os.environ['RDKIT_RENDER'] = '0'

# 添加SMI-TED路径
sys.path.append('/root/private_data/aa_peptide/materials.smi-ted/smi-ted/inference')

from smi_ted_light.load import load_smi_ted


def main():
    print("="*60)
    print("SMI-TED特征提取(简化版)")
    print("="*60)

    # 配置
    model_folder = '/root/private_data/aa_peptide/materials.smi-ted'
    ckpt_filename = 'smi-ted-Light_40.pt'

    train_data_path = '/root/private_data/aa_peptide/student/data/pretrain_test/train_10k.csv'
    valid_data_path = '/root/private_data/aa_peptide/student/data/pretrain_test/valid_1k.csv'
    output_dir = Path('/root/private_data/aa_peptide/student/data/smited_features')
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = 64
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    print("\n加载SMI-TED模型...")
    start_time = time.time()
    model = load_smi_ted(
        folder=model_folder,
        ckpt_filename=ckpt_filename,
        vocab_filename='bert_vocab_curated.txt'
    )
    print(f"模型加载完成 (耗时: {time.time() - start_time:.2f}秒)")

    # 加载数据
    print("\n加载SMILES数据...")
    train_df = pd.read_csv(train_data_path)
    valid_df = pd.read_csv(valid_data_path)

    train_smiles = train_df['smiles'].tolist()
    valid_smiles = valid_df['smiles'].tolist()

    print(f"训练集: {len(train_smiles)} 条SMILES")
    print(f"验证集: {len(valid_smiles)} 条SMILES")

    # 批处理提取特征的函数
    def extract_features(smiles_list, batch_size=64):
        all_features = []

        num_batches = (len(smiles_list) + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc="Extracting"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(smiles_list))
            batch_smiles = smiles_list[start_idx:end_idx]

            try:
                # 直接使用model提取CLS embeddings
                with torch.no_grad():
                    _, cls_features = model.extract(
                        batch_smiles,
                        pad=True,
                        add_special_tokens=True,
                        tokenizer=None
                    )

                    # cls_features shape: (batch_size, hidden_size)
                    all_features.append(cls_features.cpu().numpy())

            except Exception as e:
                print(f"批次 {batch_idx} 出错: {str(e)}")
                # 添加零特征
                zero_features = np.zeros((len(batch_smiles), 768))  # 假设特征维度768
                all_features.append(zero_features)

        # 合并所有批次
        return np.concatenate(all_features, axis=0)

    # 提取训练集特征
    print("\n提取训练集特征...")
    start_time = time.time()
    train_features = extract_features(train_smiles, batch_size)
    print(f"训练集特征: {train_features.shape}")
    print(f"提取耗时: {time.time() - start_time:.2f}秒")

    # 提取验证集特征
    print("\n提取验证集特征...")
    start_time = time.time()
    valid_features = extract_features(valid_smiles, batch_size)
    print(f"验证集特征: {valid_features.shape}")
    print(f"提取耗时: {time.time() - start_time:.2f}秒")

    # 保存特征
    print("\n保存特征...")

    # 保存训练集
    train_output = output_dir / 'train_features.npz'
    np.savez_compressed(
        train_output,
        features=train_features,
        smiles=np.array(train_smiles)
    )
    print(f"训练集特征保存到: {train_output}")

    # 保存验证集
    valid_output = output_dir / 'valid_features.npz'
    np.savez_compressed(
        valid_output,
        features=valid_features,
        smiles=np.array(valid_smiles)
    )
    print(f"验证集特征保存到: {valid_output}")

    # 保存元数据
    metadata = {
        'model_path': model_folder,
        'train_samples': len(train_smiles),
        'valid_samples': len(valid_smiles),
        'feature_dim': train_features.shape[1],
        'extraction_date': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    metadata_path = output_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    # 打印统计
    print("\n特征统计:")
    print(f"  训练集特征形状: {train_features.shape}")
    print(f"  训练集特征均值: {train_features.mean():.4f}")
    print(f"  训练集特征标准差: {train_features.std():.4f}")
    print(f"  验证集特征形状: {valid_features.shape}")
    print(f"  验证集特征均值: {valid_features.mean():.4f}")
    print(f"  验证集特征标准差: {valid_features.std():.4f}")

    print("\n✅ 特征提取完成!")

    # 显示GPU内存
    if torch.cuda.is_available():
        print(f"\nGPU内存使用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        print(f"GPU内存缓存: {torch.cuda.memory_reserved()/1024**3:.2f} GB")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()