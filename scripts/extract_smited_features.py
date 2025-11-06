#!/usr/bin/env python3
"""
SMI-TED特征提取脚本
用于从SMILES序列提取SMI-TED模型的隐藏层特征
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


def extract_features_batch(model, smiles_list, batch_size=32, layers_to_extract=[6, 12, 18, 24]):
    """
    批量提取SMI-TED特征

    Args:
        model: SMI-TED模型
        smiles_list: SMILES字符串列表
        batch_size: 批次大小
        layers_to_extract: 要提取特征的层号

    Returns:
        features_dict: {layer_num: features_array}
    """
    model.eval()
    features_dict = {layer: [] for layer in layers_to_extract}

    # 处理批次
    num_batches = (len(smiles_list) + batch_size - 1) // batch_size

    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Extracting features"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(smiles_list))
            batch_smiles = smiles_list[start_idx:end_idx]

            try:
                # 获取模型输出
                _, _, embeddings = model.extract_embeddings(batch_smiles)

                # embeddings是一个包含所有层输出的列表
                # 我们需要特定层的输出
                for layer_num in layers_to_extract:
                    if layer_num <= len(embeddings):
                        # 取每个序列的平均池化作为特征
                        layer_features = embeddings[layer_num - 1]  # 层号从1开始

                        # 如果是tensor，转换并池化
                        if isinstance(layer_features, torch.Tensor):
                            # Mean pooling over sequence dimension
                            pooled_features = layer_features.mean(dim=1)
                            features_dict[layer_num].append(pooled_features.cpu().numpy())
                        else:
                            # 如果已经是numpy数组
                            if len(layer_features.shape) == 3:
                                pooled_features = layer_features.mean(axis=1)
                            else:
                                pooled_features = layer_features
                            features_dict[layer_num].append(pooled_features)

            except Exception as e:
                print(f"Error processing batch {batch_idx}: {str(e)}")
                # 为错误的批次添加零特征
                for layer_num in layers_to_extract:
                    # 假设特征维度为1024
                    zero_features = np.zeros((len(batch_smiles), 1024))
                    features_dict[layer_num].append(zero_features)

    # 合并所有批次的特征
    for layer_num in layers_to_extract:
        if features_dict[layer_num]:
            features_dict[layer_num] = np.concatenate(features_dict[layer_num], axis=0)
        else:
            features_dict[layer_num] = np.zeros((len(smiles_list), 1024))

    return features_dict


def main():
    print("="*60)
    print("SMI-TED特征提取")
    print("="*60)

    # 配置
    model_folder = '/root/private_data/aa_peptide/materials.smi-ted'
    train_data_path = '/root/private_data/aa_peptide/student/data/pretrain_test/train_10k.csv'
    valid_data_path = '/root/private_data/aa_peptide/student/data/pretrain_test/valid_1k.csv'
    output_dir = Path('/root/private_data/aa_peptide/student/data/smited_features')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    print("\n加载SMI-TED模型...")
    start_time = time.time()
    model = load_smi_ted(model_folder)
    model = model.to(device)
    print(f"模型加载完成 (耗时: {time.time() - start_time:.2f}秒)")

    # 加载数据
    print("\n加载SMILES数据...")
    train_df = pd.read_csv(train_data_path)
    valid_df = pd.read_csv(valid_data_path)

    train_smiles = train_df['smiles'].tolist()
    valid_smiles = valid_df['smiles'].tolist()

    print(f"训练集: {len(train_smiles)} 条SMILES")
    print(f"验证集: {len(valid_smiles)} 条SMILES")

    # 提取特定层的特征
    layers_to_extract = [6, 12, 18, 24]  # 对应学生模型的2,4,6,8层
    print(f"\n将提取第 {layers_to_extract} 层的特征")

    # 提取训练集特征
    print("\n提取训练集特征...")
    start_time = time.time()
    train_features = extract_features_batch(
        model,
        train_smiles,
        batch_size=16,  # 较小的批次大小以避免OOM
        layers_to_extract=layers_to_extract
    )
    print(f"训练集特征提取完成 (耗时: {time.time() - start_time:.2f}秒)")

    # 提取验证集特征
    print("\n提取验证集特征...")
    start_time = time.time()
    valid_features = extract_features_batch(
        model,
        valid_smiles,
        batch_size=16,
        layers_to_extract=layers_to_extract
    )
    print(f"验证集特征提取完成 (耗时: {time.time() - start_time:.2f}秒)")

    # 保存特征
    print("\n保存特征...")

    # 保存训练集特征
    train_output_path = output_dir / 'train_features.npz'
    np.savez_compressed(
        train_output_path,
        **{f'layer_{layer}': train_features[layer] for layer in layers_to_extract},
        smiles=np.array(train_smiles)
    )
    print(f"训练集特征保存到: {train_output_path}")

    # 保存验证集特征
    valid_output_path = output_dir / 'valid_features.npz'
    np.savez_compressed(
        valid_output_path,
        **{f'layer_{layer}': valid_features[layer] for layer in layers_to_extract},
        smiles=np.array(valid_smiles)
    )
    print(f"验证集特征保存到: {valid_output_path}")

    # 保存元数据
    metadata = {
        'model_path': model_folder,
        'layers_extracted': layers_to_extract,
        'train_samples': len(train_smiles),
        'valid_samples': len(valid_smiles),
        'feature_dim': train_features[layers_to_extract[0]].shape[1],
        'extraction_date': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    metadata_path = output_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"元数据保存到: {metadata_path}")

    # 打印特征统计
    print("\n特征统计:")
    for layer in layers_to_extract:
        train_feat = train_features[layer]
        print(f"  Layer {layer}:")
        print(f"    Shape: {train_feat.shape}")
        print(f"    Mean: {train_feat.mean():.4f}")
        print(f"    Std:  {train_feat.std():.4f}")
        print(f"    Min:  {train_feat.min():.4f}")
        print(f"    Max:  {train_feat.max():.4f}")

    print("\n✅ 特征提取完成!")

    # 显示GPU内存使用
    if torch.cuda.is_available():
        print(f"\nGPU内存使用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        print(f"GPU内存缓存: {torch.cuda.memory_reserved()/1024**3:.2f} GB")


if __name__ == "__main__":
    main()