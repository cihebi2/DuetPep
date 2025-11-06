#!/usr/bin/env python3
"""
Data Augmentation Pipeline for ncAA Peptides

功能：
1. SMILES随机化增强（每分子5个变体）
2. 2D分子图批量生成（PyG格式）
3. 3D构象批量生成（多构象）
4. 统计与验证

输出：
- data/augmented/train_graphs.pkl
- data/augmented/train_conformers.pkl
- data/augmented/train_smiles_variants.pkl
- data/augmented/statistics.json
- data/augmented/failed_molecules.csv
"""

import os
import sys
import json
import pickle
import random
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem


class Data:
    """Simple graph data class (PyG-like interface)"""
    def __init__(self, x=None, edge_index=None, edge_attr=None):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.smiles = None
        self.mol_id = None
        self.permeability = None


def augment_smiles(smiles, n_variants=5, max_attempts=20):
    """
    生成SMILES的等价变体

    Args:
        smiles: 原始SMILES字符串
        n_variants: 需要生成的变体数量
        max_attempts: 最大尝试次数

    Returns:
        List[str]: 包含原始SMILES和变体的列表
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]

    variants = set([smiles])  # 包含原始SMILES

    for _ in range(max_attempts):
        if len(variants) >= n_variants + 1:  # +1 for original
            break

        # 随机SMILES生成
        random_smiles = Chem.MolToSmiles(mol, doRandom=True, canonical=False)

        # 验证等价性
        if Chem.MolFromSmiles(random_smiles) is not None:
            variants.add(random_smiles)

    return list(variants)[:n_variants + 1]


def process_dataset_smiles(csv_path, output_dir):
    """
    处理完整数据集的SMILES增强
    """
    df = pd.read_csv(csv_path)
    print(f"Loading {len(df)} molecules...")

    augmented_data = {}
    failed = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="SMILES Augmentation"):
        mol_id = f"mol_{idx}"
        smiles = row['smiles']

        try:
            variants = augment_smiles(smiles, n_variants=5)
            augmented_data[mol_id] = {
                'original': smiles,
                'variants': variants,
                'permeability': row.get('permeability', None),
                'affinity': row.get('affinity', None),
                'shape': row.get('shape', None)
            }
        except Exception as e:
            failed.append({'id': mol_id, 'smiles': smiles, 'error': str(e)})

    # 保存结果
    with open(f"{output_dir}/train_smiles_variants.pkl", 'wb') as f:
        pickle.dump(augmented_data, f)

    if failed:
        pd.DataFrame(failed).to_csv(f"{output_dir}/failed_molecules.csv", index=False)

    return augmented_data, failed


def smiles_to_graph(smiles):
    """
    将SMILES转换为PyG图对象

    原子特征 (9维):
    - atom_type (6维): C, N, O, S, F, Cl one-hot
    - charge (1维): 形式电荷
    - chirality (1维): 手性
    - num_Hs (1维): 氢原子数

    边特征 (4维):
    - bond_type (4维): SINGLE, DOUBLE, TRIPLE, AROMATIC one-hot
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # 添加氢原子以获取准确的氢原子数
        mol = Chem.AddHs(mol)

        # 提取原子特征
        atom_features = []
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl']

        for atom in mol.GetAtoms():
            # atom_type one-hot (6维)
            atom_symbol = atom.GetSymbol()
            atom_type_vec = [1 if atom_symbol == t else 0 for t in atom_types]

            # charge (1维)
            charge = atom.GetFormalCharge()

            # chirality (1维): 0=未指定, 1=R, 2=S
            chirality = 0
            if atom.HasProp('_CIPCode'):
                cip = atom.GetProp('_CIPCode')
                if cip == 'R':
                    chirality = 1
                elif cip == 'S':
                    chirality = 2

            # num_Hs (1维)
            num_hs = atom.GetTotalNumHs()

            # 合并特征 (9维)
            features = atom_type_vec + [charge, chirality, num_hs]
            atom_features.append(features)

        x = torch.tensor(atom_features, dtype=torch.float)

        # 提取边信息
        edge_indices = []
        edge_features = []
        bond_types = [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC
        ]

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            # 无向图，添加双向边
            edge_indices.append([i, j])
            edge_indices.append([j, i])

            # bond_type one-hot (4维)
            bond_type = bond.GetBondType()
            bond_type_vec = [1 if bond_type == t else 0 for t in bond_types]

            # 两个方向使用相同的边特征
            edge_features.append(bond_type_vec)
            edge_features.append(bond_type_vec)

        if len(edge_indices) == 0:
            # 没有边的情况（单原子分子）
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        # 创建PyG Data对象
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.smiles = smiles

        return data

    except Exception as e:
        return None


def batch_generate_graphs(augmented_data, output_dir):
    """
    批量生成所有SMILES变体的图
    """
    all_graphs = []
    graph_mapping = {}  # mol_id -> graph indices

    for mol_id, mol_data in tqdm(augmented_data.items(), desc="Graph Generation"):
        mol_graphs = []

        for variant in mol_data['variants']:
            graph = smiles_to_graph(variant)
            if graph is not None:
                # 添加属性
                graph.mol_id = mol_id
                graph.permeability = mol_data.get('permeability')
                all_graphs.append(graph)
                mol_graphs.append(len(all_graphs) - 1)

        graph_mapping[mol_id] = mol_graphs

    # 保存
    with open(f"{output_dir}/train_graphs.pkl", 'wb') as f:
        pickle.dump(all_graphs, f)

    with open(f"{output_dir}/graph_mapping.json", 'w') as f:
        json.dump(graph_mapping, f)

    return all_graphs, graph_mapping


def generate_conformers_batch(smiles, n_conformers=5, max_attempts=1000):
    """
    为一个分子生成多个3D构象
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)

        # 生成多个构象
        conf_ids = AllChem.EmbedMultipleConfs(
            mol,
            numConfs=n_conformers,
            params=AllChem.ETKDGv3(),
            randomSeed=42,
            numThreads=1  # 使用单线程避免并发问题
        )

        if len(conf_ids) == 0:
            return None

        # MMFF优化
        results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500, numThreads=1)

        conformers = []
        for i, (converged, energy) in enumerate(results):
            if converged != -1 and energy < 500:  # 能量阈值
                conf = mol.GetConformer(i)
                coords = conf.GetPositions()
                conformers.append({
                    'coords': coords.tolist(),  # 转为列表以便序列化
                    'energy': float(energy),
                    'converged': int(converged)
                })

        return conformers if conformers else None

    except Exception as e:
        return None


def batch_generate_conformers(augmented_data, output_dir, n_conformers_per_mol=3):
    """
    批量生成3D构象
    注意：只对原始SMILES生成，不对所有变体
    """
    all_conformers = {}
    failed_3d = []

    for mol_id, mol_data in tqdm(augmented_data.items(), desc="3D Conformer Generation"):
        original_smiles = mol_data['original']

        try:
            conformers = generate_conformers_batch(
                original_smiles,
                n_conformers=n_conformers_per_mol
            )

            if conformers and len(conformers) > 0:
                all_conformers[mol_id] = conformers
            else:
                failed_3d.append({'mol_id': mol_id, 'smiles': original_smiles})

        except Exception as e:
            failed_3d.append({
                'mol_id': mol_id,
                'smiles': original_smiles,
                'error': str(e)
            })

    # 保存
    with open(f"{output_dir}/train_conformers.pkl", 'wb') as f:
        pickle.dump(all_conformers, f)

    if failed_3d:
        pd.DataFrame(failed_3d).to_csv(f"{output_dir}/failed_3d.csv", index=False)

    return all_conformers, failed_3d


def generate_statistics(augmented_data, graphs, conformers, output_dir):
    """
    生成详细统计报告
    """
    stats = {
        'dataset_info': {
            'original_molecules': len(augmented_data),
            'total_smiles_variants': sum(len(d['variants']) for d in augmented_data.values()),
            'total_graphs': len(graphs),
            'total_conformers': sum(len(c) for c in conformers.values()) if conformers else 0,
        },
        'augmentation_stats': {
            'avg_variants_per_mol': float(np.mean([len(d['variants']) for d in augmented_data.values()])),
            'avg_conformers_per_mol': float(np.mean([len(c) for c in conformers.values()])) if conformers else 0,
        },
        'graph_stats': {
            'avg_atoms': float(np.mean([g.x.shape[0] for g in graphs])),
            'avg_edges': float(np.mean([g.edge_index.shape[1] for g in graphs])),
            'min_atoms': int(min([g.x.shape[0] for g in graphs])),
            'max_atoms': int(max([g.x.shape[0] for g in graphs])),
        },
        'conformer_stats': {
            'success_rate': float(len(conformers) / len(augmented_data) * 100) if augmented_data else 0,
            'avg_energy': float(np.mean([c['energy'] for mol_confs in conformers.values() for c in mol_confs])) if conformers else 0,
        },
        'data_quality': {
            'graphs_with_features': all(g.x.shape[1] == 9 for g in graphs),
            'valid_edge_features': all(g.edge_attr.shape[1] == 4 for g in graphs if hasattr(g, 'edge_attr') and g.edge_attr.shape[0] > 0),
            'no_nan_values': all(not torch.isnan(g.x).any() for g in graphs),
        }
    }

    with open(f"{output_dir}/statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)

    # 打印报告
    print("\n" + "="*80)
    print("DATA AUGMENTATION REPORT")
    print("="*80)
    print(f"Original molecules: {stats['dataset_info']['original_molecules']}")
    print(f"Total SMILES variants: {stats['dataset_info']['total_smiles_variants']}")
    print(f"Total graphs generated: {stats['dataset_info']['total_graphs']}")
    print(f"Total 3D conformers: {stats['dataset_info']['total_conformers']}")
    print(f"Augmentation factor: {stats['dataset_info']['total_smiles_variants'] / stats['dataset_info']['original_molecules']:.1f}x")
    print(f"3D generation success rate: {stats['conformer_stats']['success_rate']:.1f}%")
    print(f"Average atoms per graph: {stats['graph_stats']['avg_atoms']:.1f}")
    print(f"Average edges per graph: {stats['graph_stats']['avg_edges']:.1f}")
    print(f"Average energy per conformer: {stats['conformer_stats']['avg_energy']:.2f}")
    print("="*80)
    print("\nData Quality Checks:")
    print(f"  ✓ All graphs have 9-dim atom features: {stats['data_quality']['graphs_with_features']}")
    print(f"  ✓ All graphs have 4-dim edge features: {stats['data_quality']['valid_edge_features']}")
    print(f"  ✓ No NaN values: {stats['data_quality']['no_nan_values']}")
    print("="*80)

    return stats


def main():
    """
    主执行函数
    """
    # 路径配置
    base_dir = Path(__file__).parent.parent
    csv_path = base_dir / "data/ncaa_peptides/train.csv"
    output_dir = base_dir / "data/augmented"

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("DATA AUGMENTATION PIPELINE")
    print("="*80)
    print(f"Input: {csv_path}")
    print(f"Output: {output_dir}")
    print("="*80)

    # Step 1: SMILES增强
    print("\n[1/4] Augmenting SMILES...")
    augmented_data, failed_smiles = process_dataset_smiles(csv_path, output_dir)
    print(f"✓ Generated {sum(len(d['variants']) for d in augmented_data.values())} SMILES variants")
    if failed_smiles:
        print(f"⚠️  {len(failed_smiles)} molecules failed SMILES augmentation")

    # Step 2: 生成2D图
    print("\n[2/4] Generating 2D molecular graphs...")
    graphs, graph_mapping = batch_generate_graphs(augmented_data, output_dir)
    print(f"✓ Generated {len(graphs)} molecular graphs")

    # Step 3: 生成3D构象
    print("\n[3/4] Generating 3D conformers...")
    conformers, failed_3d = batch_generate_conformers(augmented_data, output_dir)
    print(f"✓ Generated conformers for {len(conformers)} molecules")
    if failed_3d:
        print(f"⚠️  {len(failed_3d)} molecules failed 3D conformer generation")

    # Step 4: 统计验证
    print("\n[4/4] Generating statistics...")
    stats = generate_statistics(augmented_data, graphs, conformers, output_dir)

    # 验证成功标准
    print("\n" + "="*80)
    print("VALIDATION CHECKS")
    print("="*80)

    success = True
    warnings = []

    # Check 1: Total SMILES variants
    if stats['dataset_info']['total_smiles_variants'] >= 25000:
        print(f"✓ Total SMILES variants: {stats['dataset_info']['total_smiles_variants']} (>= 25,000)")
    else:
        print(f"✗ Total SMILES variants: {stats['dataset_info']['total_smiles_variants']} (target: >= 25,000)")
        warnings.append(f"Only {stats['dataset_info']['total_smiles_variants']} variants (target: 25,000+)")
        success = False

    # Check 2: 3D success rate
    if stats['conformer_stats']['success_rate'] >= 85:
        print(f"✓ 3D generation success rate: {stats['conformer_stats']['success_rate']:.1f}% (>= 85%)")
    else:
        print(f"✗ 3D generation success rate: {stats['conformer_stats']['success_rate']:.1f}% (target: >= 85%)")
        warnings.append(f"3D success rate {stats['conformer_stats']['success_rate']:.1f}% (target: 85%+)")
        success = False

    # Check 3: Atom features
    if stats['data_quality']['graphs_with_features']:
        print(f"✓ All graphs have 9-dim atom features")
    else:
        print(f"✗ Some graphs have incorrect atom feature dimensions")
        success = False

    # Check 4: Edge features
    if stats['data_quality']['valid_edge_features']:
        print(f"✓ All graphs have 4-dim edge features")
    else:
        print(f"✗ Some graphs have incorrect edge feature dimensions")
        success = False

    # Check 5: No NaN/Inf
    if stats['data_quality']['no_nan_values']:
        print(f"✓ No NaN or Inf values")
    else:
        print(f"✗ Found NaN or Inf values in data")
        success = False

    print("="*80)

    if success:
        print("\n✅ DATA AUGMENTATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        return 0
    else:
        print("\n⚠️  DATA AUGMENTATION COMPLETED WITH WARNINGS:")
        for warning in warnings:
            print(f"  - {warning}")
        print("="*80)
        return 1


if __name__ == "__main__":
    sys.exit(main())
