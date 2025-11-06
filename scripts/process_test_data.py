#!/usr/bin/env python3
"""
处理测试集和验证集数据
对test.csv和valid.csv进行同样的增强处理
"""

import os
import sys
import json
import pickle
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from rdkit import Chem


class Data:
    """Simple graph data class (PyG-like interface)"""
    def __init__(self, x=None, edge_index=None, edge_attr=None):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.smiles = None
        self.mol_id = None
        self.split = None


def augment_smiles(smiles, n_variants=5, max_attempts=20):
    """生成SMILES的等价变体"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]

    variants = set([smiles])

    for _ in range(max_attempts):
        if len(variants) >= n_variants + 1:
            break

        random_smiles = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
        if Chem.MolFromSmiles(random_smiles) is not None:
            variants.add(random_smiles)

    return list(variants)[:n_variants + 1]


def smiles_to_graph(smiles):
    """将SMILES转换为PyG图对象"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)

        # 原子特征 (9维)
        atom_features = []
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl']

        for atom in mol.GetAtoms():
            atom_symbol = atom.GetSymbol()
            atom_type_vec = [1 if atom_symbol == t else 0 for t in atom_types]
            charge = atom.GetFormalCharge()

            chirality = 0
            if atom.HasProp('_CIPCode'):
                cip = atom.GetProp('_CIPCode')
                if cip == 'R':
                    chirality = 1
                elif cip == 'S':
                    chirality = 2

            num_hs = atom.GetTotalNumHs()
            features = atom_type_vec + [charge, chirality, num_hs]
            atom_features.append(features)

        x = torch.tensor(atom_features, dtype=torch.float)

        # 边特征 (4维)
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
            edge_indices.append([i, j])
            edge_indices.append([j, i])

            bond_type = bond.GetBondType()
            bond_type_vec = [1 if bond_type == t else 0 for t in bond_types]
            edge_features.append(bond_type_vec)
            edge_features.append(bond_type_vec)

        if len(edge_indices) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.smiles = smiles

        return data

    except Exception as e:
        return None


def process_split(csv_path, output_dir, split_name):
    """处理单个数据集分割"""
    print(f"\n{'='*80}")
    print(f"Processing {split_name} split...")
    print(f"{'='*80}")

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} molecules")

    # SMILES增强
    print("\n[1/2] Augmenting SMILES...")
    augmented_data = {}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="SMILES Augmentation"):
        mol_id = f"{split_name}_{idx}"
        smiles = row['smiles']

        try:
            variants = augment_smiles(smiles, n_variants=5)
            augmented_data[mol_id] = {
                'original': smiles,
                'variants': variants
            }
        except Exception as e:
            print(f"Warning: Failed to augment {mol_id}: {e}")
            augmented_data[mol_id] = {
                'original': smiles,
                'variants': [smiles]
            }

    print(f"✓ Generated {sum(len(d['variants']) for d in augmented_data.values())} SMILES variants")

    # 生成2D图
    print("\n[2/2] Generating 2D molecular graphs...")
    all_graphs = []
    graph_mapping = {}

    for mol_id, mol_data in tqdm(augmented_data.items(), desc="Graph Generation"):
        mol_graphs = []

        for variant in mol_data['variants']:
            graph = smiles_to_graph(variant)
            if graph is not None:
                graph.mol_id = mol_id
                graph.split = split_name
                all_graphs.append(graph)
                mol_graphs.append(len(all_graphs) - 1)

        graph_mapping[mol_id] = mol_graphs

    print(f"✓ Generated {len(all_graphs)} molecular graphs")

    # 保存结果
    print(f"\nSaving results...")

    with open(output_dir / f"{split_name}_smiles_variants.pkl", 'wb') as f:
        pickle.dump(augmented_data, f)

    with open(output_dir / f"{split_name}_graphs.pkl", 'wb') as f:
        pickle.dump(all_graphs, f)

    with open(output_dir / f"{split_name}_graph_mapping.json", 'w') as f:
        json.dump(graph_mapping, f)

    # 统计信息
    stats = {
        'split': split_name,
        'original_molecules': len(augmented_data),
        'total_smiles_variants': sum(len(d['variants']) for d in augmented_data.values()),
        'total_graphs': len(all_graphs),
        'avg_variants_per_mol': np.mean([len(d['variants']) for d in augmented_data.values()]),
        'graph_stats': {
            'avg_atoms': np.mean([g.x.shape[0] for g in all_graphs]),
            'avg_edges': np.mean([g.edge_index.shape[1] for g in all_graphs]),
            'min_atoms': min([g.x.shape[0] for g in all_graphs]),
            'max_atoms': max([g.x.shape[0] for g in all_graphs]),
        }
    }

    with open(output_dir / f"{split_name}_statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"✓ Saved {split_name} augmented data")
    print(f"  - {len(all_graphs)} graphs")
    print(f"  - {sum(len(d['variants']) for d in augmented_data.values())} SMILES variants")

    return stats


def main():
    """主函数"""
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data/ncaa_peptides"
    output_dir = base_dir / "data/augmented"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("TEST AND VALIDATION DATA PROCESSING")
    print("="*80)

    # 处理测试集
    test_stats = process_split(
        data_dir / "test.csv",
        output_dir,
        "test"
    )

    # 处理验证集
    valid_stats = process_split(
        data_dir / "valid.csv",
        output_dir,
        "valid"
    )

    # 合并统计信息
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)

    all_stats = {
        'test': test_stats,
        'valid': valid_stats
    }

    with open(output_dir / "test_valid_statistics.json", 'w') as f:
        json.dump(all_stats, f, indent=2)

    print(f"\nTest set:")
    print(f"  - Original molecules: {test_stats['original_molecules']}")
    print(f"  - Total graphs: {test_stats['total_graphs']}")
    print(f"  - Avg variants: {test_stats['avg_variants_per_mol']:.1f}")

    print(f"\nValidation set:")
    print(f"  - Original molecules: {valid_stats['original_molecules']}")
    print(f"  - Total graphs: {valid_stats['total_graphs']}")
    print(f"  - Avg variants: {valid_stats['avg_variants_per_mol']:.1f}")

    print("\n" + "="*80)
    print("✅ TEST AND VALIDATION DATA PROCESSING COMPLETED")
    print("="*80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
