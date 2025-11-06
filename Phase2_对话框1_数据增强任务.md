# 📊 对话框1：数据增强与扩展任务

**任务ID**: DATA_AUGMENTATION_V1
**优先级**: 🔴 高
**预计时间**: 3-4小时
**GPU需求**: ❌ 否（CPU密集型）
**依赖**: 无（可独立执行）

---

## 🎯 任务概述

将ncAA数据集从100样本的测试规模扩展到完整6,000+样本，并进行数据增强以达到30,000+训练样本。

---

## 📁 输入文件

```
/root/private_data/aa_peptide/student/
├── data/ncaa_peptides/train.csv     # 6,032条原始数据
├── tests/test1_smiles_to_graph.py   # 参考：图转换代码
└── tests/test2_conformer_generation.py # 参考：3D生成代码
```

---

## 📤 输出要求

### 1. 主脚本
```python
# 位置：/root/private_data/aa_peptide/student/scripts/data_augmentation.py
```

### 2. 输出文件结构
```
/root/private_data/aa_peptide/student/data/augmented/
├── train_graphs.pkl          # 所有2D分子图 (List[PyG.Data])
├── train_conformers.pkl      # 所有3D构象 (Dict[smiles_id -> List[coords]])
├── train_smiles_variants.pkl # SMILES变体 (Dict[original -> List[variants]])
├── augmentation_mapping.json  # 增强映射关系
├── statistics.json           # 统计报告
└── failed_molecules.csv      # 失败的分子记录
```

---

## 🔧 详细实现要求

### Step 1: SMILES随机化增强

```python
import random
from rdkit import Chem
from tqdm import tqdm
import pandas as pd
import pickle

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

    pd.DataFrame(failed).to_csv(f"{output_dir}/failed_molecules.csv", index=False)

    return augmented_data, failed
```

### Step 2: 2D分子图批量生成

```python
import torch
from torch_geometric.data import Data
import numpy as np

def smiles_to_graph(smiles):
    """
    将SMILES转换为PyG图对象
    复用test1的代码，但优化批处理
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 原子特征 (9维)
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            # One-hot atom type (6维)
            1 if atom.GetSymbol() == 'C' else 0,
            1 if atom.GetSymbol() == 'N' else 0,
            1 if atom.GetSymbol() == 'O' else 0,
            1 if atom.GetSymbol() == 'S' else 0,
            1 if atom.GetSymbol() == 'F' else 0,
            1 if atom.GetSymbol() == 'Cl' else 0,
            # Other features
            atom.GetFormalCharge(),  # 1维
            int(atom.GetChiralTag()),  # 1维
            atom.GetTotalNumHs()  # 1维
        ]
        atom_features.append(features)

    # 边索引和特征
    edge_indices = []
    edge_features = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        # 双向边
        edge_indices.extend([[i, j], [j, i]])

        # 边特征 (4维) - bond type one-hot
        bond_type = bond.GetBondType()
        features = [
            1 if bond_type == Chem.BondType.SINGLE else 0,
            1 if bond_type == Chem.BondType.DOUBLE else 0,
            1 if bond_type == Chem.BondType.TRIPLE else 0,
            1 if bond_type == Chem.BondType.AROMATIC else 0
        ]
        edge_features.extend([features, features])  # 双向

    # 创建PyG Data对象
    if len(edge_indices) > 0:
        data = Data(
            x=torch.tensor(atom_features, dtype=torch.float),
            edge_index=torch.tensor(edge_indices, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_features, dtype=torch.float),
            smiles=smiles
        )
        return data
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
                graph.permeability = mol_data['permeability']
                all_graphs.append(graph)
                mol_graphs.append(len(all_graphs) - 1)

        graph_mapping[mol_id] = mol_graphs

    # 保存
    with open(f"{output_dir}/train_graphs.pkl", 'wb') as f:
        pickle.dump(all_graphs, f)

    with open(f"{output_dir}/graph_mapping.json", 'w') as f:
        json.dump(graph_mapping, f)

    return all_graphs, graph_mapping
```

### Step 3: 3D构象批量生成

```python
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

def generate_conformers_batch(smiles, n_conformers=5, max_attempts=1000):
    """
    为一个分子生成多个3D构象
    """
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
        numThreads=4
    )

    if len(conf_ids) == 0:
        return None

    # MMFF优化
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)

    conformers = []
    for i, (converged, energy) in enumerate(results):
        if converged and energy < 500:  # 能量阈值
            conf = mol.GetConformer(i)
            coords = conf.GetPositions()
            conformers.append({
                'coords': coords,
                'energy': energy,
                'converged': converged
            })

    return conformers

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

    pd.DataFrame(failed_3d).to_csv(f"{output_dir}/failed_3d.csv", index=False)

    return all_conformers, failed_3d
```

### Step 4: 统计与验证

```python
def generate_statistics(augmented_data, graphs, conformers, output_dir):
    """
    生成详细统计报告
    """
    stats = {
        'dataset_info': {
            'original_molecules': len(augmented_data),
            'total_smiles_variants': sum(len(d['variants']) for d in augmented_data.values()),
            'total_graphs': len(graphs),
            'total_conformers': sum(len(c) for c in conformers.values()),
        },
        'augmentation_stats': {
            'avg_variants_per_mol': np.mean([len(d['variants']) for d in augmented_data.values()]),
            'avg_conformers_per_mol': np.mean([len(c) for c in conformers.values()]) if conformers else 0,
        },
        'graph_stats': {
            'avg_atoms': np.mean([g.x.shape[0] for g in graphs]),
            'avg_edges': np.mean([g.edge_index.shape[1] for g in graphs]),
            'min_atoms': min([g.x.shape[0] for g in graphs]),
            'max_atoms': max([g.x.shape[0] for g in graphs]),
        },
        'conformer_stats': {
            'success_rate': len(conformers) / len(augmented_data) * 100,
            'avg_energy': np.mean([c['energy'] for mol_confs in conformers.values() for c in mol_confs]),
        },
        'data_quality': {
            'graphs_with_features': all(g.x.shape[1] == 9 for g in graphs),
            'valid_edge_features': all(g.edge_attr.shape[1] == 4 for g in graphs if hasattr(g, 'edge_attr')),
            'no_nan_values': all(not torch.isnan(g.x).any() for g in graphs),
        }
    }

    with open(f"{output_dir}/statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)

    # 打印报告
    print("\n" + "="*60)
    print("DATA AUGMENTATION REPORT")
    print("="*60)
    print(f"Original molecules: {stats['dataset_info']['original_molecules']}")
    print(f"Total SMILES variants: {stats['dataset_info']['total_smiles_variants']}")
    print(f"Total graphs generated: {stats['dataset_info']['total_graphs']}")
    print(f"Total 3D conformers: {stats['dataset_info']['total_conformers']}")
    print(f"Augmentation factor: {stats['dataset_info']['total_smiles_variants'] / stats['dataset_info']['original_molecules']:.1f}x")
    print(f"3D generation success rate: {stats['conformer_stats']['success_rate']:.1f}%")
    print("="*60)

    return stats
```

### 主执行函数

```python
import os
import json

def main():
    """
    主执行函数
    """
    # 路径配置
    base_dir = "/root/private_data/aa_peptide/student"
    csv_path = f"{base_dir}/data/ncaa_peptides/train.csv"
    output_dir = f"{base_dir}/data/augmented"

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print("Starting data augmentation pipeline...")

    # Step 1: SMILES增强
    print("\n[1/4] Augmenting SMILES...")
    augmented_data, failed_smiles = process_dataset_smiles(csv_path, output_dir)
    print(f"✓ Generated {sum(len(d['variants']) for d in augmented_data.values())} SMILES variants")

    # Step 2: 生成2D图
    print("\n[2/4] Generating 2D molecular graphs...")
    graphs, graph_mapping = batch_generate_graphs(augmented_data, output_dir)
    print(f"✓ Generated {len(graphs)} molecular graphs")

    # Step 3: 生成3D构象
    print("\n[3/4] Generating 3D conformers...")
    conformers, failed_3d = batch_generate_conformers(augmented_data, output_dir)
    print(f"✓ Generated conformers for {len(conformers)} molecules")

    # Step 4: 统计验证
    print("\n[4/4] Generating statistics...")
    stats = generate_statistics(augmented_data, graphs, conformers, output_dir)

    # 验证成功标准
    success = True

    if stats['dataset_info']['total_smiles_variants'] < 25000:
        print(f"⚠️ Warning: Only {stats['dataset_info']['total_smiles_variants']} variants (target: 25000+)")
        success = False

    if stats['conformer_stats']['success_rate'] < 85:
        print(f"⚠️ Warning: 3D success rate {stats['conformer_stats']['success_rate']:.1f}% (target: 85%+)")
        success = False

    if success:
        print("\n✅ DATA AUGMENTATION COMPLETED SUCCESSFULLY!")
        return 0
    else:
        print("\n⚠️ DATA AUGMENTATION COMPLETED WITH WARNINGS")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
```

---

## ✅ 验证标准

### 必须满足：
- [ ] 总SMILES变体数 >= 25,000
- [ ] 3D构象生成成功率 > 85%
- [ ] 所有图的原子特征维度 = 9
- [ ] 所有图的边特征维度 = 4
- [ ] 无NaN或Inf值

### 期望达到：
- [ ] 平均每分子5个以上SMILES变体
- [ ] 平均每分子3个以上构象
- [ ] 数据加载时间 < 5分钟

---

## 📊 预期输出示例

```
========================================
DATA AUGMENTATION REPORT
========================================
Original molecules: 6,032
Total SMILES variants: 30,160
Total graphs generated: 30,160
Total 3D conformers: 16,286
Augmentation factor: 5.0x
3D generation success rate: 90.1%
========================================

✅ DATA AUGMENTATION COMPLETED SUCCESSFULLY!
```

---

## ⏱️ 时间估计

| 步骤 | 预计时间 | 说明 |
|------|---------|------|
| SMILES增强 | 30分钟 | 6,032分子 × 5变体 |
| 2D图生成 | 60分钟 | 30,000+图 |
| 3D构象生成 | 90分钟 | 6,032分子 × 3构象 |
| 统计验证 | 10分钟 | 数据质量检查 |
| **总计** | **3-3.5小时** | |

---

## 🔧 依赖包

```bash
pip install rdkit-pypi torch torch-geometric pandas numpy tqdm
```

---

## 🚨 潜在问题与解决

1. **内存不足**：分批处理，每批1000分子
2. **3D生成失败率高**：降低能量阈值或增加尝试次数
3. **SMILES变体重复**：使用set去重
4. **处理速度慢**：使用multiprocessing并行化

---

## 📝 完成后汇报

请在任务完成后提供：
1. statistics.json的内容
2. 任何错误或警告信息
3. 实际运行时间
4. Exit code (0=成功, 1=有警告, 2=失败)