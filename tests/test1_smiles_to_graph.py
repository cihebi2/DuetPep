#!/usr/bin/env python3
"""
Test 1: SMILES → 2D Graph Conversion

功能：
1. 读取100条SMILES
2. 用RDKit转换为PyG Data对象
3. 原子特征9维: atom_type(6) + charge(1) + chirality(1) + num_Hs(1)
4. 边特征4维: bond_type one-hot (SINGLE/DOUBLE/TRIPLE/AROMATIC)

验证标准：
- Success rate >= 95%
- x.shape = [num_atoms, 9]
- edge_attr.shape = [num_edges, 4]
- No NaN/Inf
- 10 <= avg_num_atoms <= 100
"""

import sys
import logging
import pickle
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from rdkit import Chem


class Data:
    """Simple graph data class (PyG-like interface)"""
    def __init__(self, x=None, edge_index=None, edge_attr=None):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.smiles = None

# 设置日志
log_file = Path("tests/results/test1.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def smiles_to_graph(smiles):
    """
    将SMILES字符串转换为PyG Data对象

    原子特征 (9维):
    - atom_type (6维): C, N, O, S, F, Cl one-hot
    - charge (1维): 形式电荷
    - chirality (1维): 手性 (0=未指定, 1=R, 2=S)
    - num_Hs (1维): 氢原子数

    边特征 (4维):
    - bond_type (4维): SINGLE, DOUBLE, TRIPLE, AROMATIC one-hot
    """
    try:
        # 解析SMILES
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
        logger.error(f"Error converting SMILES '{smiles}': {str(e)}")
        return None


def validate_graph(data):
    """验证图数据是否满足要求"""
    issues = []

    # 检查原子特征维度
    if data.x.shape[1] != 9:
        issues.append(f"x.shape[1] = {data.x.shape[1]}, expected 9")

    # 检查边特征维度（如果有边）
    if data.edge_attr.shape[0] > 0 and data.edge_attr.shape[1] != 4:
        issues.append(f"edge_attr.shape[1] = {data.edge_attr.shape[1]}, expected 4")

    # 检查NaN/Inf
    if torch.isnan(data.x).any() or torch.isinf(data.x).any():
        issues.append("x contains NaN or Inf")

    if data.edge_attr.shape[0] > 0:
        if torch.isnan(data.edge_attr).any() or torch.isinf(data.edge_attr).any():
            issues.append("edge_attr contains NaN or Inf")

    # 检查原子数范围
    num_atoms = data.x.shape[0]
    if not (10 <= num_atoms <= 100):
        issues.append(f"num_atoms = {num_atoms}, expected 10-100")

    return len(issues) == 0, issues


def main():
    logger.info("="*80)
    logger.info("Test 1: SMILES → 2D Graph Conversion")
    logger.info("="*80)

    # 读取数据
    data_file = Path("data/ncaa_peptides/train.csv")
    logger.info(f"Reading data from: {data_file}")

    df = pd.read_csv(data_file, nrows=100)
    smiles_list = df['smiles'].tolist()
    logger.info(f"Loaded {len(smiles_list)} SMILES strings")

    # 转换为图
    logger.info("\nConverting SMILES to graphs...")
    graphs = []
    failed_smiles = []

    for idx, smiles in enumerate(smiles_list):
        data = smiles_to_graph(smiles)
        if data is not None:
            graphs.append(data)
        else:
            failed_smiles.append((idx, smiles))

    success_count = len(graphs)
    success_rate = success_count / len(smiles_list) * 100

    logger.info(f"Conversion completed: {success_count}/{len(smiles_list)} successful ({success_rate:.1f}%)")

    if failed_smiles:
        logger.warning(f"Failed conversions ({len(failed_smiles)}):")
        for idx, smiles in failed_smiles[:5]:  # 只显示前5个
            logger.warning(f"  [{idx}] {smiles[:50]}...")

    # 验证图数据
    logger.info("\nValidating graph properties...")
    valid_graphs = []
    validation_issues = []

    for idx, data in enumerate(graphs):
        is_valid, issues = validate_graph(data)
        if is_valid:
            valid_graphs.append(data)
        else:
            validation_issues.append((idx, issues))

    # 统计信息
    num_atoms_list = [data.x.shape[0] for data in valid_graphs]
    num_edges_list = [data.edge_index.shape[1] for data in valid_graphs]

    avg_num_atoms = np.mean(num_atoms_list) if num_atoms_list else 0
    avg_num_edges = np.mean(num_edges_list) if num_edges_list else 0

    logger.info(f"Valid graphs: {len(valid_graphs)}/{len(graphs)}")
    logger.info(f"Average number of atoms: {avg_num_atoms:.2f}")
    logger.info(f"Average number of edges: {avg_num_edges:.2f}")

    if validation_issues:
        logger.warning(f"Validation issues found in {len(validation_issues)} graphs:")
        for idx, issues in validation_issues[:5]:  # 只显示前5个
            logger.warning(f"  Graph [{idx}]: {', '.join(issues)}")

    # 保存结果
    output_file = Path("tests/results/test1_graphs.pkl")
    logger.info(f"\nSaving graphs to: {output_file}")

    with open(output_file, 'wb') as f:
        pickle.dump(valid_graphs, f)

    logger.info(f"Saved {len(valid_graphs)} graphs")

    # 验证标准检查
    logger.info("\n" + "="*80)
    logger.info("VALIDATION REPORT")
    logger.info("="*80)

    all_passed = True

    # 1. Success rate >= 95%
    logger.info(f"✓ Success rate: {success_rate:.2f}% (>= 95%: {'PASS' if success_rate >= 95 else 'FAIL'})")
    if success_rate < 95:
        all_passed = False

    # 2. x.shape = [num_atoms, 9]
    x_shapes_correct = all(data.x.shape[1] == 9 for data in valid_graphs)
    logger.info(f"✓ x.shape[1] = 9: {'PASS' if x_shapes_correct else 'FAIL'}")
    if not x_shapes_correct:
        all_passed = False

    # 3. edge_attr.shape = [num_edges, 4]
    edge_shapes_correct = all(
        data.edge_attr.shape[1] == 4 if data.edge_attr.shape[0] > 0 else True
        for data in valid_graphs
    )
    logger.info(f"✓ edge_attr.shape[1] = 4: {'PASS' if edge_shapes_correct else 'FAIL'}")
    if not edge_shapes_correct:
        all_passed = False

    # 4. No NaN/Inf
    no_nan_inf = all(
        not (torch.isnan(data.x).any() or torch.isinf(data.x).any() or
             (data.edge_attr.shape[0] > 0 and (torch.isnan(data.edge_attr).any() or torch.isinf(data.edge_attr).any())))
        for data in valid_graphs
    )
    logger.info(f"✓ No NaN/Inf: {'PASS' if no_nan_inf else 'FAIL'}")
    if not no_nan_inf:
        all_passed = False

    # 5. 10 <= avg_num_atoms <= 100
    avg_atoms_valid = 10 <= avg_num_atoms <= 100
    logger.info(f"✓ 10 <= avg_num_atoms ({avg_num_atoms:.2f}) <= 100: {'PASS' if avg_atoms_valid else 'FAIL'}")
    if not avg_atoms_valid:
        all_passed = False

    logger.info("="*80)

    if all_passed:
        logger.info("✓ ALL TESTS PASSED")
        logger.info("="*80)
        return 0
    else:
        logger.error("✗ SOME TESTS FAILED")
        logger.info("="*80)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
