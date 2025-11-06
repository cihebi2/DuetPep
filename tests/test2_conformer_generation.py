#!/usr/bin/env python3
"""
测试2: 3D Conformer Generation
使用RDKit ETKDG v3生成3D构象并进行MMFF力场优化
"""

import sys
import logging
from pathlib import Path
import pandas as pd
import pickle
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from typing import Dict, List, Tuple, Optional

# 设置日志
LOG_FILE = Path(__file__).parent / "results" / "test2.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def generate_3d_conformer(smiles: str, mol_id: int) -> Optional[Dict]:
    """
    为单个分子生成3D构象

    Args:
        smiles: SMILES字符串
        mol_id: 分子ID

    Returns:
        包含坐标、能量等信息的字典，失败返回None
    """
    try:
        # 解析SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Molecule {mol_id}: Invalid SMILES - {smiles[:50]}")
            return None

        # 添加氢原子
        mol = Chem.AddHs(mol)
        num_atoms = mol.GetNumAtoms()

        # 使用ETKDG v3生成3D构象
        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        # 嵌入分子
        embed_result = AllChem.EmbedMolecule(mol, params)
        if embed_result == -1:
            logger.warning(f"Molecule {mol_id}: Failed to embed molecule")
            return None

        # MMFF力场优化
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is None:
            logger.warning(f"Molecule {mol_id}: Failed to get MMFF properties")
            return None

        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        if ff is None:
            logger.warning(f"Molecule {mol_id}: Failed to create force field")
            return None

        # 优化
        converged = ff.Minimize(maxIts=500)
        energy = ff.CalcEnergy()

        # 提取坐标
        conf = mol.GetConformer()
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(num_atoms)])

        # 计算最小原子间距离
        min_distance = calculate_min_atom_distance(coords)

        result = {
            'mol_id': mol_id,
            'smiles': smiles,
            'num_atoms': num_atoms,
            'coords': coords,
            'energy': energy,
            'converged': converged == 0,
            'min_distance': min_distance,
            'success': True
        }

        logger.info(f"Molecule {mol_id}: Success - {num_atoms} atoms, "
                   f"Energy={energy:.2f} kcal/mol, Min_dist={min_distance:.3f} Å")

        return result

    except Exception as e:
        logger.error(f"Molecule {mol_id}: Error - {str(e)}")
        return None


def calculate_min_atom_distance(coords: np.ndarray) -> float:
    """
    计算原子间的最小距离

    Args:
        coords: 原子坐标数组 [num_atoms, 3]

    Returns:
        最小原子间距离（埃）
    """
    num_atoms = coords.shape[0]
    min_dist = float('inf')

    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            dist = np.linalg.norm(coords[i] - coords[j])
            min_dist = min(min_dist, dist)

    return min_dist


def validate_results(results: List[Dict]) -> Tuple[bool, Dict]:
    """
    验证生成的构象是否符合标准

    Args:
        results: 结果列表

    Returns:
        (是否通过, 验证统计信息)
    """
    total = len(results)
    successful = [r for r in results if r is not None]
    num_success = len(successful)

    success_rate = (num_success / total * 100) if total > 0 else 0

    # 检查每个成功的结果
    valid_coords = []
    valid_energy = []
    valid_distance = []

    for res in successful:
        # 验证坐标形状
        coords_valid = (res['coords'].shape == (res['num_atoms'], 3))
        valid_coords.append(coords_valid)

        # 验证能量
        energy_valid = (res['energy'] < 500)
        valid_energy.append(energy_valid)

        # 验证最小距离
        distance_valid = (res['min_distance'] > 0.5)
        valid_distance.append(distance_valid)

    stats = {
        'total': total,
        'successful': num_success,
        'success_rate': success_rate,
        'coords_valid_rate': (sum(valid_coords) / num_success * 100) if num_success > 0 else 0,
        'energy_valid_rate': (sum(valid_energy) / num_success * 100) if num_success > 0 else 0,
        'distance_valid_rate': (sum(valid_distance) / num_success * 100) if num_success > 0 else 0,
        'avg_energy': np.mean([r['energy'] for r in successful]) if successful else 0,
        'avg_min_distance': np.mean([r['min_distance'] for r in successful]) if successful else 0,
        'avg_num_atoms': np.mean([r['num_atoms'] for r in successful]) if successful else 0,
    }

    # 判断是否通过
    passed = (
        success_rate >= 85 and
        stats['coords_valid_rate'] == 100 and
        stats['energy_valid_rate'] == 100 and
        stats['distance_valid_rate'] == 100
    )

    return passed, stats


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("测试2: 3D Conformer Generation")
    logger.info("=" * 80)

    # 读取数据
    data_file = Path(__file__).parent.parent / "data" / "ncaa_peptides" / "train.csv"
    logger.info(f"Reading data from: {data_file}")

    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1

    df = pd.read_csv(data_file)
    smiles_list = df['smiles'].tolist()[:100]  # 只处理前100条
    logger.info(f"Loaded {len(smiles_list)} SMILES strings")

    # 生成3D构象
    logger.info("\n" + "=" * 80)
    logger.info("Generating 3D conformers...")
    logger.info("=" * 80)

    results = []
    for idx, smiles in enumerate(smiles_list):
        result = generate_3d_conformer(smiles, idx)
        results.append(result)

    # 保存结果
    output_file = Path(__file__).parent / "results" / "test2_conformers.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(results, f)
    logger.info(f"\nResults saved to: {output_file}")

    # 验证结果
    logger.info("\n" + "=" * 80)
    logger.info("Validation Report")
    logger.info("=" * 80)

    passed, stats = validate_results(results)

    logger.info(f"\n{'Metric':<30} {'Value':>15} {'Status':>10}")
    logger.info("-" * 60)
    logger.info(f"{'Total molecules':<30} {stats['total']:>15d}")
    logger.info(f"{'Successful':<30} {stats['successful']:>15d}")
    logger.info(f"{'Success rate':<30} {stats['success_rate']:>14.1f}% {'✓' if stats['success_rate'] >= 85 else '✗':>10}")
    logger.info(f"{'Coords valid rate':<30} {stats['coords_valid_rate']:>14.1f}% {'✓' if stats['coords_valid_rate'] == 100 else '✗':>10}")
    logger.info(f"{'Energy valid rate':<30} {stats['energy_valid_rate']:>14.1f}% {'✓' if stats['energy_valid_rate'] == 100 else '✗':>10}")
    logger.info(f"{'Distance valid rate':<30} {stats['distance_valid_rate']:>14.1f}% {'✓' if stats['distance_valid_rate'] == 100 else '✗':>10}")
    logger.info("-" * 60)
    logger.info(f"{'Average energy':<30} {stats['avg_energy']:>12.2f} kcal/mol")
    logger.info(f"{'Average min distance':<30} {stats['avg_min_distance']:>14.3f} Å")
    logger.info(f"{'Average num atoms':<30} {stats['avg_num_atoms']:>14.1f}")
    logger.info("=" * 80)

    if passed:
        logger.info("\n✓ TEST PASSED - All validation criteria met")
        logger.info("=" * 80)
        return 0
    else:
        logger.error("\n✗ TEST FAILED - Some validation criteria not met")
        logger.error("=" * 80)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
