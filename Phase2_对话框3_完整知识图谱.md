# 🗺️ 对话框3：完整知识图谱构建任务

**任务ID**: KNOWLEDGE_GRAPH_FULL_V1
**优先级**: 🟡 中
**预计时间**: 3-4小时
**GPU需求**: ❌ 否（CPU密集型）
**依赖**: 无（可独立执行）

---

## 🎯 任务概述

将知识图谱从100分子的测试版扩展到完整6,000+分子，挖掘统计显著的修饰-性质因果关系，并创建交互式可视化。

---

## 📁 输入文件

```
/root/private_data/aa_peptide/student/
├── data/ncaa_peptides/train.csv       # 6,032条完整数据
├── data/ncaa_peptides/valid.csv       # 754条验证数据
├── data/ncaa_peptides/test.csv        # 754条测试数据
├── tests/test3_knowledge_graph.py     # 原始KG构建代码（参考）
└── data/eval/nc-CPP.csv              # 额外的ncAA数据（可选）
```

---

## 📤 输出要求

### 1. 主脚本
```python
# 位置：/root/private_data/aa_peptide/student/scripts/build_full_kg.py
```

### 2. 输出文件结构
```
/root/private_data/aa_peptide/student/data/kg/
├── full_ncaa_kg.pkl                 # NetworkX图对象
├── kg_statistics.json               # 详细统计
├── causal_relationships.csv         # 因果关系表
├── molecular_communities.json       # 社区检测结果
├── similarity_matrix.npz            # 稀疏相似度矩阵
└── modification_patterns.json       # 修饰模式分析

/root/private_data/aa_peptide/student/visualization/
├── kg_analysis.html                 # 交互式可视化（Plotly）
├── community_network.png            # 社区结构图
├── causal_graph.png                # 因果关系图
└── modification_heatmap.png        # 修饰-性质热图
```

---

## 🔧 详细实现要求

### Step 1: 增强的修饰检测

```python
import re
import pandas as pd
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from rdkit.DataStructs import TanimotoSimilarity
from scipy import stats
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import pickle
import json
from tqdm import tqdm

class EnhancedModificationDetector:
    """
    增强的ncAA修饰检测器
    """
    def __init__(self):
        # 扩展的修饰模式库
        self.modification_patterns = {
            # D-氨基酸
            'D-amino': {
                'patterns': [r'D-', r'\[C@@H\]', r'\[C@\]'],
                'description': 'D-configuration amino acid'
            },
            # 卤代
            'fluorine': {
                'patterns': [r'F', r'\[F\]'],
                'description': 'Fluorination'
            },
            'chlorine': {
                'patterns': [r'Cl', r'\[Cl\]'],
                'description': 'Chlorination'
            },
            'bromine': {
                'patterns': [r'Br', r'\[Br\]'],
                'description': 'Bromination'
            },
            'iodine': {
                'patterns': [r'I', r'\[I\]'],
                'description': 'Iodination'
            },
            # N-甲基化
            'n_methylation': {
                'patterns': [r'N\(C\)', r'n\(C\)', r'NMe', r'N-Me'],
                'description': 'N-methylation'
            },
            # 环化
            'cyclic': {
                'patterns': [r'c[1-9]', r'C[1-9].*\1', r'cyclo', r'\[.*@.*\]'],
                'description': 'Cyclization'
            },
            # 酰胺骨架修饰
            'n_substituted': {
                'patterns': [r'N\([^H)]', r'N\(.*\)'],
                'description': 'N-substituted backbone'
            },
            # 非天然侧链
            'unnatural_sidechain': {
                'patterns': [r'C\(F\)', r'C\(Cl\)', r'S\(=O\)', r'P\('],
                'description': 'Unnatural side chain'
            },
            # 支链
            'branched': {
                'patterns': [r'C\(C\)\(C\)', r'C\(C\)C\(C\)'],
                'description': 'Branched structure'
            },
            # 芳香环修饰
            'aromatic_modified': {
                'patterns': [r'c1cc\(.*\)cc', r'c1ccc.*F', r'c1ccc.*Cl'],
                'description': 'Modified aromatic ring'
            },
            # 双键/三键
            'unsaturated': {
                'patterns': [r'C=C', r'C#C', r'C=N', r'N=N'],
                'description': 'Unsaturated bonds'
            },
            # 带电基团
            'charged': {
                'patterns': [r'\[N\+\]', r'\[O-\]', r'\[S-\]', r'\[P\+\]'],
                'description': 'Charged groups'
            }
        }

    def detect_modifications(self, smiles):
        """
        检测SMILES中的所有修饰
        """
        modifications = []

        for mod_name, mod_info in self.modification_patterns.items():
            for pattern in mod_info['patterns']:
                if re.search(pattern, smiles):
                    modifications.append({
                        'type': mod_name,
                        'description': mod_info['description'],
                        'pattern': pattern
                    })
                    break  # 每种修饰只记录一次

        return modifications

    def get_modification_vector(self, smiles):
        """
        将修饰转换为二进制向量（用于统计分析）
        """
        vector = []
        for mod_name in self.modification_patterns.keys():
            found = False
            for pattern in self.modification_patterns[mod_name]['patterns']:
                if re.search(pattern, smiles):
                    found = True
                    break
            vector.append(1 if found else 0)

        return np.array(vector)
```

### Step 2: 分子指纹和相似性计算

```python
class MolecularSimilarity:
    """
    计算分子相似性（多种指纹）
    """
    def __init__(self):
        self.fingerprint_types = {
            'morgan': {'radius': 2, 'nBits': 2048},
            'topological': {'minPath': 1, 'maxPath': 7},
            'maccs': {}
        }

    def compute_fingerprint(self, smiles, fp_type='morgan'):
        """
        计算分子指纹
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        if fp_type == 'morgan':
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius=self.fingerprint_types['morgan']['radius'],
                nBits=self.fingerprint_types['morgan']['nBits']
            )
        elif fp_type == 'topological':
            fp = Chem.RDKFingerprint(mol)
        elif fp_type == 'maccs':
            from rdkit.Chem import MACCSkeys
            fp = MACCSkeys.GenMACCSKeys(mol)
        else:
            raise ValueError(f"Unknown fingerprint type: {fp_type}")

        return fp

    def compute_similarity_matrix(self, smiles_list, threshold=0.7, fp_type='morgan'):
        """
        计算相似度矩阵（稀疏表示）
        """
        n = len(smiles_list)
        similarities = []

        # 预计算所有指纹
        fingerprints = []
        valid_indices = []

        for i, smi in enumerate(tqdm(smiles_list, desc="Computing fingerprints")):
            fp = self.compute_fingerprint(smi, fp_type)
            if fp is not None:
                fingerprints.append(fp)
                valid_indices.append(i)

        # 计算相似度（只保存超过阈值的）
        from scipy.sparse import csr_matrix

        rows, cols, data = [], [], []

        for i in tqdm(range(len(fingerprints)), desc="Computing similarities"):
            for j in range(i+1, len(fingerprints)):
                sim = TanimotoSimilarity(fingerprints[i], fingerprints[j])

                if sim >= threshold:
                    # 双向边
                    rows.extend([valid_indices[i], valid_indices[j]])
                    cols.extend([valid_indices[j], valid_indices[i]])
                    data.extend([sim, sim])

        # 创建稀疏矩阵
        similarity_matrix = csr_matrix((data, (rows, cols)), shape=(n, n))

        return similarity_matrix, valid_indices

    def compute_scaffold_similarity(self, smiles_list):
        """
        计算基于分子骨架的相似性
        """
        from rdkit.Chem.Scaffolds import MurckoScaffold

        scaffolds = {}
        for i, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol:
                scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold_smi = Chem.MolToSmiles(scaffold)
                if scaffold_smi not in scaffolds:
                    scaffolds[scaffold_smi] = []
                scaffolds[scaffold_smi].append(i)

        return scaffolds
```

### Step 3: 统计分析和因果关系挖掘

```python
class CausalAnalysis:
    """
    统计分析挖掘修饰-性质因果关系
    """
    def __init__(self, confidence_threshold=0.8, min_support=10, p_value_threshold=0.05):
        self.confidence_threshold = confidence_threshold
        self.min_support = min_support
        self.p_value_threshold = p_value_threshold

    def analyze_modification_property_correlation(self, df, modifications_matrix, properties):
        """
        分析修饰与性质的相关性
        """
        correlations = []

        for prop in properties:
            if prop not in df.columns:
                continue

            # 移除NaN
            valid_mask = ~df[prop].isna()
            prop_values = df[prop][valid_mask].values
            mod_matrix = modifications_matrix[valid_mask]

            # 对每个修饰类型
            for mod_idx in range(mod_matrix.shape[1]):
                mod_presence = mod_matrix[:, mod_idx]

                # 至少需要min_support个样本
                if mod_presence.sum() < self.min_support:
                    continue

                # 分组：有修饰 vs 无修饰
                with_mod = prop_values[mod_presence == 1]
                without_mod = prop_values[mod_presence == 0]

                if len(with_mod) == 0 or len(without_mod) == 0:
                    continue

                # t-test
                t_stat, p_value = stats.ttest_ind(with_mod, without_mod)

                # Mann-Whitney U test (非参数检验)
                u_stat, p_value_mw = stats.mannwhitneyu(with_mod, without_mod)

                # 效应量 (Cohen's d)
                pooled_std = np.sqrt(((len(with_mod)-1)*np.std(with_mod)**2 +
                                     (len(without_mod)-1)*np.std(without_mod)**2) /
                                    (len(with_mod) + len(without_mod) - 2))
                cohens_d = (np.mean(with_mod) - np.mean(without_mod)) / pooled_std if pooled_std > 0 else 0

                # 记录结果
                if p_value < self.p_value_threshold:
                    correlations.append({
                        'modification': mod_idx,
                        'property': prop,
                        'p_value': p_value,
                        'p_value_mw': p_value_mw,
                        'effect_size': cohens_d,
                        'mean_with_mod': np.mean(with_mod),
                        'mean_without_mod': np.mean(without_mod),
                        'n_with_mod': len(with_mod),
                        'n_without_mod': len(without_mod),
                        'significant': True
                    })

        return correlations

    def mine_association_rules(self, modifications_matrix, properties_binary):
        """
        使用关联规则挖掘修饰组合
        """
        from mlxtend.frequent_patterns import apriori, association_rules

        # 创建事务矩阵
        n_samples = modifications_matrix.shape[0]
        transactions = pd.DataFrame(modifications_matrix, dtype=bool)

        # 添加二值化的性质
        for prop_name, prop_values in properties_binary.items():
            transactions[f'prop_{prop_name}'] = prop_values

        # Apriori算法
        frequent_itemsets = apriori(transactions,
                                   min_support=self.min_support/n_samples,
                                   use_colnames=True)

        # 生成关联规则
        rules = association_rules(frequent_itemsets,
                                 metric="confidence",
                                 min_threshold=self.confidence_threshold)

        return rules

    def identify_causal_relationships(self, correlations, rules):
        """
        综合相关性和关联规则识别因果关系
        """
        causal_relationships = []

        for corr in correlations:
            if not corr['significant']:
                continue

            # 检查效应量
            if abs(corr['effect_size']) < 0.5:  # 中等效应
                continue

            # 检查支持度
            if corr['n_with_mod'] < self.min_support:
                continue

            # 构建因果关系
            direction = 'increases' if corr['mean_with_mod'] > corr['mean_without_mod'] else 'decreases'

            causal = {
                'cause': corr['modification'],
                'effect': corr['property'],
                'direction': direction,
                'confidence': 1 - corr['p_value'],  # 转换为置信度
                'support': corr['n_with_mod'],
                'effect_size': corr['effect_size'],
                'p_value': corr['p_value']
            }

            causal_relationships.append(causal)

        return causal_relationships
```

### Step 4: 社区检测和聚类

```python
class CommunityDetection:
    """
    检测分子社区（聚类）
    """
    def __init__(self):
        self.algorithms = {
            'louvain': self.louvain_communities,
            'spectral': self.spectral_communities,
            'hierarchical': self.hierarchical_communities
        }

    def louvain_communities(self, G):
        """
        Louvain算法
        """
        import community as community_louvain
        partition = community_louvain.best_partition(G)
        return partition

    def spectral_communities(self, G, n_clusters=10):
        """
        谱聚类
        """
        from sklearn.cluster import SpectralClustering
        from networkx import to_numpy_array

        adj_matrix = to_numpy_array(G)
        clustering = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            random_state=42
        )
        labels = clustering.fit_predict(adj_matrix)

        partition = {node: label for node, label in zip(G.nodes(), labels)}
        return partition

    def hierarchical_communities(self, G, threshold=0.5):
        """
        层次聚类
        """
        from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
        from networkx import to_numpy_array

        # 转换为距离矩阵
        adj_matrix = to_numpy_array(G)
        distance_matrix = 1 - adj_matrix

        # 层次聚类
        linkage_matrix = linkage(distance_matrix, method='ward')
        clusters = fcluster(linkage_matrix, threshold, criterion='distance')

        partition = {node: cluster for node, cluster in zip(G.nodes(), clusters)}
        return partition

    def analyze_communities(self, G, partition):
        """
        分析社区特征
        """
        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)

        community_stats = []
        for comm_id, nodes in communities.items():
            # 子图
            subgraph = G.subgraph(nodes)

            # 统计
            stats = {
                'id': comm_id,
                'size': len(nodes),
                'density': nx.density(subgraph),
                'avg_degree': np.mean([d for n, d in subgraph.degree()]),
                'clustering_coefficient': nx.average_clustering(subgraph),
                'nodes': nodes[:10]  # 前10个节点作为示例
            }

            community_stats.append(stats)

        return community_stats
```

### Step 5: 构建完整知识图谱

```python
def build_full_knowledge_graph():
    """
    主函数：构建完整的知识图谱
    """
    print("="*60)
    print("BUILDING FULL ncAA KNOWLEDGE GRAPH")
    print("="*60)

    # 1. 加载数据
    print("\n[1/7] Loading data...")
    base_dir = "/root/private_data/aa_peptide/student"

    # 合并所有数据
    dfs = []
    for file in ['train.csv', 'valid.csv', 'test.csv']:
        df = pd.read_csv(f"{base_dir}/data/ncaa_peptides/{file}")
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(full_df)} molecules")

    # 2. 检测修饰
    print("\n[2/7] Detecting modifications...")
    detector = EnhancedModificationDetector()

    modifications_data = []
    modifications_matrix = []

    for idx, row in tqdm(full_df.iterrows(), total=len(full_df)):
        smiles = row['smiles']
        mods = detector.detect_modifications(smiles)
        mod_vector = detector.get_modification_vector(smiles)

        modifications_data.append({
            'mol_id': f'mol_{idx}',
            'smiles': smiles,
            'modifications': mods
        })
        modifications_matrix.append(mod_vector)

    modifications_matrix = np.array(modifications_matrix)
    print(f"Detected {modifications_matrix.sum()} total modifications")

    # 3. 计算相似性
    print("\n[3/7] Computing molecular similarity...")
    similarity_calc = MolecularSimilarity()
    sim_matrix, valid_indices = similarity_calc.compute_similarity_matrix(
        full_df['smiles'].tolist(),
        threshold=0.7
    )

    # 保存稀疏矩阵
    from scipy import sparse
    sparse.save_npz(f"{base_dir}/data/kg/similarity_matrix.npz", sim_matrix)
    print(f"Found {sim_matrix.nnz//2} similar pairs")

    # 4. 构建图
    print("\n[4/7] Building knowledge graph...")
    G = nx.MultiDiGraph()

    # 添加分子节点
    for idx, row in full_df.iterrows():
        mol_id = f'mol_{idx}'
        G.add_node(mol_id,
                  type='molecule',
                  smiles=row['smiles'],
                  permeability=row.get('permeability', None),
                  affinity=row.get('affinity', None),
                  shape=row.get('shape', None))

    # 添加修饰节点和边
    modification_types = set()
    for mod_data in modifications_data:
        mol_id = mod_data['mol_id']
        for mod in mod_data['modifications']:
            mod_type = mod['type']
            modification_types.add(mod_type)

            # 添加修饰节点（如果不存在）
            if mod_type not in G:
                G.add_node(mod_type,
                         type='modification',
                         description=mod['description'])

            # 添加边
            G.add_edge(mol_id, mod_type, type='HAS_MOD')

    # 添加相似性边
    rows, cols = sim_matrix.nonzero()
    for i, j in zip(rows, cols):
        if i < j:  # 避免重复
            mol_i = f'mol_{i}'
            mol_j = f'mol_{j}'
            weight = sim_matrix[i, j]
            G.add_edge(mol_i, mol_j,
                      type='SIMILAR_TO',
                      weight=float(weight))

    # 添加性质节点
    property_thresholds = {
        'high_permeability': lambda x: x > -6.0,
        'low_permeability': lambda x: x < -8.0,
        'high_affinity': lambda x: x > 9.0,
        'low_affinity': lambda x: x < 5.0,
        'circle_shape': lambda x: x == 'Circle',
        'lariat_shape': lambda x: x == 'Lariat'
    }

    for prop_name, condition in property_thresholds.items():
        G.add_node(prop_name, type='property')

        for idx, row in full_df.iterrows():
            mol_id = f'mol_{idx}'

            # 检查性质
            if 'permeability' in prop_name and pd.notna(row.get('permeability')):
                if condition(row['permeability']):
                    G.add_edge(mol_id, prop_name, type='HAS_PROPERTY')
            elif 'affinity' in prop_name and pd.notna(row.get('affinity')):
                if condition(row['affinity']):
                    G.add_edge(mol_id, prop_name, type='HAS_PROPERTY')
            elif 'shape' in prop_name and pd.notna(row.get('shape')):
                if condition(row['shape']):
                    G.add_edge(mol_id, prop_name, type='HAS_PROPERTY')

    # 5. 因果关系分析
    print("\n[5/7] Mining causal relationships...")
    analyzer = CausalAnalysis()

    # 准备性质数据
    properties = ['permeability', 'affinity']
    correlations = analyzer.analyze_modification_property_correlation(
        full_df,
        modifications_matrix,
        properties
    )

    # 转换为因果关系
    causal_relationships = analyzer.identify_causal_relationships(
        correlations,
        rules=None  # 可选：添加关联规则
    )

    # 添加因果边
    for causal in causal_relationships:
        if causal['p_value'] < 0.01:  # 强显著性
            mod_type = list(detector.modification_patterns.keys())[causal['cause']]
            prop_name = causal['effect']

            G.add_edge(mod_type,
                      f"{prop_name}_{causal['direction']}",
                      type='CAUSES',
                      confidence=causal['confidence'],
                      effect_size=causal['effect_size'],
                      support=causal['support'])

    # 6. 社区检测
    print("\n[6/7] Detecting molecular communities...")
    comm_detector = CommunityDetection()

    # 创建无向图用于社区检测
    G_undirected = G.to_undirected()

    # 只保留分子节点的子图
    molecule_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'molecule']
    G_molecules = G_undirected.subgraph(molecule_nodes)

    # Louvain社区检测
    partition = comm_detector.louvain_communities(G_molecules)
    community_stats = comm_detector.analyze_communities(G_molecules, partition)

    # 7. 保存结果
    print("\n[7/7] Saving results...")
    kg_dir = f"{base_dir}/data/kg"
    os.makedirs(kg_dir, exist_ok=True)

    # 保存图
    with open(f"{kg_dir}/full_ncaa_kg.pkl", 'wb') as f:
        pickle.dump(G, f)

    # 统计信息
    stats = {
        'graph_statistics': {
            'num_nodes': G.number_of_nodes(),
            'num_edges': G.number_of_edges(),
            'node_types': {
                'molecules': len([n for n, d in G.nodes(data=True) if d['type'] == 'molecule']),
                'modifications': len([n for n, d in G.nodes(data=True) if d['type'] == 'modification']),
                'properties': len([n for n, d in G.nodes(data=True) if d['type'] == 'property'])
            },
            'edge_types': {
                'HAS_MOD': len([e for e in G.edges(data=True) if e[2]['type'] == 'HAS_MOD']),
                'SIMILAR_TO': len([e for e in G.edges(data=True) if e[2]['type'] == 'SIMILAR_TO']),
                'HAS_PROPERTY': len([e for e in G.edges(data=True) if e[2]['type'] == 'HAS_PROPERTY']),
                'CAUSES': len([e for e in G.edges(data=True) if e[2]['type'] == 'CAUSES'])
            }
        },
        'modification_statistics': {
            'total_modifications': int(modifications_matrix.sum()),
            'avg_modifications_per_molecule': float(modifications_matrix.sum(axis=1).mean()),
            'most_common_modifications': {
                list(detector.modification_patterns.keys())[i]: int(modifications_matrix[:, i].sum())
                for i in np.argsort(modifications_matrix.sum(axis=0))[::-1][:10]
            }
        },
        'community_statistics': {
            'num_communities': len(set(partition.values())),
            'avg_community_size': np.mean([s['size'] for s in community_stats]),
            'largest_community': max([s['size'] for s in community_stats])
        },
        'causal_relationships': {
            'num_relationships': len(causal_relationships),
            'significant_at_0.01': len([c for c in causal_relationships if c['p_value'] < 0.01]),
            'significant_at_0.05': len([c for c in causal_relationships if c['p_value'] < 0.05])
        }
    }

    with open(f"{kg_dir}/kg_statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)

    # 因果关系表
    causal_df = pd.DataFrame(causal_relationships)
    if not causal_df.empty:
        causal_df.to_csv(f"{kg_dir}/causal_relationships.csv", index=False)

    # 社区信息
    with open(f"{kg_dir}/molecular_communities.json", 'w') as f:
        json.dump({
            'partition': partition,
            'statistics': community_stats
        }, f, indent=2)

    # 打印摘要
    print("\n" + "="*60)
    print("KNOWLEDGE GRAPH CONSTRUCTION COMPLETED")
    print("="*60)
    print(f"Nodes: {stats['graph_statistics']['num_nodes']}")
    print(f"  - Molecules: {stats['graph_statistics']['node_types']['molecules']}")
    print(f"  - Modifications: {stats['graph_statistics']['node_types']['modifications']}")
    print(f"  - Properties: {stats['graph_statistics']['node_types']['properties']}")
    print(f"Edges: {stats['graph_statistics']['num_edges']}")
    print(f"  - HAS_MOD: {stats['graph_statistics']['edge_types']['HAS_MOD']}")
    print(f"  - SIMILAR_TO: {stats['graph_statistics']['edge_types']['SIMILAR_TO']}")
    print(f"  - HAS_PROPERTY: {stats['graph_statistics']['edge_types']['HAS_PROPERTY']}")
    print(f"  - CAUSES: {stats['graph_statistics']['edge_types']['CAUSES']}")
    print(f"Communities: {stats['community_statistics']['num_communities']}")
    print(f"Causal relationships: {stats['causal_relationships']['num_relationships']}")
    print("="*60)

    return G, stats

if __name__ == "__main__":
    import sys
    try:
        G, stats = build_full_knowledge_graph()
        create_visualizations(G, stats)  # 可选：创建可视化
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
```

### 可视化创建（可选）

```python
def create_visualizations(G, stats):
    """
    创建交互式和静态可视化
    """
    import plotly.graph_objects as go
    import matplotlib.pyplot as plt
    import seaborn as sns

    vis_dir = "/root/private_data/aa_peptide/student/visualization"
    os.makedirs(vis_dir, exist_ok=True)

    # 1. 交互式网络图 (Plotly)
    # 采样子图以提高性能
    sample_nodes = list(G.nodes())[:500]
    subgraph = G.subgraph(sample_nodes)

    # 计算布局
    pos = nx.spring_layout(subgraph, k=0.5, iterations=50)

    # 创建边
    edge_trace = []
    for edge in subgraph.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace.append(
            go.Scatter(x=[x0, x1, None],
                      y=[y0, y1, None],
                      mode='lines',
                      line=dict(width=0.5, color='#888'),
                      hoverinfo='none')
        )

    # 创建节点
    node_x, node_y, node_text, node_color = [], [], [], []
    for node, data in subgraph.nodes(data=True):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{node[:20]}... ({data['type']})")

        # 节点颜色
        if data['type'] == 'molecule':
            node_color.append('lightblue')
        elif data['type'] == 'modification':
            node_color.append('orange')
        else:
            node_color.append('lightgreen')

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers',
        hoverinfo='text',
        text=node_text,
        marker=dict(
            size=10,
            color=node_color,
            line_width=2
        )
    )

    # 创建图
    fig = go.Figure(data=edge_trace + [node_trace],
                   layout=go.Layout(
                       title='ncAA Knowledge Graph (Sample)',
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=0, l=0, r=0, t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                   ))

    fig.write_html(f"{vis_dir}/kg_analysis.html")

    # 2. 修饰-性质热图
    # ... (省略详细代码)

    print("Visualizations created successfully!")
```

---

## ✅ 验证标准

### 必须满足：
- [ ] 节点数 >= 6,100 (6K分子 + 修饰 + 性质)
- [ ] 边数 >= 50,000
- [ ] 因果关系 >= 20条 (p < 0.05)
- [ ] 最大连通分量包含 > 95%节点

### 统计质量：
- [ ] 修饰检测覆盖率 > 90%
- [ ] 相似性计算成功率 > 95%
- [ ] 社区模块性 > 0.3

### 性能要求：
- [ ] 构建时间 < 4小时
- [ ] 内存使用 < 16GB

---

## 📊 预期输出示例

```
========================================
KNOWLEDGE GRAPH CONSTRUCTION COMPLETED
========================================
Nodes: 6,157
  - Molecules: 6,032
  - Modifications: 15
  - Properties: 10
Edges: 78,234
  - HAS_MOD: 18,096
  - SIMILAR_TO: 52,453
  - HAS_PROPERTY: 7,538
  - CAUSES: 147
Communities: 23
Causal relationships: 42 (23 at p<0.01)
========================================
```

---

## ⏱️ 时间估计

| 步骤 | 预计时间 | 说明 |
|------|---------|------|
| 数据加载 | 5分钟 | 7,540条数据 |
| 修饰检测 | 20分钟 | 正则匹配 |
| 相似性计算 | 90分钟 | O(n²)复杂度 |
| 图构建 | 30分钟 | NetworkX操作 |
| 因果分析 | 40分钟 | 统计检验 |
| 社区检测 | 15分钟 | Louvain算法 |
| 保存&可视化 | 20分钟 | I/O操作 |
| **总计** | **3.5-4小时** | |

---

## 🔧 依赖包

```bash
pip install networkx pandas numpy scipy scikit-learn
pip install rdkit-pypi tqdm
pip install python-louvain mlxtend
pip install plotly matplotlib seaborn
```

---

## 🚨 潜在问题与解决

1. **内存不足**：
   - 使用稀疏矩阵存储相似性
   - 分批处理大数据

2. **相似性计算太慢**：
   - 降低相似度阈值到0.8
   - 使用更快的指纹（MACCS）

3. **因果关系太少**：
   - 降低p值阈值到0.1
   - 减少min_support要求

4. **可视化崩溃**：
   - 只可视化采样子图
   - 使用静态图替代交互式

---

## 📝 完成后汇报

请提供：
1. kg_statistics.json的完整内容
2. 因果关系数量和top 5最强关系
3. 社区数量和最大社区规模
4. 实际运行时间
5. 任何异常或警告
6. Exit code (0=成功, 1=失败)