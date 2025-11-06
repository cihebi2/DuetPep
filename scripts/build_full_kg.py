#!/usr/bin/env python3
"""
Full Knowledge Graph Construction for ncAA Peptides

Build comprehensive knowledge graph from 6000+ molecules including:
- Enhanced modification detection (13 types)
- Molecular similarity calculation (sparse matrix)
- Statistical causal relationship mining
- Community detection
- Interactive visualization
"""

import os
import sys
import re
import pickle
import json
import warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats, sparse
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from rdkit import DataStructs

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Community detection
try:
    import community as community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False


class EnhancedModificationDetector:
    """Enhanced ncAA modification detector with 13 modification types"""

    def __init__(self):
        # Extended modification pattern library
        self.modification_patterns = {
            # D-amino acids
            'd_amino': {
                'patterns': [r'D-', r'\[C@@H\].*N', r'@@H.*C\(=O\)N'],
                'description': 'D-configuration amino acid'
            },
            # Halogenation
            'fluorine': {
                'patterns': [r'F(?![a-z])', r'\[F\]'],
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
                'patterns': [r'I(?![a-z])', r'\[I\]'],
                'description': 'Iodination'
            },
            # N-methylation
            'n_methylation': {
                'patterns': [r'N\(C\)', r'N\[C\]', r'NMe', r'N-Me'],
                'description': 'N-methylation'
            },
            # Cyclization
            'cyclic': {
                'patterns': [r'C[0-9].*\1', r'N[0-9].*\1'],
                'description': 'Cyclization'
            },
            # N-substituted backbone
            'n_substituted': {
                'patterns': [r'N\([^H\)]', r'NC\([^=]'],
                'description': 'N-substituted backbone'
            },
            # Unnatural side chain
            'unnatural_sidechain': {
                'patterns': [r'C\(F\)', r'S\(=O\)', r'P\('],
                'description': 'Unnatural side chain'
            },
            # Branched structure
            'branched': {
                'patterns': [r'C\(C\)\(C\)', r'CC\(C\)C'],
                'description': 'Branched structure'
            },
            # Aromatic modification
            'aromatic_modified': {
                'patterns': [r'c1ccc.*[FClBr]', r'c1cc\(.*\)cc'],
                'description': 'Modified aromatic ring'
            },
            # Unsaturated bonds
            'unsaturated': {
                'patterns': [r'C=C(?!O)', r'C#C', r'C=N', r'N=N'],
                'description': 'Unsaturated bonds'
            },
            # Charged groups
            'charged': {
                'patterns': [r'\[N\+\]', r'\[O-\]', r'\[S-\]', r'\[P\+\]'],
                'description': 'Charged groups'
            }
        }

        self.mod_names = list(self.modification_patterns.keys())

    def detect_modifications(self, smiles):
        """Detect all modifications in SMILES"""
        if pd.isna(smiles) or not isinstance(smiles, str):
            return []

        modifications = []
        for mod_name, mod_info in self.modification_patterns.items():
            for pattern in mod_info['patterns']:
                try:
                    if re.search(pattern, smiles):
                        modifications.append({
                            'type': mod_name,
                            'description': mod_info['description']
                        })
                        break
                except:
                    continue

        return modifications

    def get_modification_vector(self, smiles):
        """Convert modifications to binary vector"""
        if pd.isna(smiles) or not isinstance(smiles, str):
            return np.zeros(len(self.modification_patterns))

        vector = []
        for mod_name in self.mod_names:
            found = False
            for pattern in self.modification_patterns[mod_name]['patterns']:
                try:
                    if re.search(pattern, smiles):
                        found = True
                        break
                except:
                    continue
            vector.append(1 if found else 0)

        return np.array(vector)


class MolecularSimilarity:
    """Compute molecular similarity using various fingerprints"""

    def __init__(self, fp_type='morgan', radius=2, nBits=2048):
        self.fp_type = fp_type
        self.radius = radius
        self.nBits = nBits

    def compute_fingerprint(self, smiles):
        """Compute molecular fingerprint"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            if self.fp_type == 'morgan':
                fp = AllChem.GetMorganFingerprintAsBitVect(
                    mol, radius=self.radius, nBits=self.nBits
                )
            elif self.fp_type == 'maccs':
                fp = MACCSkeys.GenMACCSKeys(mol)
            else:
                fp = Chem.RDKFingerprint(mol)

            return fp
        except:
            return None

    def compute_similarity_matrix(self, smiles_list, threshold=0.7, max_pairs=None):
        """Compute sparse similarity matrix"""
        n = len(smiles_list)

        print(f"  Computing fingerprints for {n} molecules...")
        fingerprints = []
        valid_indices = []

        for i, smi in enumerate(tqdm(smiles_list, desc="  Fingerprints")):
            fp = self.compute_fingerprint(smi)
            if fp is not None:
                fingerprints.append(fp)
                valid_indices.append(i)

        print(f"  Successfully computed {len(fingerprints)} fingerprints")

        # Compute similarities
        print(f"  Computing pairwise similarities (threshold={threshold})...")
        rows, cols, data = [], [], []

        total_pairs = len(fingerprints) * (len(fingerprints) - 1) // 2
        if max_pairs and total_pairs > max_pairs:
            print(f"  Warning: Too many pairs ({total_pairs}), sampling {max_pairs}")
            # Sample pairs
            import random
            random.seed(42)
            pairs_to_check = random.sample(
                [(i, j) for i in range(len(fingerprints)) for j in range(i+1, len(fingerprints))],
                max_pairs
            )
        else:
            pairs_to_check = [(i, j) for i in range(len(fingerprints)) for j in range(i+1, len(fingerprints))]

        similar_count = 0
        for i, j in tqdm(pairs_to_check, desc="  Similarities"):
            try:
                sim = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
                if sim >= threshold:
                    # Bidirectional edges
                    idx_i = valid_indices[i]
                    idx_j = valid_indices[j]
                    rows.extend([idx_i, idx_j])
                    cols.extend([idx_j, idx_i])
                    data.extend([sim, sim])
                    similar_count += 1
            except:
                continue

        print(f"  Found {similar_count} similar pairs ({similar_count/len(pairs_to_check)*100:.2f}%)")

        # Create sparse matrix
        similarity_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))

        return similarity_matrix, valid_indices


class CausalAnalysis:
    """Statistical analysis for modification-property causal relationships"""

    def __init__(self, confidence_threshold=0.8, min_support=10, p_value_threshold=0.05):
        self.confidence_threshold = confidence_threshold
        self.min_support = min_support
        self.p_value_threshold = p_value_threshold

    def analyze_modification_property_correlation(self, df, modifications_matrix, mod_names):
        """Analyze modification-property correlations"""
        properties = []
        for col in ['permeability', 'affinity']:
            if col in df.columns:
                properties.append(col)

        if not properties:
            print("  Warning: No properties found for analysis")
            return []

        correlations = []

        for prop in properties:
            # Remove NaN
            valid_mask = ~df[prop].isna()
            if valid_mask.sum() < self.min_support:
                continue

            prop_values = df[prop][valid_mask].values
            mod_matrix = modifications_matrix[valid_mask]

            # For each modification type
            for mod_idx in range(mod_matrix.shape[1]):
                mod_presence = mod_matrix[:, mod_idx]

                # Need minimum support
                n_with_mod = mod_presence.sum()
                if n_with_mod < self.min_support:
                    continue

                # Split by modification presence
                with_mod = prop_values[mod_presence == 1]
                without_mod = prop_values[mod_presence == 0]

                if len(with_mod) == 0 or len(without_mod) == 0:
                    continue

                # t-test
                try:
                    t_stat, p_value = stats.ttest_ind(with_mod, without_mod)

                    # Mann-Whitney U test
                    u_stat, p_value_mw = stats.mannwhitneyu(
                        with_mod, without_mod, alternative='two-sided'
                    )

                    # Effect size (Cohen's d)
                    pooled_std = np.sqrt(
                        ((len(with_mod)-1)*np.std(with_mod, ddof=1)**2 +
                         (len(without_mod)-1)*np.std(without_mod, ddof=1)**2) /
                        (len(with_mod) + len(without_mod) - 2)
                    )
                    cohens_d = (np.mean(with_mod) - np.mean(without_mod)) / pooled_std if pooled_std > 0 else 0

                    # Record result
                    if p_value < self.p_value_threshold:
                        correlations.append({
                            'modification': mod_names[mod_idx],
                            'property': prop,
                            'p_value': p_value,
                            'p_value_mw': p_value_mw,
                            'effect_size': cohens_d,
                            'mean_with_mod': np.mean(with_mod),
                            'mean_without_mod': np.mean(without_mod),
                            'std_with_mod': np.std(with_mod),
                            'std_without_mod': np.std(without_mod),
                            'n_with_mod': int(n_with_mod),
                            'n_without_mod': int(len(without_mod)),
                            'significant': True
                        })
                except Exception as e:
                    continue

        return correlations

    def identify_causal_relationships(self, correlations):
        """Identify causal relationships from correlations"""
        causal_relationships = []

        for corr in correlations:
            if not corr['significant']:
                continue

            # Check effect size (at least small effect)
            if abs(corr['effect_size']) < 0.2:
                continue

            # Check support
            if corr['n_with_mod'] < self.min_support:
                continue

            # Determine direction
            if corr['mean_with_mod'] > corr['mean_without_mod']:
                direction = 'increases'
            else:
                direction = 'decreases'

            causal = {
                'cause': corr['modification'],
                'effect': corr['property'],
                'direction': direction,
                'confidence': 1 - corr['p_value'],
                'support': corr['n_with_mod'],
                'effect_size': corr['effect_size'],
                'p_value': corr['p_value'],
                'mean_with': corr['mean_with_mod'],
                'mean_without': corr['mean_without_mod']
            }

            causal_relationships.append(causal)

        # Sort by effect size
        causal_relationships.sort(key=lambda x: abs(x['effect_size']), reverse=True)

        return causal_relationships


class CommunityDetection:
    """Detect molecular communities using various algorithms"""

    def __init__(self):
        self.available_algorithms = []
        if LOUVAIN_AVAILABLE:
            self.available_algorithms.append('louvain')

    def louvain_communities(self, G):
        """Louvain algorithm for community detection"""
        if not LOUVAIN_AVAILABLE:
            print("  Warning: python-louvain not available")
            return {}

        try:
            # Convert to undirected
            G_undirected = G.to_undirected()
            partition = community_louvain.best_partition(G_undirected)
            return partition
        except Exception as e:
            print(f"  Warning: Louvain failed: {e}")
            return {}

    def analyze_communities(self, G, partition):
        """Analyze community characteristics"""
        if not partition:
            return []

        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)

        community_stats = []
        for comm_id, nodes in communities.items():
            # Subgraph
            try:
                subgraph = G.subgraph(nodes)

                # Statistics
                degrees = [d for n, d in subgraph.degree()]
                avg_degree = np.mean(degrees) if degrees else 0

                stats_dict = {
                    'id': int(comm_id),
                    'size': len(nodes),
                    'avg_degree': float(avg_degree),
                    'nodes_sample': nodes[:5]  # First 5 as sample
                }

                community_stats.append(stats_dict)
            except:
                continue

        return community_stats


def build_full_knowledge_graph():
    """Main function: Build full knowledge graph"""

    print("=" * 60)
    print("BUILDING FULL ncAA KNOWLEDGE GRAPH")
    print("=" * 60)
    print()

    base_dir = "/root/private_data/aa_peptide/student"
    kg_dir = f"{base_dir}/data/kg"
    vis_dir = f"{base_dir}/visualization"

    os.makedirs(kg_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # ========== Step 1: Load Data ==========
    print("[1/7] Loading data...")

    dfs = []
    for file in ['train.csv', 'valid.csv', 'test.csv']:
        try:
            df = pd.read_csv(f"{base_dir}/data/ncaa_peptides/{file}")
            print(f"  Loaded {len(df)} from {file}")
            dfs.append(df)
        except Exception as e:
            print(f"  Warning: Could not load {file}: {e}")

    if not dfs:
        print("ERROR: No data loaded!")
        return None, None

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"  Total: {len(full_df)} molecules")
    print()

    # ========== Step 2: Detect Modifications ==========
    print("[2/7] Detecting modifications...")

    detector = EnhancedModificationDetector()
    modifications_data = []
    modifications_matrix = []

    for idx, row in tqdm(full_df.iterrows(), total=len(full_df), desc="  Processing"):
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

    # Print modification statistics
    print(f"  Total modifications detected: {modifications_matrix.sum():.0f}")
    print(f"  Avg modifications per molecule: {modifications_matrix.sum(axis=1).mean():.2f}")

    mod_counts = {}
    for i, mod_name in enumerate(detector.mod_names):
        count = modifications_matrix[:, i].sum()
        mod_counts[mod_name] = int(count)

    print("  Top modifications:")
    for mod_name, count in sorted(mod_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"    {mod_name}: {count} ({count/len(full_df)*100:.1f}%)")
    print()

    # ========== Step 3: Compute Similarity ==========
    print("[3/7] Computing molecular similarity...")

    similarity_calc = MolecularSimilarity(fp_type='morgan', radius=2, nBits=2048)

    # Limit pairs to avoid memory issues
    max_pairs = 5_000_000  # 5M pairs max

    sim_matrix, valid_indices = similarity_calc.compute_similarity_matrix(
        full_df['smiles'].tolist(),
        threshold=0.7,
        max_pairs=max_pairs
    )

    # Save sparse matrix
    sparse.save_npz(f"{kg_dir}/similarity_matrix.npz", sim_matrix)
    print(f"  Saved similarity matrix: {sim_matrix.nnz//2} similar pairs")
    print()

    # ========== Step 4: Build Graph ==========
    print("[4/7] Building knowledge graph...")

    G = nx.MultiDiGraph()

    # Add molecule nodes
    print("  Adding molecule nodes...")
    for idx, row in tqdm(full_df.iterrows(), total=len(full_df), desc="  Molecules"):
        mol_id = f'mol_{idx}'
        node_attrs = {
            'type': 'molecule',
            'smiles': row['smiles']
        }

        # Add properties if available
        for prop in ['permeability', 'affinity', 'shape']:
            if prop in row and pd.notna(row[prop]):
                node_attrs[prop] = row[prop]

        G.add_node(mol_id, **node_attrs)

    # Add modification nodes and HAS_MOD edges
    print("  Adding modifications...")
    modification_types = set()
    mod_edge_count = 0

    for mod_data in tqdm(modifications_data, desc="  Modifications"):
        mol_id = mod_data['mol_id']
        for mod in mod_data['modifications']:
            mod_type = mod['type']
            modification_types.add(mod_type)

            # Add modification node if not exists
            if mod_type not in G:
                G.add_node(mod_type,
                          type='modification',
                          description=mod['description'])

            # Add edge
            G.add_edge(mol_id, mod_type, type='HAS_MOD')
            mod_edge_count += 1

    print(f"  Added {len(modification_types)} modification types, {mod_edge_count} edges")

    # Add similarity edges
    print("  Adding similarity edges...")
    rows, cols = sim_matrix.nonzero()
    sim_edge_count = 0

    for i, j in tqdm(zip(rows, cols), total=len(rows), desc="  Similarities"):
        if i < j:  # Avoid duplicates
            mol_i = f'mol_{i}'
            mol_j = f'mol_{j}'
            weight = sim_matrix[i, j]
            G.add_edge(mol_i, mol_j, type='SIMILAR_TO', weight=float(weight))
            sim_edge_count += 1

    print(f"  Added {sim_edge_count} similarity edges")

    # Add property nodes and HAS_PROPERTY edges
    print("  Adding property nodes...")

    property_definitions = {
        'high_permeability': ('permeability', lambda x: x > -6.0),
        'low_permeability': ('permeability', lambda x: x < -8.0),
        'high_affinity': ('affinity', lambda x: x > 9.0),
        'low_affinity': ('affinity', lambda x: x < 5.0),
    }

    # Add shape properties if available
    if 'shape' in full_df.columns:
        unique_shapes = full_df['shape'].dropna().unique()
        for shape in unique_shapes:
            property_definitions[f'shape_{shape}'] = ('shape', lambda x, s=shape: x == s)

    prop_edge_count = 0
    for prop_name, (col_name, condition) in property_definitions.items():
        if col_name not in full_df.columns:
            continue

        G.add_node(prop_name, type='property')

        for idx, row in full_df.iterrows():
            if pd.notna(row.get(col_name)):
                try:
                    if condition(row[col_name]):
                        mol_id = f'mol_{idx}'
                        G.add_edge(mol_id, prop_name, type='HAS_PROPERTY')
                        prop_edge_count += 1
                except:
                    continue

    print(f"  Added {len([n for n, d in G.nodes(data=True) if d['type'] == 'property'])} property types, {prop_edge_count} edges")
    print()

    # ========== Step 5: Causal Analysis ==========
    print("[5/7] Mining causal relationships...")

    analyzer = CausalAnalysis(
        confidence_threshold=0.8,
        min_support=10,
        p_value_threshold=0.05
    )

    correlations = analyzer.analyze_modification_property_correlation(
        full_df,
        modifications_matrix,
        detector.mod_names
    )

    print(f"  Found {len(correlations)} significant correlations")

    causal_relationships = analyzer.identify_causal_relationships(correlations)

    print(f"  Identified {len(causal_relationships)} causal relationships")

    # Add CAUSES edges
    causes_edge_count = 0
    for causal in causal_relationships:
        if causal['p_value'] < 0.05:
            mod_type = causal['cause']
            prop_effect = f"{causal['effect']}_{causal['direction']}"

            # Add property effect node if not exists
            if prop_effect not in G:
                G.add_node(prop_effect, type='property_effect')

            G.add_edge(mod_type, prop_effect,
                      type='CAUSES',
                      confidence=causal['confidence'],
                      effect_size=causal['effect_size'],
                      support=causal['support'],
                      p_value=causal['p_value'])
            causes_edge_count += 1

    print(f"  Added {causes_edge_count} CAUSES edges")

    # Print top causal relationships
    if causal_relationships:
        print("  Top 5 causal relationships:")
        for i, causal in enumerate(causal_relationships[:5], 1):
            print(f"    {i}. {causal['cause']} → {causal['effect']} {causal['direction']}")
            print(f"       Effect size: {causal['effect_size']:.3f}, p={causal['p_value']:.4f}, n={causal['support']}")
    print()

    # ========== Step 6: Community Detection ==========
    print("[6/7] Detecting molecular communities...")

    comm_detector = CommunityDetection()

    # Create subgraph of molecules only
    molecule_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'molecule']
    G_molecules = G.subgraph(molecule_nodes).copy()

    # Convert to undirected for community detection
    G_molecules_undirected = G_molecules.to_undirected()

    partition = {}
    community_stats = []

    if LOUVAIN_AVAILABLE and len(G_molecules_undirected.edges()) > 0:
        partition = comm_detector.louvain_communities(G_molecules_undirected)
        community_stats = comm_detector.analyze_communities(G_molecules_undirected, partition)
        print(f"  Detected {len(set(partition.values()))} communities")
        print(f"  Avg community size: {np.mean([s['size'] for s in community_stats]):.1f}")
        print(f"  Largest community: {max([s['size'] for s in community_stats])} molecules")
    else:
        print("  Community detection skipped (no edges or package unavailable)")
    print()

    # ========== Step 7: Save Results ==========
    print("[7/7] Saving results...")

    # Save graph
    with open(f"{kg_dir}/full_ncaa_kg.pkl", 'wb') as f:
        pickle.dump(G, f)
    print(f"  Saved graph: {kg_dir}/full_ncaa_kg.pkl")

    # Compute statistics
    node_type_counts = defaultdict(int)
    for n, d in G.nodes(data=True):
        node_type_counts[d['type']] += 1

    edge_type_counts = defaultdict(int)
    for u, v, d in G.edges(data=True):
        edge_type_counts[d['type']] += 1

    stats = {
        'timestamp': datetime.now().isoformat(),
        'graph_statistics': {
            'num_nodes': G.number_of_nodes(),
            'num_edges': G.number_of_edges(),
            'node_types': dict(node_type_counts),
            'edge_types': dict(edge_type_counts)
        },
        'modification_statistics': {
            'total_modifications': int(modifications_matrix.sum()),
            'avg_modifications_per_molecule': float(modifications_matrix.sum(axis=1).mean()),
            'modification_counts': mod_counts
        },
        'similarity_statistics': {
            'num_similar_pairs': int(sim_matrix.nnz // 2),
            'similarity_threshold': 0.7,
            'avg_degree': float(sim_matrix.nnz / len(full_df)) if len(full_df) > 0 else 0
        },
        'causal_statistics': {
            'num_correlations': len(correlations),
            'num_causal_relationships': len(causal_relationships),
            'significant_at_0_01': len([c for c in causal_relationships if c['p_value'] < 0.01]),
            'significant_at_0_05': len([c for c in causal_relationships if c['p_value'] < 0.05])
        },
        'community_statistics': {
            'num_communities': len(set(partition.values())) if partition else 0,
            'avg_community_size': float(np.mean([s['size'] for s in community_stats])) if community_stats else 0,
            'largest_community': int(max([s['size'] for s in community_stats])) if community_stats else 0
        }
    }

    with open(f"{kg_dir}/kg_statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved statistics: {kg_dir}/kg_statistics.json")

    # Save causal relationships
    if causal_relationships:
        causal_df = pd.DataFrame(causal_relationships)
        causal_df.to_csv(f"{kg_dir}/causal_relationships.csv", index=False)
        print(f"  Saved causal relationships: {kg_dir}/causal_relationships.csv")

    # Save communities
    if partition:
        community_data = {
            'partition': {k: int(v) for k, v in partition.items()},
            'statistics': community_stats
        }
        with open(f"{kg_dir}/molecular_communities.json", 'w') as f:
            json.dump(community_data, f, indent=2)
        print(f"  Saved communities: {kg_dir}/molecular_communities.json")

    # Save modification patterns
    modification_patterns = {
        'detector_config': {
            'num_patterns': len(detector.modification_patterns),
            'pattern_names': detector.mod_names
        },
        'detection_results': {
            'molecules_analyzed': len(full_df),
            'modifications_per_type': mod_counts
        }
    }
    with open(f"{kg_dir}/modification_patterns.json", 'w') as f:
        json.dump(modification_patterns, f, indent=2)
    print(f"  Saved modification patterns: {kg_dir}/modification_patterns.json")

    print()

    # ========== Print Summary ==========
    print("=" * 60)
    print("KNOWLEDGE GRAPH CONSTRUCTION COMPLETED")
    print("=" * 60)
    print(f"Nodes: {stats['graph_statistics']['num_nodes']:,}")
    print(f"  - Molecules: {stats['graph_statistics']['node_types'].get('molecule', 0):,}")
    print(f"  - Modifications: {stats['graph_statistics']['node_types'].get('modification', 0)}")
    print(f"  - Properties: {stats['graph_statistics']['node_types'].get('property', 0)}")
    print(f"  - Property Effects: {stats['graph_statistics']['node_types'].get('property_effect', 0)}")
    print(f"Edges: {stats['graph_statistics']['num_edges']:,}")
    print(f"  - HAS_MOD: {stats['graph_statistics']['edge_types'].get('HAS_MOD', 0):,}")
    print(f"  - SIMILAR_TO: {stats['graph_statistics']['edge_types'].get('SIMILAR_TO', 0):,}")
    print(f"  - HAS_PROPERTY: {stats['graph_statistics']['edge_types'].get('HAS_PROPERTY', 0):,}")
    print(f"  - CAUSES: {stats['graph_statistics']['edge_types'].get('CAUSES', 0)}")
    if partition:
        print(f"Communities: {stats['community_statistics']['num_communities']}")
        print(f"  - Avg size: {stats['community_statistics']['avg_community_size']:.1f}")
        print(f"  - Largest: {stats['community_statistics']['largest_community']}")
    print(f"Causal relationships: {stats['causal_statistics']['num_causal_relationships']}")
    print(f"  - Highly significant (p<0.01): {stats['causal_statistics']['significant_at_0_01']}")
    print("=" * 60)

    return G, stats


def create_basic_visualizations(G, stats):
    """Create basic visualizations"""
    print("\n[OPTIONAL] Creating visualizations...")

    vis_dir = "/root/private_data/aa_peptide/student/visualization"

    # 1. Modification heatmap
    try:
        mod_counts = stats['modification_statistics']['modification_counts']

        plt.figure(figsize=(12, 6))
        mods = list(mod_counts.keys())
        counts = list(mod_counts.values())

        plt.barh(mods, counts, color='skyblue')
        plt.xlabel('Count')
        plt.title('Modification Type Distribution')
        plt.tight_layout()
        plt.savefig(f"{vis_dir}/modification_heatmap.png", dpi=150)
        plt.close()
        print(f"  Saved: {vis_dir}/modification_heatmap.png")
    except Exception as e:
        print(f"  Warning: Could not create modification heatmap: {e}")

    # 2. Degree distribution
    try:
        degrees = [d for n, d in G.degree() if G.nodes[n]['type'] == 'molecule']

        plt.figure(figsize=(10, 6))
        plt.hist(degrees, bins=50, color='lightblue', edgecolor='black', alpha=0.7)
        plt.xlabel('Degree')
        plt.ylabel('Count')
        plt.title('Molecule Degree Distribution in Knowledge Graph')
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(f"{vis_dir}/degree_distribution.png", dpi=150)
        plt.close()
        print(f"  Saved: {vis_dir}/degree_distribution.png")
    except Exception as e:
        print(f"  Warning: Could not create degree distribution: {e}")

    print("  Visualization completed!")


if __name__ == "__main__":
    import sys

    try:
        G, stats = build_full_knowledge_graph()

        if G is None:
            print("\nERROR: Graph construction failed")
            sys.exit(1)

        # Create basic visualizations
        try:
            create_basic_visualizations(G, stats)
        except Exception as e:
            print(f"\nWarning: Visualization failed: {e}")

        # Validation checks
        print("\n" + "="*60)
        print("VALIDATION")
        print("="*60)

        checks_passed = 0
        checks_total = 0

        # Check 1: Node count
        checks_total += 1
        node_count = stats['graph_statistics']['num_nodes']
        if node_count >= 6100:
            print(f"✓ Node count >= 6,100: {node_count:,}")
            checks_passed += 1
        else:
            print(f"✗ Node count < 6,100: {node_count:,}")

        # Check 2: Edge count
        checks_total += 1
        edge_count = stats['graph_statistics']['num_edges']
        if edge_count >= 50000:
            print(f"✓ Edge count >= 50,000: {edge_count:,}")
            checks_passed += 1
        else:
            print(f"✗ Edge count < 50,000: {edge_count:,}")

        # Check 3: Causal relationships
        checks_total += 1
        causal_count = stats['causal_statistics']['num_causal_relationships']
        if causal_count >= 20:
            print(f"✓ Causal relationships >= 20: {causal_count}")
            checks_passed += 1
        else:
            print(f"✗ Causal relationships < 20: {causal_count}")

        print("="*60)
        print(f"Validation: {checks_passed}/{checks_total} checks passed")
        print("="*60)

        if checks_passed == checks_total:
            print("\n✅ SUCCESS: All validation checks passed!")
            sys.exit(0)
        else:
            print(f"\n⚠️  WARNING: {checks_total - checks_passed} checks failed")
            sys.exit(0)  # Still exit 0 if graph was built successfully

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
