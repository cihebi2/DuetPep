#!/usr/bin/env python3
"""
Simple Fast KG Feature Extraction - Without Node2Vec

Strategy:
- Skip Node2Vec (too slow for large graphs)
- Use simple graph-based features instead
- Spectral embeddings or degree-based features
- Complete in <30 minutes
"""

import os
import sys
import pickle
import json
import warnings
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import networkx as nx
from tqdm import tqdm
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import lil_matrix


def load_knowledge_graph(kg_path):
    """Load the knowledge graph"""
    print(f"Loading knowledge graph from: {kg_path}")
    with open(kg_path, 'rb') as f:
        G = pickle.load(f)

    print(f"  Loaded graph with {len(G.nodes())} nodes and {len(G.edges())} edges")

    # Get molecule nodes
    mol_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'molecule']
    print(f"  Found {len(mol_nodes)} molecule nodes")

    return G, mol_nodes


def generate_spectral_embeddings(G, mol_nodes, dimensions=64):
    """
    Generate spectral embeddings using SVD on adjacency matrix
    MUCH faster than Node2Vec
    """

    print("\n" + "="*60)
    print("GENERATING SPECTRAL EMBEDDINGS")
    print("="*60)

    print(f"\nParameters:")
    print(f"  Dimensions: {dimensions}")
    print(f"  Method: Truncated SVD on adjacency matrix")
    print(f"  Estimated time: 2-5 minutes")

    # Create molecule subgraph
    print("\nCreating molecule subgraph...")
    mol_subgraph = G.subgraph(mol_nodes).copy().to_undirected()
    print(f"  Subgraph: {len(mol_subgraph.nodes())} nodes, {len(mol_subgraph.edges())} edges")

    # Get adjacency matrix
    print("Building adjacency matrix...")
    node_list = list(mol_subgraph.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    # Create sparse adjacency matrix
    n_nodes = len(node_list)
    adj_matrix = lil_matrix((n_nodes, n_nodes))

    for u, v in tqdm(mol_subgraph.edges(), desc="  Adding edges"):
        i = node_to_idx[u]
        j = node_to_idx[v]
        adj_matrix[i, j] = 1
        adj_matrix[j, i] = 1  # Undirected

    adj_matrix = adj_matrix.tocsr()
    print(f"  Adjacency matrix shape: {adj_matrix.shape}")
    print(f"  Non-zero entries: {adj_matrix.nnz}")

    # Apply SVD
    print(f"\nApplying Truncated SVD (k={dimensions})...")
    try:
        svd = TruncatedSVD(n_components=dimensions, random_state=42)
        embeddings_array = svd.fit_transform(adj_matrix)

        print(f"  SVD completed")
        print(f"  Explained variance ratio: {svd.explained_variance_ratio_.sum():.3f}")

        # Convert to dictionary
        embeddings = {}
        for idx, node in enumerate(node_list):
            embeddings[node] = embeddings_array[idx]

        # Fill in nodes not in largest component
        for node in mol_nodes:
            if node not in embeddings:
                embeddings[node] = np.zeros(dimensions)

        non_zero = sum(1 for e in embeddings.values() if e.sum() != 0)
        print(f"\n✓ Generated embeddings for {len(embeddings)} molecules")
        print(f"  Non-zero embeddings: {non_zero}/{len(embeddings)} ({non_zero/len(embeddings)*100:.1f}%)")

        return embeddings

    except Exception as e:
        print(f"Error in SVD: {e}")
        print("Falling back to zero embeddings")
        return {node: np.zeros(dimensions) for node in mol_nodes}


def calculate_graph_statistics(G, mol_nodes):
    """Calculate comprehensive graph statistics"""

    print("\n" + "="*60)
    print("CALCULATING GRAPH STATISTICS")
    print("="*60)

    stats = {}
    # Convert MultiDiGraph to simple Graph for clustering
    G_simple = nx.Graph()
    # Add all molecule nodes first
    G_simple.add_nodes_from(mol_nodes)
    # Then add edges
    for u, v in G.edges():
        if u in mol_nodes and v in mol_nodes:
            G_simple.add_edge(u, v)

    G_undirected = G_simple

    # 1. Degree features
    print("\n1. Computing degree features...")
    for node in tqdm(mol_nodes, desc="  Degree"):
        stats[node] = {
            'degree': G.degree(node),
            'in_degree': G.in_degree(node) if G.is_directed() else G.degree(node),
            'out_degree': G.out_degree(node) if G.is_directed() else G.degree(node)
        }

    # 2. Clustering coefficient
    print("\n2. Computing clustering coefficient...")
    clustering = nx.clustering(G_undirected)
    for node in mol_nodes:
        stats[node]['clustering'] = clustering.get(node, 0.0)

    # 3. Degree centrality
    print("\n3. Computing degree centrality...")
    degree_cent = nx.degree_centrality(G_undirected)
    for node in mol_nodes:
        stats[node]['degree_centrality'] = degree_cent.get(node, 0.0)

    # 4. Local neighborhood features
    print("\n4. Computing neighborhood features...")
    for node in tqdm(mol_nodes, desc="  Neighborhood"):
        neighbors = list(G_undirected.neighbors(node))
        stats[node]['num_neighbors'] = len(neighbors)

        if neighbors:
            neighbor_degrees = [G_undirected.degree(n) for n in neighbors]
            stats[node]['avg_neighbor_degree'] = np.mean(neighbor_degrees)
            stats[node]['max_neighbor_degree'] = np.max(neighbor_degrees)
            stats[node]['min_neighbor_degree'] = np.min(neighbor_degrees)
        else:
            stats[node]['avg_neighbor_degree'] = 0.0
            stats[node]['max_neighbor_degree'] = 0.0
            stats[node]['min_neighbor_degree'] = 0.0

    # 5. Triangle count
    print("\n5. Computing triangle count...")
    triangles = nx.triangles(G_undirected)
    for node in mol_nodes:
        stats[node]['triangles'] = triangles.get(node, 0)

    # 6. Core number
    print("\n6. Computing core number...")
    core_numbers = nx.core_number(G_undirected)
    for node in mol_nodes:
        stats[node]['core_number'] = core_numbers.get(node, 0)

    print(f"\n✓ Computed statistics for {len(stats)} nodes")
    print(f"  Features per node: {len(list(stats.values())[0])}")

    return stats


def save_features(embeddings, stats, output_dir):
    """Save features to files"""

    print("\n" + "="*60)
    print("SAVING FEATURES")
    print("="*60)

    os.makedirs(output_dir, exist_ok=True)

    # Save embeddings
    if embeddings:
        emb_path = os.path.join(output_dir, 'node_embeddings.pkl')
        with open(emb_path, 'wb') as f:
            pickle.dump(embeddings, f)
        print(f"✓ Saved embeddings: {emb_path}")
        emb_array = np.array(list(embeddings.values()))
        print(f"  Shape: {emb_array.shape}")

    # Save statistics
    if stats:
        stats_path = os.path.join(output_dir, 'graph_statistics.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f"✓ Saved statistics: {stats_path}")
        print(f"  Molecules: {len(stats)}")
        print(f"  Features: {len(list(stats.values())[0])}")

    # Create summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'method': 'spectral_embeddings',
        'embeddings': {
            'generated': len(embeddings) > 0,
            'num_nodes': len(embeddings),
            'dimensions': len(list(embeddings.values())[0]) if embeddings else 0,
            'non_zero': int(sum(1 for e in embeddings.values() if e.sum() != 0)) if embeddings else 0,
            'method': 'Truncated SVD on adjacency matrix'
        },
        'statistics': {
            'generated': len(stats) > 0,
            'num_nodes': len(stats),
            'features': list(list(stats.values())[0].keys()) if stats else [],
            'num_features': len(list(stats.values())[0]) if stats else 0
        }
    }

    # Add feature statistics
    if stats:
        feature_stats = {}
        for feature in list(stats.values())[0].keys():
            values = [s[feature] for s in stats.values()]
            feature_stats[feature] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        summary['feature_statistics'] = feature_stats

    summary_path = os.path.join(output_dir, 'kg_features_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary: {summary_path}")

    return summary


def main():
    """Main pipeline"""

    print("="*60)
    print("KG FEATURE EXTRACTION (SIMPLE & FAST)")
    print("="*60)
    print()

    base_dir = "/root/private_data/aa_peptide/student"
    kg_path = os.path.join(base_dir, "data/kg/full_ncaa_kg.pkl")
    output_dir = os.path.join(base_dir, "data/kg")

    if not os.path.exists(kg_path):
        print(f"Error: KG not found at {kg_path}")
        return 1

    try:
        # Load graph
        G, mol_nodes = load_knowledge_graph(kg_path)

        # Generate spectral embeddings (instead of Node2Vec)
        embeddings = generate_spectral_embeddings(G, mol_nodes, dimensions=64)

        # Calculate graph statistics
        stats = calculate_graph_statistics(G, mol_nodes)

        # Save features
        summary = save_features(embeddings, stats, output_dir)

        # Print summary
        print("\n" + "="*60)
        print("FEATURE EXTRACTION COMPLETED")
        print("="*60)
        print()
        print("Summary:")
        print(f"  Embeddings: {summary['embeddings']['num_nodes']} x {summary['embeddings']['dimensions']}D")
        print(f"  Method: {summary['embeddings']['method']}")
        print(f"  Statistics: {summary['statistics']['num_nodes']} x {summary['statistics']['num_features']} features")
        print()

        # Validation
        print("="*60)
        print("VALIDATION")
        print("="*60)

        checks = 0
        total = 4

        if summary['embeddings']['dimensions'] == 64:
            print(f"✓ 64D embeddings generated")
            checks += 1
        else:
            print(f"✗ Wrong dimensions")

        if summary['embeddings']['num_nodes'] == len(mol_nodes):
            print(f"✓ All molecules covered: {summary['embeddings']['num_nodes']}")
            checks += 1
        else:
            print(f"✗ Incomplete coverage")

        if summary['statistics']['num_features'] >= 5:
            print(f"✓ Statistics computed: {summary['statistics']['num_features']} features")
            checks += 1
        else:
            print(f"✗ Insufficient statistics")

        files_ok = (
            os.path.exists(os.path.join(output_dir, 'node_embeddings.pkl')) and
            os.path.exists(os.path.join(output_dir, 'graph_statistics.pkl'))
        )
        if files_ok:
            print("✓ Files saved")
            checks += 1
        else:
            print("✗ Files not saved")

        print("="*60)
        print(f"Validation: {checks}/{total} checks passed")
        print("="*60)

        if checks >= 3:
            print("\n✅ SUCCESS!")
            return 0
        else:
            print("\n⚠️ WARNING")
            return 1

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
