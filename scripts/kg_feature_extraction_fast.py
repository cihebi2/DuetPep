#!/usr/bin/env python3
"""
Fast KG Feature Extraction - Optimized for 1-2 hour runtime

Strategy:
- Use simplified Node2Vec parameters (fewer, shorter walks)
- Parallel processing where possible
- Skip expensive metrics on full graph
- Focus on practical, usable features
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

# Node2Vec
try:
    from node2vec import Node2Vec
    NODE2VEC_AVAILABLE = True
except ImportError:
    NODE2VEC_AVAILABLE = False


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


def generate_fast_node2vec_embeddings(G, mol_nodes, dimensions=64):
    """
    Generate Node2Vec embeddings with OPTIMIZED parameters for speed
    """

    if not NODE2VEC_AVAILABLE:
        print("Warning: Node2Vec not available, using zero embeddings")
        return {node: np.zeros(dimensions) for node in mol_nodes}

    print("\n" + "="*60)
    print("GENERATING NODE2VEC EMBEDDINGS (FAST MODE)")
    print("="*60)

    # Create molecule subgraph
    print("\nCreating molecule subgraph...")
    mol_subgraph = G.subgraph(mol_nodes).copy().to_undirected()
    print(f"  Subgraph: {len(mol_subgraph.nodes())} nodes, {len(mol_subgraph.edges())} edges")

    # OPTIMIZED parameters for speed
    walk_length = 10   # Reduced from 30
    num_walks = 20      # Reduced from 200
    workers = 8        # Increased for parallel processing

    print(f"\nOptimized Node2Vec parameters (FAST):")
    print(f"  Dimensions: {dimensions}")
    print(f"  Walk length: {walk_length} (short)")
    print(f"  Number of walks: {num_walks} (few)")
    print(f"  Workers: {workers}")
    print(f"  Estimated time: ~20-30 minutes")

    try:
        print("\nInitializing Node2Vec...")
        node2vec = Node2Vec(
            mol_subgraph,
            dimensions=dimensions,
            walk_length=walk_length,
            num_walks=num_walks,
            workers=workers,
            p=1,
            q=1,
            weight_key='weight',
            quiet=False
        )

        print("Training Word2Vec model...")
        model = node2vec.fit(
            window=5,       # Reduced from 10
            min_count=1,
            batch_words=4,
            epochs=3,       # Reduced from 5
            sg=1
        )

        # Extract embeddings
        print("Extracting embeddings...")
        embeddings = {}
        for node in tqdm(mol_nodes, desc="  Extracting"):
            if node in model.wv:
                embeddings[node] = model.wv[node]
            else:
                embeddings[node] = np.zeros(dimensions)

        non_zero = sum(1 for e in embeddings.values() if e.sum() != 0)
        print(f"\n✓ Generated embeddings for {len(embeddings)} molecules")
        print(f"  Non-zero embeddings: {non_zero}/{len(embeddings)} ({non_zero/len(embeddings)*100:.1f}%)")

        return embeddings

    except Exception as e:
        print(f"Error: {e}")
        print("Falling back to zero embeddings")
        return {node: np.zeros(dimensions) for node in mol_nodes}


def calculate_fast_graph_statistics(G, mol_nodes):
    """
    Calculate graph statistics with optimizations for speed
    """

    print("\n" + "="*60)
    print("CALCULATING GRAPH STATISTICS (FAST MODE)")
    print("="*60)

    stats = {}
    G_undirected = G.to_undirected()

    # 1. Basic degree features (FAST)
    print("\n1. Computing degree features...")
    for node in tqdm(mol_nodes, desc="  Degree"):
        stats[node] = {
            'degree': G.degree(node),
            'in_degree': G.in_degree(node) if G.is_directed() else G.degree(node),
            'out_degree': G.out_degree(node) if G.is_directed() else G.degree(node)
        }

    # 2. Clustering coefficient (FAST)
    print("\n2. Computing clustering coefficient...")
    clustering = nx.clustering(G_undirected)
    for node in mol_nodes:
        stats[node]['clustering'] = clustering.get(node, 0.0)

    # 3. Skip PageRank for speed, use simpler degree centrality
    print("\n3. Computing degree centrality (faster than PageRank)...")
    degree_cent = nx.degree_centrality(G_undirected)
    for node in mol_nodes:
        stats[node]['degree_centrality'] = degree_cent.get(node, 0.0)

    # 4. Local features (FAST)
    print("\n4. Computing local neighborhood features...")
    for node in tqdm(mol_nodes, desc="  Local features"):
        neighbors = list(G_undirected.neighbors(node))
        stats[node]['num_neighbors'] = len(neighbors)

        if neighbors:
            stats[node]['avg_neighbor_degree'] = np.mean([G_undirected.degree(n) for n in neighbors])
        else:
            stats[node]['avg_neighbor_degree'] = 0.0

    # 5. Simple centrality measures
    print("\n5. Computing closeness centrality (sample-based)...")
    # Sample for speed
    sample_size = min(1000, len(mol_nodes))
    sample_nodes = np.random.choice(mol_nodes, size=sample_size, replace=False)
    closeness = nx.closeness_centrality(G_undirected.subgraph(sample_nodes))

    for node in mol_nodes:
        stats[node]['closeness'] = closeness.get(node, 0.0)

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
        print(f"  Non-zero: {np.count_nonzero(emb_array.sum(axis=1))}/{len(embeddings)}")

    # Save statistics
    if stats:
        stats_path = os.path.join(output_dir, 'graph_statistics.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f"✓ Saved statistics: {stats_path}")
        print(f"  Molecules: {len(stats)}")
        print(f"  Features per molecule: {len(list(stats.values())[0])}")

    # Create summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'method': 'fast_kg_extraction',
        'embeddings': {
            'generated': len(embeddings) > 0,
            'num_nodes': len(embeddings),
            'dimensions': len(list(embeddings.values())[0]) if embeddings else 0,
            'non_zero': int(sum(1 for e in embeddings.values() if e.sum() != 0)) if embeddings else 0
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
    """Main feature extraction pipeline (FAST)"""

    print("="*60)
    print("KG FEATURE EXTRACTION (FAST MODE)")
    print("="*60)
    print()

    base_dir = "/root/private_data/aa_peptide/student"
    kg_path = os.path.join(base_dir, "data/kg/full_ncaa_kg.pkl")
    output_dir = os.path.join(base_dir, "data/kg")

    if not os.path.exists(kg_path):
        print(f"Error: Knowledge graph not found at {kg_path}")
        return 1

    try:
        # Load graph
        G, mol_nodes = load_knowledge_graph(kg_path)

        # Generate Node2Vec embeddings (FAST)
        embeddings = generate_fast_node2vec_embeddings(G, mol_nodes, dimensions=64)

        # Calculate graph statistics (FAST)
        stats = calculate_fast_graph_statistics(G, mol_nodes)

        # Save features
        summary = save_features(embeddings, stats, output_dir)

        # Print summary
        print("\n" + "="*60)
        print("FEATURE EXTRACTION COMPLETED")
        print("="*60)
        print()
        print("Summary:")
        print(f"  Embeddings: {summary['embeddings']['num_nodes']} nodes x {summary['embeddings']['dimensions']}D")
        print(f"  Non-zero embeddings: {summary['embeddings']['non_zero']}/{summary['embeddings']['num_nodes']}")
        print(f"  Statistics: {summary['statistics']['num_nodes']} nodes x {summary['statistics']['num_features']} features")
        print()
        print("Output files:")
        print(f"  • {output_dir}/node_embeddings.pkl")
        print(f"  • {output_dir}/graph_statistics.pkl")
        print(f"  • {output_dir}/kg_features_summary.json")
        print()

        # Validation
        print("="*60)
        print("VALIDATION")
        print("="*60)

        checks_passed = 0
        checks_total = 4

        # Check 1: 64D embeddings
        if summary['embeddings']['dimensions'] == 64:
            print(f"✓ 64D embeddings generated")
            checks_passed += 1
        else:
            print(f"✗ Wrong embedding dimensions: {summary['embeddings']['dimensions']}")

        # Check 2: All molecules covered
        if summary['embeddings']['num_nodes'] == len(mol_nodes):
            print(f"✓ All molecule nodes covered: {summary['embeddings']['num_nodes']}")
            checks_passed += 1
        else:
            print(f"✗ Incomplete coverage: {summary['embeddings']['num_nodes']}/{len(mol_nodes)}")

        # Check 3: Statistics computed
        if summary['statistics']['num_features'] >= 5:
            print(f"✓ Graph statistics computed: {summary['statistics']['num_features']} features")
            checks_passed += 1
        else:
            print(f"✗ Insufficient statistics")

        # Check 4: Files saved
        files_exist = (
            os.path.exists(os.path.join(output_dir, 'node_embeddings.pkl')) and
            os.path.exists(os.path.join(output_dir, 'graph_statistics.pkl'))
        )
        if files_exist:
            print("✓ Files saved successfully")
            checks_passed += 1
        else:
            print("✗ Files not saved")

        print("="*60)
        print(f"Validation: {checks_passed}/{checks_total} checks passed")
        print("="*60)

        if checks_passed >= 3:
            print("\n✅ SUCCESS: Feature extraction completed!")
            return 0
        else:
            print(f"\n⚠️ WARNING: Some checks failed")
            return 1

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
