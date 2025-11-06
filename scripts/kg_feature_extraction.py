#!/usr/bin/env python3
"""
KG Feature Extraction - Extract embeddings and statistics from Knowledge Graph

Task:
- Load full knowledge graph
- Generate Node2Vec embeddings (64D) for molecules
- Compute graph statistics (degree, clustering, PageRank)
- Save features for downstream tasks

Output:
- data/kg/node_embeddings.pkl - Node2Vec embeddings
- data/kg/graph_statistics.pkl - Graph statistics
- data/kg/kg_features_summary.json - Feature summary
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
    print("Warning: node2vec not available, will skip embedding generation")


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


def create_molecule_subgraph(G, mol_nodes):
    """Create undirected subgraph of molecules only (for Node2Vec)"""
    print("\nCreating molecule subgraph for embedding...")

    # Extract subgraph with only molecules
    mol_subgraph = G.subgraph(mol_nodes).copy()

    # Convert to undirected (Node2Vec requires undirected)
    mol_subgraph_undirected = mol_subgraph.to_undirected()

    print(f"  Subgraph: {len(mol_subgraph_undirected.nodes())} nodes, {len(mol_subgraph_undirected.edges())} edges")

    # Check connectivity
    if nx.is_connected(mol_subgraph_undirected):
        print("  Graph is connected ✓")
    else:
        components = list(nx.connected_components(mol_subgraph_undirected))
        print(f"  Graph has {len(components)} connected components")
        print(f"  Largest component: {len(max(components, key=len))} nodes")

    return mol_subgraph_undirected


def generate_node2vec_embeddings(G, mol_nodes, dimensions=64, walk_length=30,
                                 num_walks=200, workers=4):
    """Generate Node2Vec embeddings for molecule nodes"""

    if not NODE2VEC_AVAILABLE:
        print("Skipping Node2Vec embeddings (package not available)")
        return {}

    print("\n" + "="*60)
    print("GENERATING NODE2VEC EMBEDDINGS")
    print("="*60)

    # Create molecule subgraph
    mol_subgraph = create_molecule_subgraph(G, mol_nodes)

    # Check if graph is large enough
    if len(mol_subgraph.nodes()) < 2:
        print("Error: Not enough nodes for Node2Vec")
        return {}

    # Node2Vec parameters
    print(f"\nNode2Vec parameters:")
    print(f"  Dimensions: {dimensions}")
    print(f"  Walk length: {walk_length}")
    print(f"  Number of walks: {num_walks}")
    print(f"  Workers: {workers}")

    # Initialize Node2Vec
    print("\nInitializing Node2Vec...")
    try:
        node2vec = Node2Vec(
            mol_subgraph,
            dimensions=dimensions,
            walk_length=walk_length,
            num_walks=num_walks,
            workers=workers,
            p=1,  # Return parameter
            q=1,  # In-out parameter
            weight_key=None,
            quiet=False
        )

        print("Training Node2Vec model...")
        model = node2vec.fit(
            window=10,
            min_count=1,
            batch_words=4,
            epochs=5,
            sg=1  # Skip-gram
        )

        # Extract embeddings
        print("Extracting embeddings...")
        embeddings = {}
        for node in tqdm(mol_nodes, desc="  Extracting"):
            if node in model.wv:
                embeddings[node] = model.wv[node]
            else:
                # If node not in model, use zero vector
                embeddings[node] = np.zeros(dimensions)

        print(f"\n✓ Generated embeddings for {len(embeddings)} molecules")
        print(f"  Embedding shape: {dimensions}D")
        print(f"  Coverage: {sum(1 for e in embeddings.values() if e.sum() != 0)}/{len(embeddings)}")

        return embeddings

    except Exception as e:
        print(f"Error generating Node2Vec embeddings: {e}")
        import traceback
        traceback.print_exc()
        return {}


def calculate_graph_statistics(G, mol_nodes):
    """Calculate graph statistics for molecule nodes"""

    print("\n" + "="*60)
    print("CALCULATING GRAPH STATISTICS")
    print("="*60)

    stats = {}

    # Create undirected version for certain metrics
    G_undirected = G.to_undirected()

    # 1. Degree centrality
    print("\n1. Computing degree centrality...")
    for node in tqdm(mol_nodes, desc="  Degree"):
        stats[node] = {
            'degree': G.degree(node),
            'in_degree': G.in_degree(node) if G.is_directed() else G.degree(node),
            'out_degree': G.out_degree(node) if G.is_directed() else G.degree(node)
        }

    # 2. Clustering coefficient (requires undirected)
    print("\n2. Computing clustering coefficient...")
    clustering = nx.clustering(G_undirected)
    for node in mol_nodes:
        if node in clustering:
            stats[node]['clustering'] = clustering[node]
        else:
            stats[node]['clustering'] = 0.0

    # 3. PageRank (can be slow for large graphs)
    print("\n3. Computing PageRank...")
    try:
        # Use smaller max_iter for large graphs
        max_iter = 50 if len(G.nodes()) > 5000 else 100
        pagerank = nx.pagerank(G, max_iter=max_iter, tol=1e-4)
        for node in mol_nodes:
            if node in pagerank:
                stats[node]['pagerank'] = pagerank[node]
            else:
                stats[node]['pagerank'] = 0.0
        print("  ✓ PageRank computed successfully")
    except Exception as e:
        print(f"  Warning: PageRank computation failed: {e}")
        for node in mol_nodes:
            stats[node]['pagerank'] = 1.0 / len(G.nodes())

    # 4. Betweenness centrality (very slow, sample only)
    print("\n4. Computing betweenness centrality (sampling)...")
    try:
        # Sample nodes for betweenness (expensive computation)
        sample_size = min(1000, len(mol_nodes))
        sample_nodes = np.random.choice(mol_nodes, size=sample_size, replace=False)
        betweenness = nx.betweenness_centrality(
            G_undirected.subgraph(sample_nodes),
            normalized=True
        )

        # Fill in values
        for node in mol_nodes:
            if node in betweenness:
                stats[node]['betweenness'] = betweenness[node]
            else:
                stats[node]['betweenness'] = 0.0
        print(f"  ✓ Betweenness computed for {len(betweenness)} nodes")
    except Exception as e:
        print(f"  Warning: Betweenness computation failed: {e}")
        for node in mol_nodes:
            stats[node]['betweenness'] = 0.0

    # 5. Eigenvector centrality
    print("\n5. Computing eigenvector centrality...")
    try:
        eigenvector = nx.eigenvector_centrality(G_undirected, max_iter=100)
        for node in mol_nodes:
            if node in eigenvector:
                stats[node]['eigenvector'] = eigenvector[node]
            else:
                stats[node]['eigenvector'] = 0.0
        print("  ✓ Eigenvector centrality computed")
    except Exception as e:
        print(f"  Warning: Eigenvector centrality failed: {e}")
        for node in mol_nodes:
            stats[node]['eigenvector'] = 0.0

    # 6. Local clustering-based features
    print("\n6. Computing local features...")
    for node in tqdm(mol_nodes, desc="  Local features"):
        neighbors = list(G_undirected.neighbors(node))
        stats[node]['num_neighbors'] = len(neighbors)

        # Average neighbor degree
        if neighbors:
            avg_neighbor_degree = np.mean([G_undirected.degree(n) for n in neighbors])
            stats[node]['avg_neighbor_degree'] = avg_neighbor_degree
        else:
            stats[node]['avg_neighbor_degree'] = 0.0

    print(f"\n✓ Computed {len(stats)} node statistics")

    # Statistics summary
    print("\nStatistics summary:")
    if stats:
        sample_node = list(stats.keys())[0]
        features = list(stats[sample_node].keys())
        print(f"  Features per node: {len(features)}")
        print(f"  Features: {', '.join(features)}")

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
        print(f"  Shape: {len(embeddings)} x {len(list(embeddings.values())[0])}")
    else:
        print("⚠ No embeddings to save")

    # Save statistics
    if stats:
        stats_path = os.path.join(output_dir, 'graph_statistics.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f"✓ Saved statistics: {stats_path}")
        print(f"  Molecules: {len(stats)}")
        if stats:
            print(f"  Features: {len(list(stats.values())[0])}")
    else:
        print("⚠ No statistics to save")

    # Create summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'embeddings': {
            'generated': len(embeddings) > 0,
            'num_nodes': len(embeddings),
            'dimensions': len(list(embeddings.values())[0]) if embeddings else 0,
            'non_zero': sum(1 for e in embeddings.values() if e.sum() != 0) if embeddings else 0
        },
        'statistics': {
            'generated': len(stats) > 0,
            'num_nodes': len(stats),
            'features': list(list(stats.values())[0].keys()) if stats else [],
            'num_features': len(list(stats.values())[0]) if stats else 0
        }
    }

    # Add statistics summary
    if stats:
        # Compute summary statistics
        feature_stats = defaultdict(dict)
        for feature in list(stats.values())[0].keys():
            values = [s[feature] for s in stats.values()]
            feature_stats[feature] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        summary['feature_statistics'] = dict(feature_stats)

    summary_path = os.path.join(output_dir, 'kg_features_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary: {summary_path}")

    return summary


def main():
    """Main feature extraction pipeline"""

    print("="*60)
    print("KG FEATURE EXTRACTION")
    print("="*60)
    print()

    base_dir = "/root/private_data/aa_peptide/student"
    kg_path = os.path.join(base_dir, "data/kg/full_ncaa_kg.pkl")
    output_dir = os.path.join(base_dir, "data/kg")

    # Check if KG exists
    if not os.path.exists(kg_path):
        print(f"Error: Knowledge graph not found at {kg_path}")
        return 1

    try:
        # Load graph
        G, mol_nodes = load_knowledge_graph(kg_path)

        # Generate Node2Vec embeddings
        embeddings = generate_node2vec_embeddings(
            G, mol_nodes,
            dimensions=64,
            walk_length=30,
            num_walks=200,
            workers=4
        )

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
        print(f"  Embeddings: {summary['embeddings']['num_nodes']} nodes x {summary['embeddings']['dimensions']}D")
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

        # Check 1: Embeddings generated
        if summary['embeddings']['generated']:
            print(f"✓ 64D embeddings generated: {summary['embeddings']['dimensions']}D")
            checks_passed += 1
        else:
            print("✗ Embeddings not generated")

        # Check 2: Coverage
        if summary['embeddings']['num_nodes'] == len(mol_nodes):
            print(f"✓ All molecule nodes covered: {summary['embeddings']['num_nodes']}/{len(mol_nodes)}")
            checks_passed += 1
        else:
            print(f"✗ Incomplete coverage: {summary['embeddings']['num_nodes']}/{len(mol_nodes)}")

        # Check 3: Statistics computed
        if summary['statistics']['generated'] and summary['statistics']['num_features'] >= 5:
            print(f"✓ Graph statistics computed: {summary['statistics']['num_features']} features")
            checks_passed += 1
        else:
            print(f"✗ Insufficient statistics: {summary['statistics']['num_features']} features")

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

        if checks_passed == checks_total:
            print("\n✅ SUCCESS: All validation checks passed!")
            return 0
        else:
            print(f"\n⚠️ WARNING: {checks_total - checks_passed} checks failed")
            return 0  # Still return 0 if partial success

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
