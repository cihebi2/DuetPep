#!/usr/bin/env python3
"""
Test 3: Knowledge Graph Construction (100 molecules)

Task:
- Read 100 SMILES from train.csv
- Detect ncAA modifications (D-AA, Halogen, N-Me, Cyclic)
- Compute Tanimoto similarity (threshold >= 0.7)
- Build NetworkX MultiDiGraph
- Add nodes (molecule, modification, property) and edges (HAS_MOD, SIMILAR_TO, HAS_PROPERTY, CAUSES)
- Generate visualization
- Validate and report results
"""

import os
import sys
import pickle
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


class ModificationDetector:
    """Detect ncAA modifications in peptide SMILES"""

    @staticmethod
    def detect_d_amino_acid(smiles):
        """Detect D-amino acids by checking stereochemistry"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        # Look for D- or d- patterns in SMILES
        # D-amino acids typically have opposite stereochemistry
        if 'D-' in smiles or 'd-' in smiles:
            return True

        # Check for inverted stereochemistry patterns
        # @@H pattern (R configuration) often indicates D-amino acid
        count_r = smiles.count('@@H')
        count_s = smiles.count('@H')

        # If more R than S configurations, likely contains D-amino acids
        return count_r > count_s and count_r > 2

    @staticmethod
    def detect_halogenation(smiles):
        """Detect halogen atoms (F, Cl, Br)"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        halogens = {'F': 0, 'Cl': 0, 'Br': 0}

        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol in halogens:
                halogens[symbol] += 1

        return {k: v for k, v in halogens.items() if v > 0}

    @staticmethod
    def detect_n_methylation(smiles):
        """Detect N-methylation patterns"""
        # Look for N-Me, NMe, N(C), or N-methyl patterns
        patterns = ['N(C)', 'N[C]', 'NC(=O)']

        # Check SMILES string patterns
        if 'N(C)' in smiles:
            return True

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        # Count N atoms with methyl groups
        count = 0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'N':
                # Check if N is connected to a methyl carbon
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() == 'C' and neighbor.GetDegree() == 1:
                        # Could be N-methylation
                        count += 1

        return count > 0

    @staticmethod
    def detect_cyclization(smiles):
        """Detect cyclic structures"""
        # Look for cyclic patterns in SMILES
        if 'c[' in smiles.lower() or 'cyclo' in smiles.lower():
            return True

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        # Count rings
        ring_info = mol.GetRingInfo()
        num_rings = ring_info.NumRings()

        # Peptides typically have at least some rings if cyclic
        return num_rings >= 2


class KnowledgeGraphBuilder:
    """Build knowledge graph from molecular data"""

    def __init__(self, similarity_threshold=0.7):
        self.G = nx.MultiDiGraph()
        self.similarity_threshold = similarity_threshold
        self.detector = ModificationDetector()

        # Statistics for causal relationships
        self.mod_property_stats = defaultdict(lambda: defaultdict(int))

    def add_molecule_node(self, mol_id, smiles, properties):
        """Add a molecule node"""
        self.G.add_node(
            mol_id,
            type='molecule',
            smiles=smiles,
            **properties
        )

    def add_modification_node(self, mod_name, category):
        """Add a modification node"""
        if not self.G.has_node(mod_name):
            self.G.add_node(
                mod_name,
                type='modification',
                category=category
            )

    def add_property_node(self, prop_name):
        """Add a property node"""
        if not self.G.has_node(prop_name):
            self.G.add_node(
                prop_name,
                type='property'
            )

    def add_has_mod_edge(self, mol_id, mod_name):
        """Add HAS_MOD edge"""
        self.G.add_edge(mol_id, mod_name, type='HAS_MOD')

    def add_similar_to_edge(self, mol1, mol2, weight):
        """Add SIMILAR_TO edge"""
        self.G.add_edge(mol1, mol2, type='SIMILAR_TO', weight=weight)

    def add_has_property_edge(self, mol_id, prop_name):
        """Add HAS_PROPERTY edge"""
        self.G.add_edge(mol_id, prop_name, type='HAS_PROPERTY')

    def add_causes_edge(self, mod_name, prop_name, confidence):
        """Add CAUSES edge"""
        self.G.add_edge(mod_name, prop_name, type='CAUSES', confidence=confidence)

    def detect_modifications(self, smiles):
        """Detect all modifications for a molecule"""
        modifications = []

        # D-amino acid
        if self.detector.detect_d_amino_acid(smiles):
            modifications.append(('D-AA', 'd_amino_acid'))

        # Halogenation
        halogens = self.detector.detect_halogenation(smiles)
        for halogen in halogens:
            modifications.append((halogen, 'halogen'))

        # N-methylation
        if self.detector.detect_n_methylation(smiles):
            modifications.append(('N-Me', 'n_methylation'))

        # Cyclization
        if self.detector.detect_cyclization(smiles):
            modifications.append(('Cyclic', 'cyclization'))

        return modifications

    def compute_similarity(self, smiles1, smiles2):
        """Compute Tanimoto similarity between two molecules"""
        try:
            mol1 = Chem.MolFromSmiles(smiles1)
            mol2 = Chem.MolFromSmiles(smiles2)

            if mol1 is None or mol2 is None:
                return 0.0

            fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius=2, nBits=2048)
            fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius=2, nBits=2048)

            similarity = DataStructs.TanimotoSimilarity(fp1, fp2)
            return similarity
        except:
            return 0.0

    def categorize_property(self, value, thresholds):
        """Categorize continuous property value"""
        low, high = thresholds
        if value >= high:
            return 'high'
        elif value <= low:
            return 'low'
        else:
            return 'medium'

    def build_from_data(self, df):
        """Build knowledge graph from dataframe"""
        logger.info("Processing {} molecules...".format(len(df)))

        # Step 1: Add molecule nodes and detect modifications
        mol_modifications = {}
        mol_properties = {}

        for idx, row in df.iterrows():
            mol_id = f"mol_{idx}"
            smiles = row['smiles']

            # Placeholder properties (would come from CSV if available)
            # Using molecular descriptors as proxies
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                # Use molecular weight and logP as proxy properties
                mw = Descriptors.MolWt(mol)
                logp = Descriptors.MolLogP(mol)

                properties = {
                    'mol_weight': mw,
                    'log_p': logp
                }
            else:
                properties = {}

            # Add molecule node
            self.add_molecule_node(mol_id, smiles, properties)

            # Detect modifications
            modifications = self.detect_modifications(smiles)
            mol_modifications[mol_id] = modifications
            mol_properties[mol_id] = properties

            # Add modification nodes and HAS_MOD edges
            for mod_name, category in modifications:
                self.add_modification_node(mod_name, category)
                self.add_has_mod_edge(mol_id, mod_name)

        # Log detected modifications
        logger.info("\nDetected modifications:")
        mod_counts = defaultdict(int)
        for mods in mol_modifications.values():
            for mod_name, _ in mods:
                mod_counts[mod_name] += 1

        for mod_name, count in sorted(mod_counts.items()):
            logger.info(f"  - {mod_name}: {count} molecules")

        # Step 2: Compute similarities
        logger.info(f"\nComputing similarity (Tanimoto threshold={self.similarity_threshold})...")
        smiles_list = df['smiles'].tolist()
        mol_ids = [f"mol_{i}" for i in range(len(df))]

        total_pairs = len(smiles_list) * (len(smiles_list) - 1) // 2
        similar_pairs = 0

        for i in range(len(smiles_list)):
            for j in range(i + 1, len(smiles_list)):
                sim = self.compute_similarity(smiles_list[i], smiles_list[j])
                if sim >= self.similarity_threshold:
                    self.add_similar_to_edge(mol_ids[i], mol_ids[j], sim)
                    similar_pairs += 1

        logger.info(f"  - Total pairs checked: {total_pairs:,}")
        logger.info(f"  - Similar pairs found: {similar_pairs} ({similar_pairs/total_pairs*100:.1f}%)")

        # Step 3: Add property nodes and edges
        # Categorize molecular properties
        if mol_properties:
            mws = [p.get('mol_weight', 0) for p in mol_properties.values()]
            logps = [p.get('log_p', 0) for p in mol_properties.values()]

            # Define thresholds (33rd and 67th percentiles)
            if mws:
                mw_low = np.percentile(mws, 33)
                mw_high = np.percentile(mws, 67)

                logp_low = np.percentile(logps, 33)
                logp_high = np.percentile(logps, 67)

                # Add property nodes
                for prop_type in ['high_mw', 'low_mw', 'high_logp', 'low_logp']:
                    self.add_property_node(prop_type)

                # Add HAS_PROPERTY edges
                for mol_id, props in mol_properties.items():
                    mw = props.get('mol_weight', 0)
                    logp = props.get('log_p', 0)

                    if mw >= mw_high:
                        self.add_has_property_edge(mol_id, 'high_mw')
                    elif mw <= mw_low:
                        self.add_has_property_edge(mol_id, 'low_mw')

                    if logp >= logp_high:
                        self.add_has_property_edge(mol_id, 'high_logp')
                    elif logp <= logp_low:
                        self.add_has_property_edge(mol_id, 'low_logp')

                    # Track statistics for causal analysis
                    for mod_name, _ in mol_modifications.get(mol_id, []):
                        if mw >= mw_high:
                            self.mod_property_stats[mod_name]['high_mw'] += 1
                        if logp >= logp_high:
                            self.mod_property_stats[mod_name]['high_logp'] += 1

        # Step 4: Statistical analysis for causal edges
        logger.info("\nStatistical findings:")
        for mod_name, prop_counts in self.mod_property_stats.items():
            total_mods = mod_counts.get(mod_name, 0)
            if total_mods > 0:
                for prop_name, count in prop_counts.items():
                    confidence = count / total_mods
                    if confidence >= 0.5:  # At least 50% confidence
                        self.add_causes_edge(mod_name, prop_name, confidence)
                        logger.info(f"  - {mod_name} → {prop_name} (confidence: {confidence:.2f}, n={count}/{total_mods})")

    def get_statistics(self):
        """Get graph statistics"""
        node_types = defaultdict(int)
        for node in self.G.nodes():
            node_types[self.G.nodes[node]['type']] += 1

        edge_types = defaultdict(int)
        for u, v, data in self.G.edges(data=True):
            edge_types[data['type']] += 1

        return {
            'num_nodes': len(self.G.nodes()),
            'num_edges': len(self.G.edges()),
            'node_types': dict(node_types),
            'edge_types': dict(edge_types)
        }

    def visualize(self, output_path):
        """Generate visualization"""
        plt.figure(figsize=(16, 12))

        # Use spring layout
        pos = nx.spring_layout(self.G, k=0.5, iterations=50, seed=42)

        # Separate nodes by type
        molecule_nodes = [n for n in self.G.nodes() if self.G.nodes[n]['type'] == 'molecule']
        modification_nodes = [n for n in self.G.nodes() if self.G.nodes[n]['type'] == 'modification']
        property_nodes = [n for n in self.G.nodes() if self.G.nodes[n]['type'] == 'property']

        # Draw nodes
        nx.draw_networkx_nodes(self.G, pos, nodelist=molecule_nodes,
                               node_color='lightblue', node_size=30, alpha=0.6, label='Molecules')
        nx.draw_networkx_nodes(self.G, pos, nodelist=modification_nodes,
                               node_color='orange', node_size=200, alpha=0.8, label='Modifications')
        nx.draw_networkx_nodes(self.G, pos, nodelist=property_nodes,
                               node_color='lightgreen', node_size=200, alpha=0.8, label='Properties')

        # Draw edges (simplified, too many to show all)
        # Only show modification and property edges
        mod_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d['type'] in ['HAS_MOD', 'CAUSES', 'HAS_PROPERTY']]
        nx.draw_networkx_edges(self.G, pos, edgelist=mod_edges, alpha=0.3, width=0.5, arrows=True, arrowsize=5)

        # Draw labels for modification and property nodes
        labels = {n: n for n in modification_nodes + property_nodes}
        nx.draw_networkx_labels(self.G, pos, labels=labels, font_size=8)

        plt.legend()
        plt.title('Knowledge Graph Visualization (100 Molecules)', fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Visualization saved to: {output_path}")
        plt.close()


def validate_graph(kg_builder):
    """Validate graph against criteria"""
    logger.info("\nValidation:")

    stats = kg_builder.get_statistics()
    G = kg_builder.G

    passed = True

    # 1. Node count in range [100, 200]
    num_nodes = stats['num_nodes']
    check1 = 100 <= num_nodes <= 200
    logger.info(f"  {'✓' if check1 else '✗'} Node count in range [100, 200]: {num_nodes} {'✓' if check1 else '✗'}")
    passed = passed and check1

    # 2. Edge count >= 150
    num_edges = stats['num_edges']
    check2 = num_edges >= 150
    logger.info(f"  {'✓' if check2 else '✗'} Edge count >= 150: {num_edges} {'✓' if check2 else '✗'}")
    passed = passed and check2

    # 3. Node types correct
    node_types = stats['node_types']
    check3 = (node_types.get('molecule', 0) == 100 and
              node_types.get('modification', 0) >= 1 and
              node_types.get('property', 0) >= 1)
    logger.info(f"  {'✓' if check3 else '✗'} Node types correct ({node_types.get('molecule', 0)} mol + {node_types.get('modification', 0)} mod + {node_types.get('property', 0)} prop)")
    passed = passed and check3

    # 4. All edge types present
    edge_types = stats['edge_types']
    required_edge_types = {'HAS_MOD', 'SIMILAR_TO', 'HAS_PROPERTY'}
    check4 = required_edge_types.issubset(set(edge_types.keys()))
    logger.info(f"  {'✓' if check4 else '✗'} All edge types present: {', '.join(edge_types.keys())}")
    passed = passed and check4

    # 5. Similarity weights in [0.7, 1.0]
    sim_edges = [(u, v, d['weight']) for u, v, d in G.edges(data=True) if d['type'] == 'SIMILAR_TO']
    if sim_edges:
        weights = [w for _, _, w in sim_edges]
        check5 = all(0.7 <= w <= 1.0 for w in weights)
        logger.info(f"  {'✓' if check5 else '✗'} Similarity weights in [0.7, 1.0]: range [{min(weights):.2f}, {max(weights):.2f}]")
        passed = passed and check5
    else:
        logger.info("  ✓ No similarity edges to check")

    return passed


def main():
    """Main test function"""
    print("=" * 40)
    print("Test 3: Knowledge Graph Construction")
    print("=" * 40)
    print()

    # Setup paths
    data_path = "/root/private_data/aa_peptide/student/data/ncaa_peptides/train.csv"
    output_dir = Path("/root/private_data/aa_peptide/student/tests/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    kg_pkl_path = output_dir / "test3_kg.pkl"
    viz_path = output_dir / "test3_kg_viz.png"
    log_path = output_dir / "test3.log"

    # Setup file logging
    file_handler = logging.FileHandler(log_path, mode='w')
    file_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(file_handler)

    try:
        # Load data
        logger.info(f"Loading data from: {data_path}")
        df = pd.read_csv(data_path)

        # Take first 100 samples
        df = df.head(100)
        logger.info(f"Using first 100 samples\n")

        # Build knowledge graph
        kg_builder = KnowledgeGraphBuilder(similarity_threshold=0.7)
        kg_builder.build_from_data(df)

        # Print statistics
        stats = kg_builder.get_statistics()
        logger.info("\nBuilding graph...")
        logger.info(f"  - Molecule nodes: {stats['node_types'].get('molecule', 0)}")
        logger.info(f"  - Modification nodes: {stats['node_types'].get('modification', 0)}")
        logger.info(f"  - Property nodes: {stats['node_types'].get('property', 0)}")
        logger.info(f"  - Total nodes: {stats['num_nodes']}")
        logger.info("")
        logger.info(f"  - HAS_MOD edges: {stats['edge_types'].get('HAS_MOD', 0)}")
        logger.info(f"  - SIMILAR_TO edges: {stats['edge_types'].get('SIMILAR_TO', 0)}")
        logger.info(f"  - HAS_PROPERTY edges: {stats['edge_types'].get('HAS_PROPERTY', 0)}")
        logger.info(f"  - CAUSES edges: {stats['edge_types'].get('CAUSES', 0)}")
        logger.info(f"  - Total edges: {stats['num_edges']}")

        # Validate
        passed = validate_graph(kg_builder)

        # Save graph
        with open(kg_pkl_path, 'wb') as f:
            pickle.dump(kg_builder.G, f)
        logger.info(f"\nOutput saved to: {kg_pkl_path}")

        # Generate visualization
        kg_builder.visualize(viz_path)

        # Final result
        logger.info("")
        if passed:
            logger.info("RESULT: PASS ✅")
            logger.info("")
            logger.info("=" * 40)
            print("\nRESULT: PASS ✅")
            return 0
        else:
            logger.info("RESULT: FAIL ❌")
            logger.info("")
            logger.info("=" * 40)
            print("\nRESULT: FAIL ❌")
            return 1

    except Exception as e:
        logger.error(f"\nERROR: {str(e)}")
        logger.error("RESULT: FAIL ❌")
        print(f"\nERROR: {str(e)}")
        print("RESULT: FAIL ❌")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
