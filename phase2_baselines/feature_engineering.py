#!/usr/bin/env python3
"""
Advanced Feature Engineering for ncAA Peptides
Extracts multiple feature types: Morgan FP, MACCS, Descriptors, ncAA-specific
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem import MACCSkeys
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class AdvancedFeatureExtractor:
    """Extract comprehensive molecular features"""

    def __init__(self, fp_size=2048, radius=2, use_features=['morgan', 'maccs', 'descriptors']):
        self.fp_size = fp_size
        self.radius = radius
        self.use_features = use_features

    def extract_all_features(self, smiles_list):
        """Extract all features from SMILES list"""
        features = []

        for smiles in tqdm(smiles_list, desc="Extracting features", disable=len(smiles_list) < 100):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                features.append(None)
                continue

            feat_dict = {}

            # 1. Morgan Fingerprint (ECFP4)
            if 'morgan' in self.use_features:
                try:
                    morgan = AllChem.GetMorganFingerprintAsBitVect(
                        mol, self.radius, nBits=self.fp_size
                    )
                    feat_dict['morgan'] = np.array(morgan)
                except:
                    feat_dict['morgan'] = np.zeros(self.fp_size)

            # 2. MACCS Keys
            if 'maccs' in self.use_features:
                try:
                    maccs = MACCSkeys.GenMACCSKeys(mol)
                    feat_dict['maccs'] = np.array(maccs)
                except:
                    feat_dict['maccs'] = np.zeros(167)  # MACCS has 167 bits

            # 3. RDKit Descriptors
            if 'descriptors' in self.use_features:
                desc = self.calculate_descriptors(mol)
                feat_dict['descriptors'] = desc

            # 4. ncAA-specific features
            if 'ncaa' in self.use_features:
                ncaa_feat = self.extract_ncaa_features(mol, smiles)
                feat_dict['ncaa'] = ncaa_feat

            features.append(feat_dict)

        return features

    def calculate_descriptors(self, mol):
        """Calculate molecular descriptors"""
        desc_list = []

        try:
            # Basic properties
            desc_list.append(Descriptors.MolWt(mol))
            desc_list.append(Crippen.MolLogP(mol))
            desc_list.append(rdMolDescriptors.CalcNumHBD(mol))
            desc_list.append(rdMolDescriptors.CalcNumHBA(mol))
            desc_list.append(Descriptors.TPSA(mol))
            desc_list.append(rdMolDescriptors.CalcNumRotatableBonds(mol))
            desc_list.append(rdMolDescriptors.CalcNumAromaticRings(mol))
            desc_list.append(rdMolDescriptors.CalcNumSaturatedRings(mol))
            desc_list.append(rdMolDescriptors.CalcNumAliphaticRings(mol))

            # Charge-related
            desc_list.append(Descriptors.MaxPartialCharge(mol))
            desc_list.append(Descriptors.MinPartialCharge(mol))

            # Shape descriptors
            desc_list.append(Descriptors.RadiusOfGyration(mol))
            desc_list.append(Descriptors.Asphericity(mol))
            desc_list.append(Descriptors.Eccentricity(mol))

            # Complexity
            desc_list.append(Descriptors.BertzCT(mol))

            # Counts
            desc_list.append(mol.GetNumAtoms())
            desc_list.append(mol.GetNumBonds())
            desc_list.append(mol.GetNumHeavyAtoms())
            desc_list.append(rdMolDescriptors.CalcNumRings(mol))

            # Aromatic proportion
            num_aromatic = len([atom for atom in mol.GetAtoms() if atom.GetIsAromatic()])
            desc_list.append(num_aromatic / max(1, mol.GetNumAtoms()))

            # Additional descriptors
            desc_list.append(Descriptors.FractionCsp3(mol))
            desc_list.append(Descriptors.NumHeteroatoms(mol))
            desc_list.append(Descriptors.NumValenceElectrons(mol))
            desc_list.append(Descriptors.MolMR(mol))  # Molar refractivity

        except Exception as e:
            # Return zeros if calculation fails
            desc_list = [0.0] * 24

        return np.array(desc_list, dtype=np.float32)

    def extract_ncaa_features(self, mol, smiles):
        """Extract ncAA-specific features"""
        features = []

        # 1. Chirality detection (D-amino acids)
        features.append(1.0 if '@@' in smiles else 0.0)

        # 2. Halogenation
        halogens = ['F', 'Cl', 'Br', 'I']
        has_halogen = any(atom.GetSymbol() in halogens for atom in mol.GetAtoms())
        features.append(1.0 if has_halogen else 0.0)

        # Count each halogen
        for halogen in halogens:
            count = len([atom for atom in mol.GetAtoms() if atom.GetSymbol() == halogen])
            features.append(float(count))

        # 3. N-methylation detection
        n_methyl_pattern = Chem.MolFromSmarts('[NX3](C)')
        n_methyl_matches = len(mol.GetSubstructMatches(n_methyl_pattern)) if n_methyl_pattern else 0
        features.append(float(n_methyl_matches))

        # 4. Phosphorylation
        phospho_pattern = Chem.MolFromSmarts('P(=O)(O)')
        phospho_matches = len(mol.GetSubstructMatches(phospho_pattern)) if phospho_pattern else 0
        features.append(float(phospho_matches))

        # 5. Sulfation
        sulfate_pattern = Chem.MolFromSmarts('S(=O)(=O)')
        sulfate_matches = len(mol.GetSubstructMatches(sulfate_pattern)) if sulfate_pattern else 0
        features.append(float(sulfate_matches))

        # 6. Cyclization
        features.append(float(mol.GetRingInfo().NumRings()))

        # 7. Peptide bond count
        peptide_pattern = Chem.MolFromSmarts('[NX3][CX3](=[OX1])[#6]')
        peptide_bonds = len(mol.GetSubstructMatches(peptide_pattern)) if peptide_pattern else 0
        features.append(float(peptide_bonds))

        # 8. Estimated amino acid count
        estimated_aa = peptide_bonds + 1 if peptide_bonds > 0 else 1
        features.append(float(estimated_aa))

        # 9. Proline-like rings (pyrrolidine)
        proline_pattern = Chem.MolFromSmarts('C1CCCN1')
        proline_count = len(mol.GetSubstructMatches(proline_pattern)) if proline_pattern else 0
        features.append(float(proline_count))

        # 10. Aromatic amino acids (Phe, Tyr, Trp)
        aromatic_aa = 0
        phe_pattern = Chem.MolFromSmarts('Cc1ccccc1')
        if phe_pattern:
            aromatic_aa += len(mol.GetSubstructMatches(phe_pattern))
        features.append(float(aromatic_aa))

        return np.array(features, dtype=np.float32)

    def features_to_array(self, feature_dicts, feature_types=None):
        """Convert list of feature dicts to numpy array"""
        if feature_types is None:
            feature_types = self.use_features

        # Filter out None values
        valid_features = [f for f in feature_dicts if f is not None]

        if len(valid_features) == 0:
            return None

        # Concatenate features
        feature_arrays = []
        for feat_type in feature_types:
            if feat_type in valid_features[0]:
                feat_arrays = np.vstack([f[feat_type] for f in valid_features])
                feature_arrays.append(feat_arrays)

        if len(feature_arrays) == 0:
            return None

        return np.hstack(feature_arrays)

    def get_feature_names(self):
        """Get feature names for interpretation"""
        names = []

        if 'morgan' in self.use_features:
            names.extend([f'Morgan_{i}' for i in range(self.fp_size)])

        if 'maccs' in self.use_features:
            names.extend([f'MACCS_{i}' for i in range(167)])

        if 'descriptors' in self.use_features:
            desc_names = [
                'MW', 'LogP', 'HBD', 'HBA', 'TPSA', 'RotBonds',
                'AromaticRings', 'SaturatedRings', 'AliphaticRings',
                'MaxPartialCharge', 'MinPartialCharge',
                'RadiusOfGyration', 'Asphericity', 'Eccentricity',
                'BertzCT', 'NumAtoms', 'NumBonds', 'NumHeavyAtoms',
                'NumRings', 'AromaticProportion', 'FractionCsp3',
                'NumHeteroatoms', 'NumValenceElectrons', 'MolMR'
            ]
            names.extend(desc_names)

        if 'ncaa' in self.use_features:
            ncaa_names = [
                'Has_Chirality', 'Has_Halogen', 'Num_F', 'Num_Cl', 'Num_Br', 'Num_I',
                'N_Methylation', 'Phosphorylation', 'Sulfation', 'Num_Rings',
                'Peptide_Bonds', 'Estimated_AA', 'Proline_Count', 'Aromatic_AA'
            ]
            names.extend(ncaa_names)

        return names


if __name__ == "__main__":
    # Test
    test_smiles = [
        "CC(C)C[C@H]1C(=O)N[C@@H](Cc2ccccc2)C(=O)N[C@H](C)C(=O)N(C)[C@H](CC(C)C)C(=O)N[C@H](CC(C)C)C(=O)N2CCC[C@@H]2C(=O)N1C"
    ]

    extractor = AdvancedFeatureExtractor(use_features=['morgan', 'maccs', 'descriptors', 'ncaa'])
    features = extractor.extract_all_features(test_smiles)

    print("Feature extraction test:")
    print(f"  Morgan FP shape: {features[0]['morgan'].shape}")
    print(f"  MACCS shape: {features[0]['maccs'].shape}")
    print(f"  Descriptors shape: {features[0]['descriptors'].shape}")
    print(f"  ncAA features shape: {features[0]['ncaa'].shape}")

    # Convert to array
    X = extractor.features_to_array(features)
    print(f"\nCombined feature shape: {X.shape}")
