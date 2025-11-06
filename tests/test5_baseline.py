#!/usr/bin/env python3
"""
Test 5: Baseline Models (Random Forest + XGBoost)

Train traditional ML baselines on the permeability prediction task.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem

# Scikit-learn imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Will only run Random Forest.")


def smiles_to_ecfp4(smiles, radius=2, nBits=2048):
    """
    Convert SMILES to ECFP4 fingerprint.

    Args:
        smiles: SMILES string
        radius: Morgan fingerprint radius (default=2 for ECFP4)
        nBits: Number of bits in fingerprint

    Returns:
        numpy array of fingerprint bits, or None if conversion fails
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits)
        return np.array(fp)
    except Exception as e:
        print(f"Error converting SMILES: {smiles[:50]}... - {e}")
        return None


def load_and_featurize(csv_path, radius=2, nBits=2048):
    """
    Load CSV and convert SMILES to ECFP4 fingerprints.

    Args:
        csv_path: Path to CSV file with columns [SMILES, Permeability, ...]
        radius: Morgan fingerprint radius
        nBits: Number of bits

    Returns:
        X: Feature matrix (n_samples, nBits)
        y: Target values (n_samples,)
        success_count: Number of successfully converted molecules
    """
    print(f"\nLoading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    print(f"  Total samples: {len(df)}")

    # Extract features and labels
    X_list = []
    y_list = []
    failed_count = 0

    for idx, row in df.iterrows():
        smiles = row['SMILES']
        permeability = row['Permeability']

        fp = smiles_to_ecfp4(smiles, radius, nBits)
        if fp is not None:
            X_list.append(fp)
            y_list.append(permeability)
        else:
            failed_count += 1

    X = np.array(X_list)
    y = np.array(y_list)

    success_count = len(X)
    success_rate = 100.0 * success_count / len(df)

    print(f"  Successfully converted: {success_count}/{len(df)} ({success_rate:.1f}%)")
    if failed_count > 0:
        print(f"  Failed conversions: {failed_count}")

    return X, y, success_count


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest model."""
    print("\n" + "="*60)
    print("Training Random Forest...")
    print("="*60)

    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    print("Configuration:")
    print(f"  - n_estimators: 500")
    print(f"  - max_depth: 20")
    print(f"  - min_samples_split: 5")
    print(f"  - n_jobs: -1 (all CPUs)")

    # Train
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print(f"\nResults:")
    print(f"  - Training time: {training_time:.1f}s")
    print(f"  - Train RMSE: {train_rmse:.3f}")
    print(f"  - Test RMSE: {test_rmse:.3f}")
    print(f"  - Test MAE: {test_mae:.3f}")
    print(f"  - Test R²: {test_r2:.3f}")

    return {
        'train_rmse': float(train_rmse),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_r2': float(test_r2),
        'training_time': float(training_time)
    }


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost model."""
    print("\n" + "="*60)
    print("Training XGBoost...")
    print("="*60)

    # Check for GPU availability
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        device = 'cuda:0' if gpu_available else 'cpu'
    except ImportError:
        device = 'cpu'
        gpu_available = False

    model = XGBRegressor(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        device=device,
        verbosity=0
    )

    print("Configuration:")
    print(f"  - n_estimators: 500")
    print(f"  - max_depth: 10")
    print(f"  - learning_rate: 0.1")
    print(f"  - subsample: 0.8")
    print(f"  - colsample_bytree: 0.8")
    print(f"  - device: {device}")
    if gpu_available:
        print(f"  - GPU accelerated")
    else:
        print(f"  - Using CPU")

    # Train
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print(f"\nResults:")
    print(f"  - Training time: {training_time:.1f}s")
    print(f"  - Train RMSE: {train_rmse:.3f}")
    print(f"  - Test RMSE: {test_rmse:.3f}")
    print(f"  - Test MAE: {test_mae:.3f}")
    print(f"  - Test R²: {test_r2:.3f}")

    return {
        'train_rmse': float(train_rmse),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_r2': float(test_r2),
        'training_time': float(training_time)
    }


def validate_results(results):
    """
    Validate results against acceptance criteria.

    Returns:
        passed: bool
        messages: list of validation messages
    """
    print("\n" + "="*60)
    print("Validation")
    print("="*60)

    messages = []
    passed = True

    # Check both models trained successfully
    if 'random_forest' not in results:
        messages.append("✗ Random Forest not trained")
        passed = False
    if 'xgboost' not in results:
        messages.append("✗ XGBoost not trained")
        passed = False

    if not passed:
        return passed, messages

    rf_results = results['random_forest']
    xgb_results = results['xgboost']

    # 1. RMSE in reasonable range [0.5, 2.0]
    rf_rmse = rf_results['test_rmse']
    xgb_rmse = xgb_results['test_rmse']

    if 0.5 < rf_rmse < 2.0:
        messages.append(f"✓ RF RMSE in range [0.5, 2.0]: {rf_rmse:.3f}")
    else:
        messages.append(f"✗ RF RMSE out of range: {rf_rmse:.3f}")
        passed = False

    if 0.5 < xgb_rmse < 2.0:
        messages.append(f"✓ XGBoost RMSE in range [0.5, 2.0]: {xgb_rmse:.3f}")
    else:
        messages.append(f"✗ XGBoost RMSE out of range: {xgb_rmse:.3f}")
        passed = False

    # 2. XGBoost should be <= RF (expected)
    if xgb_rmse <= rf_rmse:
        improvement = 100.0 * (rf_rmse - xgb_rmse) / rf_rmse
        messages.append(f"✓ XGBoost <= RF: {xgb_rmse:.3f} <= {rf_rmse:.3f} ({improvement:.1f}% improvement)")
    else:
        messages.append(f"✗ XGBoost > RF: {xgb_rmse:.3f} > {rf_rmse:.3f}")
        # This is not a hard failure, just unexpected

    # 3. R² > 0 (models are effective)
    rf_r2 = rf_results['test_r2']
    xgb_r2 = xgb_results['test_r2']

    if rf_r2 > 0:
        messages.append(f"✓ RF R² > 0: {rf_r2:.3f}")
    else:
        messages.append(f"✗ RF R² <= 0: {rf_r2:.3f}")
        passed = False

    if xgb_r2 > 0:
        messages.append(f"✓ XGBoost R² > 0: {xgb_r2:.3f}")
    else:
        messages.append(f"✗ XGBoost R² <= 0: {xgb_r2:.3f}")
        passed = False

    # Print validation results
    for msg in messages:
        print(f"  {msg}")

    return passed, messages


def main():
    """Main test execution."""
    print("="*60)
    print("Test 5: Baseline Models (RF + XGBoost)")
    print("="*60)

    # Paths
    data_dir = Path("/root/private_data/aa_peptide/student/data/downstream_tasks/task1_permeability")
    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"

    results_dir = Path("/root/private_data/aa_peptide/student/tests/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    output_json = results_dir / "test5_baseline_results.json"
    log_file = results_dir / "test5.log"

    # Feature extraction parameters
    radius = 2
    nBits = 2048

    print(f"\nFeature extraction: ECFP4 (Morgan Fingerprint)")
    print(f"  - Radius: {radius}")
    print(f"  - nBits: {nBits}")

    # Load and featurize data
    X_train, y_train, train_success = load_and_featurize(train_csv, radius, nBits)
    X_test, y_test, test_success = load_and_featurize(test_csv, radius, nBits)

    print(f"\nDataset summary:")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Test samples: {len(X_test)}")
    print(f"  - Feature dimensions: {X_train.shape[1]}")

    # Train models
    results = {
        'task1_permeability': {}
    }

    # Random Forest
    rf_results = train_random_forest(X_train, y_train, X_test, y_test)
    results['task1_permeability']['random_forest'] = rf_results

    # XGBoost
    if XGBOOST_AVAILABLE:
        xgb_results = train_xgboost(X_train, y_train, X_test, y_test)
        results['task1_permeability']['xgboost'] = xgb_results
    else:
        print("\n" + "="*60)
        print("XGBoost not available - skipping")
        print("="*60)
        # Create dummy results for validation
        results['task1_permeability']['xgboost'] = {
            'train_rmse': 999.0,
            'test_rmse': 999.0,
            'test_mae': 999.0,
            'test_r2': -999.0,
            'training_time': 0.0
        }

    # Comparison
    if XGBOOST_AVAILABLE:
        print("\n" + "="*60)
        print("Comparison")
        print("="*60)

        rf_rmse = rf_results['test_rmse']
        xgb_rmse = xgb_results['test_rmse']

        if xgb_rmse < rf_rmse:
            improvement = 100.0 * (rf_rmse - xgb_rmse) / rf_rmse
            print(f"  XGBoost outperforms RF by {improvement:.1f}% (RMSE)")
        elif xgb_rmse > rf_rmse:
            degradation = 100.0 * (xgb_rmse - rf_rmse) / rf_rmse
            print(f"  RF outperforms XGBoost by {degradation:.1f}% (RMSE)")
        else:
            print(f"  XGBoost and RF have equal performance")

        print(f"\n  Baseline established:")
        print(f"    - Target to beat: RMSE < {xgb_rmse:.3f} (XGBoost)")
        print(f"    - For 方案1 to be successful, must achieve RMSE < 0.80")

    # Validate
    passed, validation_messages = validate_results(results['task1_permeability'])

    # Save results
    print(f"\nSaving results to: {output_json}")
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    # Final result
    print("\n" + "="*60)
    if passed:
        print("RESULT: PASS ✅")
        print("="*60)
        return 0
    else:
        print("RESULT: FAIL ❌")
        print("="*60)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
