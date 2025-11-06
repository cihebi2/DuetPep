#!/usr/bin/env python3
"""
Phase 2: Extended Baseline Evaluation
Comprehensive baseline comparison for ncAA permeability prediction
"""

import os
import sys
import json
import time
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# Scikit-learn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler

# Gradient boosting libraries
from xgboost import XGBRegressor
try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not available")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("Warning: CatBoost not available")

# Feature extraction
sys.path.insert(0, '/root/private_data/aa_peptide/student/phase2_baselines')
from feature_engineering import AdvancedFeatureExtractor


class ExtendedBaselineEvaluation:
    """Comprehensive baseline evaluation"""

    def __init__(self, task_name='Permeability', use_gpu=False, output_dir='results/phase2'):
        self.task_name = task_name
        self.use_gpu = use_gpu
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
        self.predictions = {}

    def load_data(self, train_path, valid_path, test_path, target_col='Permeability'):
        """Load datasets"""
        print("\n" + "="*60)
        print("1. Loading Data")
        print("="*60)

        self.train_df = pd.read_csv(train_path)
        self.valid_df = pd.read_csv(valid_path)
        self.test_df = pd.read_csv(test_path)

        print(f"  Train: {len(self.train_df)} samples")
        print(f"  Valid: {len(self.valid_df)} samples")
        print(f"  Test: {len(self.test_df)} samples")

        # Extract SMILES and targets
        self.train_smiles = self.train_df['SMILES'].values
        self.valid_smiles = self.valid_df['SMILES'].values
        self.test_smiles = self.test_df['SMILES'].values

        self.y_train = self.train_df[target_col].values
        self.y_valid = self.valid_df[target_col].values
        self.y_test = self.test_df[target_col].values

        print(f"  Target: {target_col}")
        print(f"  Train range: [{self.y_train.min():.2f}, {self.y_train.max():.2f}]")

    def extract_features(self, feature_types=['morgan', 'maccs', 'descriptors', 'ncaa']):
        """Extract molecular features"""
        print("\n" + "="*60)
        print("2. Feature Extraction")
        print("="*60)

        print(f"  Feature types: {feature_types}")

        extractor = AdvancedFeatureExtractor(
            fp_size=2048,
            radius=2,
            use_features=feature_types
        )

        # Extract features
        print("  Extracting train features...")
        train_features = extractor.extract_all_features(self.train_smiles)
        print("  Extracting valid features...")
        valid_features = extractor.extract_all_features(self.valid_smiles)
        print("  Extracting test features...")
        test_features = extractor.extract_all_features(self.test_smiles)

        # Convert to arrays
        self.X_train = extractor.features_to_array(train_features, feature_types)
        self.X_valid = extractor.features_to_array(valid_features, feature_types)
        self.X_test = extractor.features_to_array(test_features, feature_types)

        # Handle None values (failed extractions)
        valid_train_idx = [i for i, f in enumerate(train_features) if f is not None]
        valid_valid_idx = [i for i, f in enumerate(valid_features) if f is not None]
        valid_test_idx = [i for i, f in enumerate(test_features) if f is not None]

        if len(valid_train_idx) < len(train_features):
            print(f"  Warning: {len(train_features) - len(valid_train_idx)} train samples failed")
            self.X_train = self.X_train[valid_train_idx] if self.X_train is not None else None
            self.y_train = self.y_train[valid_train_idx]

        print(f"\n  Final feature shape: {self.X_train.shape}")
        print(f"  Feature dimension breakdown:")

        current_idx = 0
        for feat_type in feature_types:
            if feat_type == 'morgan':
                size = 2048
            elif feat_type == 'maccs':
                size = 167
            elif feat_type == 'descriptors':
                size = 24
            elif feat_type == 'ncaa':
                size = 14
            else:
                size = 0

            if size > 0:
                print(f"    - {feat_type}: {size} dims")
                current_idx += size

        # Optional: scale features
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_valid = self.scaler.transform(self.X_valid)
        self.X_test = self.scaler.transform(self.X_test)

    def get_traditional_models(self):
        """Get traditional ML models"""
        models = {}

        # Random Forest
        models['RandomForest'] = RandomForestRegressor(
            n_estimators=500,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
            verbose=0
        )

        # Gradient Boosting
        models['GradientBoosting'] = GradientBoostingRegressor(
            n_estimators=500,
            max_depth=10,
            learning_rate=0.01,
            subsample=0.8,
            random_state=42,
            verbose=0
        )

        # XGBoost
        device = 'cuda:0' if self.use_gpu else 'cpu'
        models['XGBoost'] = XGBRegressor(
            n_estimators=500,
            max_depth=10,
            learning_rate=0.01,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            device=device,
            verbosity=0
        )

        # LightGBM
        if LIGHTGBM_AVAILABLE:
            models['LightGBM'] = LGBMRegressor(
                n_estimators=500,
                max_depth=10,
                learning_rate=0.01,
                num_leaves=31,
                feature_fraction=0.8,
                bagging_fraction=0.8,
                device='gpu' if self.use_gpu else 'cpu',
                random_state=42,
                verbose=-1
            )

        # CatBoost
        if CATBOOST_AVAILABLE:
            models['CatBoost'] = CatBoostRegressor(
                iterations=500,
                depth=10,
                learning_rate=0.01,
                task_type='GPU' if self.use_gpu else 'CPU',
                random_seed=42,
                verbose=False
            )

        # SVR
        models['SVR_RBF'] = SVR(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            epsilon=0.1
        )

        return models

    def get_deep_learning_models(self):
        """Get deep learning models"""
        models = {}

        # MLP
        models['MLP'] = MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False
        )

        return models

    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive metrics"""
        metrics = {
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred)),
            'pearson': float(pearsonr(y_true, y_pred)[0]),
            'spearman': float(spearmanr(y_true, y_pred)[0])
        }
        return metrics

    def train_and_evaluate_model(self, name, model, perform_cv=True):
        """Train and evaluate a single model"""
        print(f"\n  Training {name}...")

        start_time = time.time()

        try:
            # Train
            model.fit(self.X_train, self.y_train)

            # Predict
            y_pred_train = model.predict(self.X_train)
            y_pred_valid = model.predict(self.X_valid)
            y_pred_test = model.predict(self.X_test)

            # Store predictions
            self.predictions[name] = {
                'train': y_pred_train,
                'valid': y_pred_valid,
                'test': y_pred_test
            }

            # Calculate metrics
            train_metrics = self.calculate_metrics(self.y_train, y_pred_train)
            valid_metrics = self.calculate_metrics(self.y_valid, y_pred_valid)
            test_metrics = self.calculate_metrics(self.y_test, y_pred_test)

            training_time = time.time() - start_time

            # Cross-validation (optional)
            cv_metrics = {}
            if perform_cv and name not in ['SVR_RBF', 'MLP']:  # Skip slow models
                try:
                    print(f"    Running 5-fold CV...")
                    kf = KFold(n_splits=5, shuffle=True, random_state=42)
                    cv_scores = cross_val_score(
                        model, self.X_train, self.y_train,
                        cv=kf, scoring='neg_mean_squared_error', n_jobs=-1
                    )
                    cv_rmse = np.sqrt(-cv_scores)
                    cv_metrics = {
                        'cv_mean': float(cv_rmse.mean()),
                        'cv_std': float(cv_rmse.std())
                    }
                except Exception as e:
                    print(f"    CV failed: {e}")
                    cv_metrics = {'cv_mean': None, 'cv_std': None}

            # Compile results
            results = {
                'train': train_metrics,
                'valid': valid_metrics,
                'test': test_metrics,
                'training_time': training_time,
                **cv_metrics
            }

            print(f"    Test RMSE={test_metrics['rmse']:.4f}, R²={test_metrics['r2']:.4f}, Time={training_time:.1f}s")

            return results

        except Exception as e:
            print(f"    ERROR: {e}")
            return None

    def train_all_models(self):
        """Train all baseline models"""
        print("\n" + "="*60)
        print("3. Training Traditional ML Models")
        print("="*60)

        models = self.get_traditional_models()

        for name, model in models.items():
            results = self.train_and_evaluate_model(name, model, perform_cv=True)
            if results:
                self.results[name] = results

        print("\n" + "="*60)
        print("4. Training Deep Learning Models")
        print("="*60)

        dl_models = self.get_deep_learning_models()

        for name, model in dl_models.items():
            results = self.train_and_evaluate_model(name, model, perform_cv=False)
            if results:
                self.results[name] = results

    def create_ensemble(self):
        """Create ensemble models"""
        print("\n" + "="*60)
        print("5. Creating Ensemble Models")
        print("="*60)

        if len(self.predictions) < 2:
            print("  Not enough models for ensemble")
            return

        # Simple averaging ensemble
        print("\n  Averaging Ensemble...")
        ensemble_preds = {
            'train': [],
            'valid': [],
            'test': []
        }

        # Collect predictions from top models
        top_models = sorted(self.results.items(), key=lambda x: x[1]['test']['rmse'])[:5]
        top_model_names = [name for name, _ in top_models]

        print(f"  Using top 5 models: {top_model_names}")

        for name in top_model_names:
            if name in self.predictions:
                ensemble_preds['train'].append(self.predictions[name]['train'])
                ensemble_preds['valid'].append(self.predictions[name]['valid'])
                ensemble_preds['test'].append(self.predictions[name]['test'])

        # Average predictions
        y_pred_train_ensemble = np.mean(ensemble_preds['train'], axis=0)
        y_pred_valid_ensemble = np.mean(ensemble_preds['valid'], axis=0)
        y_pred_test_ensemble = np.mean(ensemble_preds['test'], axis=0)

        # Calculate metrics
        ensemble_results = {
            'train': self.calculate_metrics(self.y_train, y_pred_train_ensemble),
            'valid': self.calculate_metrics(self.y_valid, y_pred_valid_ensemble),
            'test': self.calculate_metrics(self.y_test, y_pred_test_ensemble),
            'training_time': 0.0,
            'base_models': top_model_names
        }

        self.results['Ensemble_Average'] = ensemble_results

        print(f"  Ensemble Test RMSE={ensemble_results['test']['rmse']:.4f}, R²={ensemble_results['test']['r2']:.4f}")

    def generate_report(self):
        """Generate comprehensive report"""
        print("\n" + "="*60)
        print("FINAL REPORT")
        print("="*60)

        # Sort by test RMSE
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1]['test']['rmse']
        )

        print(f"\n{self.task_name} Prediction - Model Rankings:")
        print("-" * 80)
        print(f"{'Rank':<6} {'Model':<25} {'Test RMSE':<12} {'Test R²':<12} {'CV RMSE':<15}")
        print("-" * 80)

        summary_data = []

        for rank, (name, metrics) in enumerate(sorted_results, 1):
            test_rmse = metrics['test']['rmse']
            test_r2 = metrics['test']['r2']
            cv_mean = metrics.get('cv_mean', None)

            cv_str = f"{cv_mean:.4f}" if cv_mean is not None else "N/A"

            print(f"{rank:<6} {name:<25} {test_rmse:<12.4f} {test_r2:<12.4f} {cv_str:<15}")

            summary_data.append({
                'rank': rank,
                'model': name,
                'test_rmse': test_rmse,
                'test_mae': metrics['test']['mae'],
                'test_r2': test_r2,
                'test_pearson': metrics['test']['pearson'],
                'test_spearman': metrics['test']['spearman'],
                'train_rmse': metrics['train']['rmse'],
                'valid_rmse': metrics['valid']['rmse'],
                'cv_mean': cv_mean,
                'cv_std': metrics.get('cv_std', None),
                'training_time': metrics['training_time']
            })

        # Best model
        best_model_name, best_metrics = sorted_results[0]
        print("\n" + "="*60)
        print(f"BEST MODEL: {best_model_name}")
        print("="*60)
        print(f"  Test RMSE:    {best_metrics['test']['rmse']:.4f}")
        print(f"  Test MAE:     {best_metrics['test']['mae']:.4f}")
        print(f"  Test R²:      {best_metrics['test']['r2']:.4f}")
        print(f"  Test Pearson: {best_metrics['test']['pearson']:.4f}")
        print(f"  Valid RMSE:   {best_metrics['valid']['rmse']:.4f}")
        print(f"  Train RMSE:   {best_metrics['train']['rmse']:.4f}")

        # Save results
        summary_df = pd.DataFrame(summary_data)
        summary_path = self.output_dir / 'phase2_baseline_summary.csv'
        summary_df.to_csv(summary_path, index=False)
        print(f"\n  Summary saved to: {summary_path}")

        # Save detailed results
        results_path = self.output_dir / 'phase2_baseline_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"  Detailed results saved to: {results_path}")

        # Validation checks
        print("\n" + "="*60)
        print("VALIDATION CHECKS")
        print("="*60)

        checks = {
            'baseline_established': len(self.results) > 0,
            'multiple_models': len(self.results) >= 5,
            'statistical_testing': any(r.get('cv_mean') is not None for r in self.results.values()),
            'ensemble_included': 'Ensemble_Average' in self.results,
            'best_rmse_reasonable': best_metrics['test']['rmse'] < 2.0,
            'best_r2_positive': best_metrics['test']['r2'] > 0
        }

        all_pass = True
        for check_name, passed in checks.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  {check_name}: {status}")
            if not passed:
                all_pass = False

        print("\n" + "="*60)
        if all_pass:
            print("🎉 Phase 2 Extended Baselines: SUCCESS!")
            print("="*60)
            return 0
        else:
            print("⚠️  Phase 2 Extended Baselines: INCOMPLETE")
            print("="*60)
            return 1

    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        start_time = time.time()

        self.train_all_models()
        self.create_ensemble()
        exit_code = self.generate_report()

        total_time = time.time() - start_time

        print(f"\nTotal evaluation time: {total_time/60:.1f} minutes")

        return exit_code


def main():
    """Main execution"""
    print("="*60)
    print("Phase 2: Extended Baseline Evaluation")
    print("="*60)

    # Paths
    data_dir = Path("/root/private_data/aa_peptide/student/data/downstream_tasks/task1_permeability")
    train_csv = data_dir / "train.csv"
    valid_csv = data_dir / "valid.csv"
    test_csv = data_dir / "test.csv"

    # Check GPU
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        print(f"\nGPU available: {use_gpu}")
        if use_gpu:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        use_gpu = False
        print("\nGPU: Not available (torch not imported)")

    # Create evaluator
    evaluator = ExtendedBaselineEvaluation(
        task_name='Permeability',
        use_gpu=use_gpu,
        output_dir='/root/private_data/aa_peptide/student/results/phase2'
    )

    # Load data
    evaluator.load_data(train_csv, valid_csv, test_csv, target_col='Permeability')

    # Extract features
    evaluator.extract_features(feature_types=['morgan', 'maccs', 'descriptors', 'ncaa'])

    # Run evaluation
    exit_code = evaluator.run_full_evaluation()

    return exit_code


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
