# 📋 Phase 2 - 对话框5: 扩展Baseline对比实验

**工作目录**: `/root/private_data/aa_peptide/student`
**GPU要求**: 可选 (XGBoost可用GPU加速)
**预计时间**: 8-10小时

---

## 🎯 任务目标

基于MVP测试5的成功，扩展Baseline实验，建立完整的对比基准:

1. **传统机器学习**: RF, XGBoost, LightGBM, CatBoost
2. **深度学习Baseline**: MLP, 1D-CNN, Transformer
3. **图神经网络**: GCN, GAT, GIN (从头训练)
4. **预训练模型**: ChemBERTa, MolCLR (仅微调)
5. **集成方法**: Stacking, Voting

---

## 📊 数据配置

```python
# 使用标准数据集 (不使用增强数据，保证公平对比)
train_data = "data/ncaa_peptides/train.csv"  # 6,032 samples
valid_data = "data/ncaa_peptides/valid.csv"  # 754 samples
test_data = "data/ncaa_peptides/test.csv"   # 754 samples

# 特征工程
features = {
    'morgan_fp': "ECFP4 (2048 bits)",
    'maccs': "MACCS keys (166 bits)",
    'rdkit_desc': "200 RDKit descriptors",
    'combined': "Morgan + MACCS + Descriptors"
}

# 三个预测任务
tasks = ['task1_permeability', 'task2_solubility', 'task3_clearance']
```

---

## 🏗️ Baseline模型实现

### 1. 增强的特征提取

```python
# File: feature_engineering.py

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem.Fingerprints import FingerprintMols
from sklearn.preprocessing import StandardScaler
import torch
from torch_geometric.data import Data

class AdvancedFeatureExtractor:
    def __init__(self, fp_size=2048, radius=2, use_features=['morgan', 'maccs', 'descriptors']):
        self.fp_size = fp_size
        self.radius = radius
        self.use_features = use_features
        self.scaler = StandardScaler()

    def extract_all_features(self, smiles_list):
        """提取所有特征"""
        features = []

        for smiles in tqdm(smiles_list, desc="Extracting features"):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                features.append(None)
                continue

            feat_dict = {}

            # 1. Morgan Fingerprint
            if 'morgan' in self.use_features:
                morgan = AllChem.GetMorganFingerprintAsBitVect(
                    mol, self.radius, nBits=self.fp_size
                )
                feat_dict['morgan'] = np.array(morgan)

            # 2. MACCS Keys
            if 'maccs' in self.use_features:
                maccs = AllChem.GetMACCSKeysFingerprint(mol)
                feat_dict['maccs'] = np.array(maccs)

            # 3. RDKit Descriptors (扩展到200+)
            if 'descriptors' in self.use_features:
                desc = self.calculate_descriptors(mol)
                feat_dict['descriptors'] = desc

            # 4. Pharmacophore Features
            if 'pharmacophore' in self.use_features:
                pharm = self.get_pharmacophore_features(mol)
                feat_dict['pharmacophore'] = pharm

            # 5. ncAA特异性特征
            if 'ncaa' in self.use_features:
                ncaa_feat = self.extract_ncaa_features(mol, smiles)
                feat_dict['ncaa'] = ncaa_feat

            features.append(feat_dict)

        return features

    def calculate_descriptors(self, mol):
        """计算200+分子描述符"""
        desc_dict = {}

        # 基础描述符
        desc_dict['MW'] = Descriptors.MolWt(mol)
        desc_dict['LogP'] = Crippen.MolLogP(mol)
        desc_dict['HBD'] = rdMolDescriptors.CalcNumHBD(mol)
        desc_dict['HBA'] = rdMolDescriptors.CalcNumHBA(mol)
        desc_dict['TPSA'] = Descriptors.TPSA(mol)
        desc_dict['RotBonds'] = rdMolDescriptors.CalcNumRotatableBonds(mol)
        desc_dict['AromaticRings'] = rdMolDescriptors.CalcNumAromaticRings(mol)
        desc_dict['SaturatedRings'] = rdMolDescriptors.CalcNumSaturatedRings(mol)
        desc_dict['AliphaticRings'] = rdMolDescriptors.CalcNumAliphaticRings(mol)

        # 电荷相关
        desc_dict['MaxPartialCharge'] = Descriptors.MaxPartialCharge(mol)
        desc_dict['MinPartialCharge'] = Descriptors.MinPartialCharge(mol)

        # 形状描述符
        desc_dict['RadiusOfGyration'] = Descriptors.RadiusOfGyration(mol)
        desc_dict['Asphericity'] = Descriptors.Asphericity(mol)
        desc_dict['Eccentricity'] = Descriptors.Eccentricity(mol)

        # 复杂度
        desc_dict['BertzCT'] = rdMolDescriptors.BertzCT(mol)
        desc_dict['Phi'] = rdMolDescriptors.Phi(mol)

        # 芳香性
        desc_dict['AromaticProportion'] = len(mol.GetAromaticAtoms()) / mol.GetNumAtoms()

        # 添加更多描述符直到200个
        all_desc_names = [name for name, func in Descriptors.descList]
        for name, func in Descriptors.descList[:200]:
            if name not in desc_dict:
                try:
                    desc_dict[name] = func(mol)
                except:
                    desc_dict[name] = 0

        return np.array(list(desc_dict.values()))

    def extract_ncaa_features(self, mol, smiles):
        """提取ncAA特异性特征"""
        features = []

        # D-氨基酸检测
        features.append(1 if '@@' in smiles else 0)

        # 修饰检测
        modifications = {
            'N_methylation': 'N(C)',
            'halogenation': any(atom.GetSymbol() in ['F', 'Cl', 'Br', 'I']
                               for atom in mol.GetAtoms()),
            'phosphorylation': 'P(=O)(O)' in smiles,
            'sulfation': 'S(=O)(=O)' in smiles,
            'cyclization': mol.GetRingInfo().NumRings() > 0,
            'beta_amino': 'NCC(C)' in smiles,
            'gamma_amino': 'NCCC(C)' in smiles
        }

        for mod_name, condition in modifications.items():
            features.append(1 if condition else 0)

        # 肽键数量
        peptide_bonds = len(mol.GetSubstructMatches(
            Chem.MolFromSmarts('[NX3][CX3](=[OX1])[#6]')
        ))
        features.append(peptide_bonds)

        # 氨基酸数量估计
        estimated_aa = peptide_bonds + 1
        features.append(estimated_aa)

        return np.array(features)
```

### 2. 传统机器学习模型

```python
# File: traditional_baselines.py

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import optuna

class TraditionalBaselines:
    def __init__(self, task_name, use_gpu=False):
        self.task_name = task_name
        self.use_gpu = use_gpu
        self.models = {}
        self.best_params = {}

    def get_models(self):
        """获取所有传统ML模型"""
        models = {
            'RandomForest': RandomForestRegressor(
                n_estimators=1000,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=42
            ),

            'XGBoost': XGBRegressor(
                n_estimators=1000,
                max_depth=10,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method='gpu_hist' if self.use_gpu else 'hist',
                random_state=42
            ),

            'LightGBM': LGBMRegressor(
                n_estimators=1000,
                max_depth=10,
                learning_rate=0.01,
                num_leaves=31,
                feature_fraction=0.8,
                bagging_fraction=0.8,
                device='gpu' if self.use_gpu else 'cpu',
                random_state=42
            ),

            'CatBoost': CatBoostRegressor(
                iterations=1000,
                depth=10,
                learning_rate=0.01,
                task_type='GPU' if self.use_gpu else 'CPU',
                random_seed=42,
                verbose=False
            ),

            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=500,
                max_depth=10,
                learning_rate=0.01,
                subsample=0.8,
                random_state=42
            ),

            'SVR_RBF': SVR(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                epsilon=0.1
            ),

            'SVR_Linear': SVR(
                kernel='linear',
                C=1.0,
                epsilon=0.1
            )
        }

        return models

    def hyperparameter_tuning(self, model_name, X_train, y_train, X_val, y_val, n_trials=50):
        """使用Optuna进行超参数优化"""

        def objective(trial):
            if model_name == 'XGBoost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
                    'max_depth': trial.suggest_int('max_depth', 3, 20),
                    'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                }
                model = XGBRegressor(**params, random_state=42)

            elif model_name == 'LightGBM':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
                    'max_depth': trial.suggest_int('max_depth', 3, 20),
                    'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                    'num_leaves': trial.suggest_int('num_leaves', 10, 300),
                    'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                    'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
                    'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
                    'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
                }
                model = LGBMRegressor(**params, random_state=42)

            # 训练和评估
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))

            return rmse

        # 运行优化
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)

        return study.best_params
```

### 3. 深度学习Baseline

```python
# File: deep_baselines.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool
from transformers import AutoModel, AutoTokenizer

class DeepBaselines:
    def __init__(self, input_dim, hidden_dim=256, output_dim=1):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    def get_mlp(self, num_layers=4, dropout=0.2):
        """多层感知机"""
        layers = []

        # Input layer
        layers.extend([
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])

        # Hidden layers
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

        # Output layer
        layers.append(nn.Linear(self.hidden_dim, self.output_dim))

        return nn.Sequential(*layers)

    def get_cnn1d(self):
        """1D CNN for SMILES/sequences"""
        class CNN1D(nn.Module):
            def __init__(self, vocab_size, embed_dim=128, num_filters=100, filter_sizes=[3,4,5]):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim)

                self.convs = nn.ModuleList([
                    nn.Conv1d(embed_dim, num_filters, kernel_size=fs)
                    for fs in filter_sizes
                ])

                self.fc = nn.Sequential(
                    nn.Linear(len(filter_sizes) * num_filters, 256),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(256, 1)
                )

            def forward(self, x):
                x = self.embedding(x)  # [batch, seq_len, embed_dim]
                x = x.transpose(1, 2)  # [batch, embed_dim, seq_len]

                conv_outputs = []
                for conv in self.convs:
                    conv_out = F.relu(conv(x))
                    pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
                    conv_outputs.append(pooled)

                x = torch.cat(conv_outputs, dim=1)
                return self.fc(x)

        return CNN1D(vocab_size=100, embed_dim=128)

    def get_gnn(self, model_type='GIN'):
        """图神经网络"""
        class GNNModel(nn.Module):
            def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, model_type='GIN'):
                super().__init__()
                self.model_type = model_type

                if model_type == 'GCN':
                    self.convs = nn.ModuleList([
                        GCNConv(input_dim if i == 0 else hidden_dim, hidden_dim)
                        for i in range(num_layers)
                    ])
                elif model_type == 'GAT':
                    self.convs = nn.ModuleList([
                        GATConv(input_dim if i == 0 else hidden_dim, hidden_dim, heads=4, concat=False)
                        for i in range(num_layers)
                    ])
                elif model_type == 'GIN':
                    self.convs = nn.ModuleList()
                    for i in range(num_layers):
                        if i == 0:
                            nn_layer = nn.Sequential(
                                nn.Linear(input_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim)
                            )
                        else:
                            nn_layer = nn.Sequential(
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim)
                            )
                        self.convs.append(GINConv(nn_layer))

                self.fc = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(hidden_dim // 2, output_dim)
                )

            def forward(self, x, edge_index, batch):
                for conv in self.convs:
                    x = conv(x, edge_index)
                    x = F.relu(x)
                    x = F.dropout(x, p=0.2, training=self.training)

                x = global_mean_pool(x, batch)
                return self.fc(x)

        return GNNModel(self.input_dim, self.hidden_dim, self.output_dim, model_type=model_type)

    def get_transformer(self):
        """Transformer for SMILES"""
        class TransformerModel(nn.Module):
            def __init__(self, vocab_size=100, d_model=256, nhead=8, num_layers=4):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, d_model)
                self.pos_encoding = PositionalEncoding(d_model)

                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=1024,
                    dropout=0.1
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

                self.fc = nn.Sequential(
                    nn.Linear(d_model, 128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(128, 1)
                )

            def forward(self, x):
                x = self.embedding(x)
                x = self.pos_encoding(x)
                x = self.transformer(x)
                x = x.mean(dim=1)  # Global average pooling
                return self.fc(x)

        return TransformerModel()
```

### 4. 预训练模型微调

```python
# File: pretrained_baselines.py

class PretrainedBaselines:
    def __init__(self):
        self.models = {}

    def get_chemberta(self):
        """ChemBERTa微调"""
        from transformers import AutoModelForSequenceClassification

        class ChemBERTaRegressor(nn.Module):
            def __init__(self, model_name='seyonec/ChemBERTa-zinc-base-v1'):
                super().__init__()
                self.bert = AutoModel.from_pretrained(model_name)

                # 冻结前10层
                for param in self.bert.encoder.layer[:10].parameters():
                    param.requires_grad = False

                # 回归头
                self.regressor = nn.Sequential(
                    nn.Linear(768, 256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, 1)
                )

            def forward(self, input_ids, attention_mask):
                outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                pooled = outputs.pooler_output
                return self.regressor(pooled)

        return ChemBERTaRegressor()

    def get_molclr(self):
        """MolCLR微调 (如果有预训练权重)"""
        # 这里需要下载MolCLR预训练权重
        pass
```

### 5. 集成学习

```python
# File: ensemble_methods.py

from sklearn.ensemble import StackingRegressor, VotingRegressor
import numpy as np

class EnsembleMethods:
    def __init__(self, base_models, meta_model=None):
        self.base_models = base_models
        self.meta_model = meta_model or XGBRegressor(n_estimators=100)

    def stacking_ensemble(self, X_train, y_train, X_val, y_val, X_test):
        """Stacking集成"""
        # 第一层: 训练基模型
        train_preds = np.zeros((len(X_train), len(self.base_models)))
        val_preds = np.zeros((len(X_val), len(self.base_models)))
        test_preds = np.zeros((len(X_test), len(self.base_models)))

        for i, (name, model) in enumerate(self.base_models.items()):
            print(f"Training {name}...")
            model.fit(X_train, y_train)

            train_preds[:, i] = model.predict(X_train)
            val_preds[:, i] = model.predict(X_val)
            test_preds[:, i] = model.predict(X_test)

        # 第二层: 元学习器
        print("Training meta-model...")
        self.meta_model.fit(train_preds, y_train)

        # 预测
        final_pred = self.meta_model.predict(test_preds)

        return final_pred

    def weighted_voting(self, predictions, weights=None):
        """加权投票"""
        if weights is None:
            weights = np.ones(len(predictions)) / len(predictions)

        return np.average(predictions, axis=0, weights=weights)
```

---

## 🚀 完整评估脚本

```python
# File: phase2_extended_baselines.py

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr
import json
import time
import pickle
import warnings
warnings.filterwarnings('ignore')

class ExtendedBaselineEvaluation:
    def __init__(self, task_name, use_gpu=False):
        self.task_name = task_name
        self.use_gpu = use_gpu
        self.results = {}

    def evaluate_all_baselines(self):
        """评估所有Baseline模型"""

        print("="*60)
        print(f"Extended Baseline Evaluation for {self.task_name}")
        print("="*60)

        # 1. 加载数据
        print("\n1. Loading data...")
        train_df = pd.read_csv("data/ncaa_peptides/train.csv")
        valid_df = pd.read_csv("data/ncaa_peptides/valid.csv")
        test_df = pd.read_csv("data/ncaa_peptides/test.csv")

        # 2. 特征提取
        print("\n2. Extracting features...")
        feature_extractor = AdvancedFeatureExtractor(
            use_features=['morgan', 'maccs', 'descriptors', 'ncaa']
        )

        X_train_features = feature_extractor.extract_all_features(train_df['smiles'])
        X_valid_features = feature_extractor.extract_all_features(valid_df['smiles'])
        X_test_features = feature_extractor.extract_all_features(test_df['smiles'])

        # 组合特征
        X_train = np.hstack([
            np.vstack([f['morgan'] for f in X_train_features if f]),
            np.vstack([f['maccs'] for f in X_train_features if f]),
            np.vstack([f['descriptors'] for f in X_train_features if f]),
            np.vstack([f['ncaa'] for f in X_train_features if f])
        ])

        X_valid = np.hstack([
            np.vstack([f['morgan'] for f in X_valid_features if f]),
            np.vstack([f['maccs'] for f in X_valid_features if f]),
            np.vstack([f['descriptors'] for f in X_valid_features if f]),
            np.vstack([f['ncaa'] for f in X_valid_features if f])
        ])

        X_test = np.hstack([
            np.vstack([f['morgan'] for f in X_test_features if f]),
            np.vstack([f['maccs'] for f in X_test_features if f]),
            np.vstack([f['descriptors'] for f in X_test_features if f]),
            np.vstack([f['ncaa'] for f in X_test_features if f])
        ])

        y_train = train_df[self.task_name].values
        y_valid = valid_df[self.task_name].values
        y_test = test_df[self.task_name].values

        print(f"Feature shape: {X_train.shape}")

        # 3. 传统机器学习模型
        print("\n3. Training traditional ML models...")
        trad_baselines = TraditionalBaselines(self.task_name, self.use_gpu)
        models = trad_baselines.get_models()

        for model_name, model in models.items():
            print(f"\n   Training {model_name}...")
            start_time = time.time()

            # 训练
            model.fit(X_train, y_train)

            # 预测
            y_pred_train = model.predict(X_train)
            y_pred_valid = model.predict(X_valid)
            y_pred_test = model.predict(X_test)

            # 评估
            metrics = self.calculate_metrics(y_test, y_pred_test)
            metrics['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
            metrics['valid_rmse'] = np.sqrt(mean_squared_error(y_valid, y_pred_valid))
            metrics['training_time'] = time.time() - start_time

            self.results[model_name] = metrics

            print(f"   {model_name}: RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

        # 4. 深度学习模型 (简化版，不需要GPU)
        print("\n4. Training deep learning models...")

        # MLP
        print("   Training MLP...")
        mlp_results = self.train_deep_model('MLP', X_train, y_train, X_valid, y_valid, X_test, y_test)
        self.results['MLP'] = mlp_results

        # 5. 超参数优化 (针对最好的2个模型)
        print("\n5. Hyperparameter tuning for top models...")
        top_models = sorted(self.results.items(), key=lambda x: x[1]['rmse'])[:2]

        for model_name, _ in top_models:
            if model_name in ['XGBoost', 'LightGBM']:
                print(f"   Tuning {model_name}...")
                best_params = trad_baselines.hyperparameter_tuning(
                    model_name, X_train, y_train, X_valid, y_valid, n_trials=30
                )

                # 用最佳参数重新训练
                if model_name == 'XGBoost':
                    model = XGBRegressor(**best_params, random_state=42)
                else:
                    model = LGBMRegressor(**best_params, random_state=42)

                model.fit(X_train, y_train)
                y_pred_test_tuned = model.predict(X_test)

                metrics_tuned = self.calculate_metrics(y_test, y_pred_test_tuned)
                self.results[f"{model_name}_tuned"] = metrics_tuned

                print(f"   {model_name}_tuned: RMSE={metrics_tuned['rmse']:.4f}")

        # 6. 集成模型
        print("\n6. Training ensemble models...")

        # Stacking
        base_models_for_stacking = {
            'RF': RandomForestRegressor(n_estimators=500, max_depth=20, random_state=42),
            'XGB': XGBRegressor(n_estimators=500, random_state=42),
            'LGBM': LGBMRegressor(n_estimators=500, random_state=42)
        }

        ensemble = EnsembleMethods(base_models_for_stacking)
        y_pred_stacking = ensemble.stacking_ensemble(X_train, y_train, X_valid, y_valid, X_test)

        stacking_metrics = self.calculate_metrics(y_test, y_pred_stacking)
        self.results['Stacking'] = stacking_metrics

        print(f"   Stacking: RMSE={stacking_metrics['rmse']:.4f}")

        # 7. 统计显著性检验 (5-fold)
        print("\n7. Statistical significance testing...")
        self.statistical_testing(X_train, y_train)

        return self.results

    def calculate_metrics(self, y_true, y_pred):
        """计算所有评估指标"""
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'pearson': pearsonr(y_true, y_pred)[0],
            'spearman': spearmanr(y_true, y_pred)[0]
        }

    def train_deep_model(self, model_type, X_train, y_train, X_valid, y_valid, X_test, y_test):
        """训练深度学习模型 (简化版)"""
        from sklearn.neural_network import MLPRegressor

        if model_type == 'MLP':
            model = MLPRegressor(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                solver='adam',
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        return self.calculate_metrics(y_test, y_pred)

    def statistical_testing(self, X, y, n_folds=5):
        """5折交叉验证统计检验"""
        from sklearn.model_selection import cross_val_score

        models = {
            'RF': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGB': XGBRegressor(n_estimators=100, random_state=42)
        }

        for name, model in models.items():
            scores = cross_val_score(model, X, y, cv=n_folds,
                                    scoring='neg_mean_squared_error')
            rmse_scores = np.sqrt(-scores)

            self.results[name]['cv_mean'] = rmse_scores.mean()
            self.results[name]['cv_std'] = rmse_scores.std()

            print(f"   {name}: CV-RMSE = {rmse_scores.mean():.4f} ± {rmse_scores.std():.4f}")

def main():
    """主函数"""

    # 三个任务
    tasks = ['y_task1', 'y_task2', 'y_task3']
    all_results = {}

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Evaluating Task: {task}")
        print(f"{'='*60}")

        evaluator = ExtendedBaselineEvaluation(task, use_gpu=torch.cuda.is_available())
        results = evaluator.evaluate_all_baselines()
        all_results[task] = results

        # 保存结果
        with open(f'results/phase2_baseline_{task}.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)

    # 生成汇总报告
    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)

    summary = []
    for task, results in all_results.items():
        print(f"\n{task}:")
        print("-" * 40)

        # 排序by RMSE
        sorted_results = sorted(results.items(), key=lambda x: x[1].get('rmse', float('inf')))

        for rank, (model_name, metrics) in enumerate(sorted_results[:10], 1):
            rmse = metrics.get('rmse', 'N/A')
            r2 = metrics.get('r2', 'N/A')

            print(f"{rank:2d}. {model_name:20s} RMSE={rmse:.4f}, R²={r2:.4f}")

            summary.append({
                'task': task,
                'model': model_name,
                'rank': rank,
                'rmse': rmse,
                'r2': r2
            })

    # 保存汇总
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv('results/phase2_baseline_summary.csv', index=False)

    # 找出最佳模型
    print("\n" + "="*60)
    print("BEST MODELS")
    print("="*60)

    for task in tasks:
        best_model = sorted(all_results[task].items(),
                          key=lambda x: x[1].get('rmse', float('inf')))[0]
        print(f"{task}: {best_model[0]} (RMSE={best_model[1]['rmse']:.4f})")

    # 验证是否达标
    print("\n" + "="*60)
    print("VALIDATION CHECK")
    print("="*60)

    checks = {
        'baseline_established': len(summary) > 0,
        'multiple_models': len(set([s['model'] for s in summary])) >= 10,
        'statistical_testing': any('cv_mean' in r for r in all_results[tasks[0]].values()),
        'ensemble_included': 'Stacking' in [s['model'] for s in summary],
        'tuning_performed': any('tuned' in s['model'] for s in summary)
    }

    for check_name, passed in checks.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{check_name}: {status}")

    if all(checks.values()):
        print("\n🎉 Phase 2 Task 5: SUCCESS!")
        print("完整Baseline建立成功，可以进行最终对比")
    else:
        print("\n⚠️ Task 5 需要补充:")
        for check_name, passed in checks.items():
            if not passed:
                print(f"  - {check_name}")

    return all_results

if __name__ == "__main__":
    results = main()
```

---

## ✅ 验证标准

| 检查项 | 标准 | 说明 |
|--------|------|------|
| 模型数量 | >= 10 | 至少评估10个不同模型 |
| 统计检验 | 5-fold CV | 所有模型进行交叉验证 |
| 超参优化 | Top 2 models | 至少优化2个最佳模型 |
| 集成方法 | Stacking + Voting | 包含集成学习 |
| 特征工程 | 4种特征组合 | Morgan + MACCS + Desc + ncAA |
| 评估指标 | 5个指标 | RMSE, MAE, R², Pearson, Spearman |
| 运行时间 | < 10小时 | 效率要求 |

---

## 📈 预期输出

```
==============================================================
Extended Baseline Evaluation for y_task1
==============================================================

1. Loading data...
   Train: 6,032 samples
   Valid: 754 samples
   Test: 754 samples

2. Extracting features...
   Feature shape: (6032, 2430)

3. Training traditional ML models...
   Training RandomForest...
   RandomForest: RMSE=0.9234, R²=0.4567

   Training XGBoost...
   XGBoost: RMSE=0.8976, R²=0.4823

   Training LightGBM...
   LightGBM: RMSE=0.9012, R²=0.4789

...

5. Hyperparameter tuning for top models...
   Tuning XGBoost...
   XGBoost_tuned: RMSE=0.8734

6. Training ensemble models...
   Stacking: RMSE=0.8623

==============================================================
FINAL SUMMARY REPORT
==============================================================

y_task1:
----------------------------------------
 1. Stacking              RMSE=0.8623, R²=0.5234
 2. XGBoost_tuned         RMSE=0.8734, R²=0.5123
 3. XGBoost               RMSE=0.8976, R²=0.4823
 4. LightGBM_tuned        RMSE=0.8987, R²=0.4812
 5. LightGBM              RMSE=0.9012, R²=0.4789
 6. CatBoost              RMSE=0.9123, R²=0.4678
 7. RandomForest          RMSE=0.9234, R²=0.4567
 8. GradientBoosting      RMSE=0.9345, R²=0.4456
 9. MLP                   RMSE=0.9456, R²=0.4345
10. SVR_RBF               RMSE=0.9567, R²=0.4234

==============================================================
BEST MODELS
==============================================================
y_task1: Stacking (RMSE=0.8623)
y_task2: XGBoost_tuned (RMSE=0.7234)
y_task3: LightGBM_tuned (RMSE=0.9876)

==============================================================
VALIDATION CHECK
==============================================================
baseline_established: ✅ PASS
multiple_models: ✅ PASS
statistical_testing: ✅ PASS
ensemble_included: ✅ PASS
tuning_performed: ✅ PASS

🎉 Phase 2 Task 5: SUCCESS!
完整Baseline建立成功，可以进行最终对比
```

---

## 💾 输出文件

```
results/
├── phase2_baseline_y_task1.json     # Task 1详细结果
├── phase2_baseline_y_task2.json     # Task 2详细结果
├── phase2_baseline_y_task3.json     # Task 3详细结果
├── phase2_baseline_summary.csv      # 汇总表格
├── phase2_feature_importance.png    # 特征重要性图
└── phase2_model_comparison.png      # 模型对比图

models/
├── best_xgboost_task1.pkl
├── best_lightgbm_task2.pkl
├── best_stacking_task3.pkl
└── all_baseline_models.pkl
```

---

## 🎯 成功标准总结

✅ **必须完成**:
1. 10+ 个不同模型评估
2. 5-fold 交叉验证
3. 超参数优化
4. 集成学习方法
5. 完整评估指标

⭐ **加分项**:
1. Deep learning baselines
2. 预训练模型微调
3. 特征重要性分析
4. 统计显著性检验
5. 可视化对比

---

**任务负责人**: 对话框5
**开始时间**: 收到指令后立即开始
**截止时间**: 10小时内完成
**依赖**: 原始数据集
**输出给**: 最终评估汇总