#!/usr/bin/env python3
"""
GNN Baselines for ncAA Permeability Prediction
Implements GIN, GCN, and GAT models from scratch
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GCNConv, GATConv, global_mean_pool, global_add_pool
from torch_geometric.data import Data, DataLoader
from torch_geometric.utils import add_self_loops

from rdkit import Chem
from rdkit.Chem import AllChem

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


def smiles_to_graph(smiles, y=None):
    """Convert SMILES to PyG graph"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features (atoms)
    atom_features = []
    for atom in mol.GetAtoms():
        # Atom type one-hot (C, N, O, S, F, Cl, Br, I, other)
        atom_type = [0] * 9
        symbol = atom.GetSymbol()
        if symbol == 'C': atom_type[0] = 1
        elif symbol == 'N': atom_type[1] = 1
        elif symbol == 'O': atom_type[2] = 1
        elif symbol == 'S': atom_type[3] = 1
        elif symbol == 'F': atom_type[4] = 1
        elif symbol == 'Cl': atom_type[5] = 1
        elif symbol == 'Br': atom_type[6] = 1
        elif symbol == 'I': atom_type[7] = 1
        else: atom_type[8] = 1

        # Additional features
        degree = [atom.GetDegree()]
        formal_charge = [atom.GetFormalCharge()]
        hybridization = [atom.GetHybridization().real]
        aromatic = [1 if atom.GetIsAromatic() else 0]

        atom_features.append(atom_type + degree + formal_charge + hybridization + aromatic)

    x = torch.tensor(atom_features, dtype=torch.float)

    # Edge indices
    edge_indices = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_indices.append([i, j])
        edge_indices.append([j, i])  # Undirected

    if len(edge_indices) == 0:
        # No bonds, create self-loop
        edge_indices = [[0, 0]]

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()

    # Create Data object
    data = Data(x=x, edge_index=edge_index)

    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)

    data.smiles = smiles

    return data


class GINModel(nn.Module):
    """Graph Isomorphism Network"""

    def __init__(self, input_dim=13, hidden_dim=128, output_dim=1, num_layers=3, dropout=0.2):
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # GIN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                mlp = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                )
            else:
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                )

            self.convs.append(GINConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Readout
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Global pooling
        x = global_mean_pool(x, batch)

        # Prediction
        x = self.fc(x)

        return x.squeeze()


class GCNModel(nn.Module):
    """Graph Convolutional Network"""

    def __init__(self, input_dim=13, hidden_dim=128, output_dim=1, num_layers=3, dropout=0.2):
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # GCN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                self.convs.append(GCNConv(input_dim, hidden_dim))
            else:
                self.convs.append(GCNConv(hidden_dim, hidden_dim))

            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Readout
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Global pooling
        x = global_mean_pool(x, batch)

        # Prediction
        x = self.fc(x)

        return x.squeeze()


class GATModel(nn.Module):
    """Graph Attention Network"""

    def __init__(self, input_dim=13, hidden_dim=128, output_dim=1, num_layers=3,
                 heads=4, dropout=0.2):
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # GAT layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                self.convs.append(GATConv(input_dim, hidden_dim // heads, heads=heads))
            else:
                self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads))

            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Readout
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Global pooling
        x = global_mean_pool(x, batch)

        # Prediction
        x = self.fc(x)

        return x.squeeze()


class GNNTrainer:
    """GNN model trainer"""

    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.best_val_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': []}

    def train_epoch(self, train_loader, optimizer, criterion):
        self.model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(self.device)
            optimizer.zero_grad()

            out = self.model(batch)
            loss = criterion(out, batch.y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs

        return total_loss / len(train_loader.dataset)

    def evaluate(self, loader, criterion):
        self.model.eval()
        total_loss = 0
        predictions = []
        targets = []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                out = self.model(batch)
                loss = criterion(out, batch.y)

                total_loss += loss.item() * batch.num_graphs
                predictions.extend(out.cpu().numpy().tolist())
                targets.extend(batch.y.cpu().numpy().tolist())

        avg_loss = total_loss / len(loader.dataset)

        predictions = np.array(predictions)
        targets = np.array(targets)

        metrics = {
            'loss': avg_loss,
            'rmse': np.sqrt(mean_squared_error(targets, predictions)),
            'mae': mean_absolute_error(targets, predictions),
            'r2': r2_score(targets, predictions),
            'pearson': pearsonr(targets, predictions)[0],
            'spearman': spearmanr(targets, predictions)[0]
        }

        return metrics, predictions

    def train(self, train_loader, val_loader, epochs=100, lr=1e-3, patience=15):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        best_epoch = 0
        patience_counter = 0

        print(f"\nTraining on {self.device}...")

        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, criterion)

            # Validate
            val_metrics, _ = self.evaluate(val_loader, criterion)
            val_loss = val_metrics['loss']

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Print progress
            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:3d}/{epochs}: "
                      f"Train Loss={train_loss:.4f}, "
                      f"Val Loss={val_loss:.4f}, "
                      f"Val RMSE={val_metrics['rmse']:.4f}, "
                      f"Val R²={val_metrics['r2']:.4f}")

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1

                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    print(f"Best epoch: {best_epoch} with val loss: {self.best_val_loss:.4f}")
                    break

        # Load best model
        self.model.load_state_dict(self.best_model_state)

        return best_epoch


def load_data(data_dir, max_samples=None):
    """Load and convert data to graphs"""

    train_df = pd.read_csv(data_dir / "train.csv")
    valid_df = pd.read_csv(data_dir / "valid.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    if max_samples:
        train_df = train_df.iloc[:max_samples]

    print(f"Converting SMILES to graphs...")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Valid: {len(valid_df)} samples")
    print(f"  Test: {len(test_df)} samples")

    # Convert to graphs
    train_graphs = []
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Train"):
        graph = smiles_to_graph(row['SMILES'], row['Permeability'])
        if graph is not None:
            train_graphs.append(graph)

    valid_graphs = []
    for idx, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc="Valid"):
        graph = smiles_to_graph(row['SMILES'], row['Permeability'])
        if graph is not None:
            valid_graphs.append(graph)

    test_graphs = []
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Test"):
        graph = smiles_to_graph(row['SMILES'], row['Permeability'])
        if graph is not None:
            test_graphs.append(graph)

    print(f"\nSuccessfully converted:")
    print(f"  Train: {len(train_graphs)}/{len(train_df)}")
    print(f"  Valid: {len(valid_graphs)}/{len(valid_df)}")
    print(f"  Test: {len(test_graphs)}/{len(test_df)}")

    return train_graphs, valid_graphs, test_graphs


def main():
    """Main execution"""

    print("="*60)
    print("GNN Baselines Training")
    print("="*60)

    # Paths
    data_dir = Path("/root/private_data/aa_peptide/student/data/downstream_tasks/task1_permeability")
    output_dir = Path("/root/private_data/aa_peptide/student/results/phase2")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    train_graphs, valid_graphs, test_graphs = load_data(data_dir, max_samples=5000)

    # Create data loaders
    train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)

    # Models to train
    models_config = {
        'GIN': GINModel(input_dim=13, hidden_dim=128, num_layers=3),
        'GCN': GCNModel(input_dim=13, hidden_dim=128, num_layers=3),
        'GAT': GATModel(input_dim=13, hidden_dim=128, num_layers=3, heads=4)
    }

    results = {}

    for model_name, model in models_config.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"{'='*60}")

        start_time = time.time()

        # Create trainer
        trainer = GNNTrainer(model, device=device)

        # Train
        best_epoch = trainer.train(
            train_loader, valid_loader,
            epochs=100, lr=1e-3, patience=15
        )

        training_time = time.time() - start_time

        # Evaluate on test set
        print(f"\nEvaluating {model_name} on test set...")
        test_metrics, test_preds = trainer.evaluate(test_loader, nn.MSELoss())

        # Also evaluate on train and valid
        train_metrics, _ = trainer.evaluate(train_loader, nn.MSELoss())
        valid_metrics, _ = trainer.evaluate(valid_loader, nn.MSELoss())

        # Store results
        results[model_name] = {
            'train': {
                'rmse': float(train_metrics['rmse']),
                'mae': float(train_metrics['mae']),
                'r2': float(train_metrics['r2']),
                'pearson': float(train_metrics['pearson']),
                'spearman': float(train_metrics['spearman'])
            },
            'valid': {
                'rmse': float(valid_metrics['rmse']),
                'mae': float(valid_metrics['mae']),
                'r2': float(valid_metrics['r2']),
                'pearson': float(valid_metrics['pearson']),
                'spearman': float(valid_metrics['spearman'])
            },
            'test': {
                'rmse': float(test_metrics['rmse']),
                'mae': float(test_metrics['mae']),
                'r2': float(test_metrics['r2']),
                'pearson': float(test_metrics['pearson']),
                'spearman': float(test_metrics['spearman'])
            },
            'training_time': float(training_time),
            'best_epoch': int(best_epoch)
        }

        print(f"\n{model_name} Results:")
        print(f"  Test RMSE: {test_metrics['rmse']:.4f}")
        print(f"  Test MAE:  {test_metrics['mae']:.4f}")
        print(f"  Test R²:   {test_metrics['r2']:.4f}")
        print(f"  Training time: {training_time:.1f}s")

    # Save results
    output_file = output_dir / "gnn_baseline_results.json"
    with open(output_file, 'w') as f:
        import json
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("GNN Baselines Complete")
    print(f"{'='*60}")
    print(f"\nResults saved to: {output_file}")

    # Print summary
    print("\nSummary:")
    print("-" * 60)
    print(f"{'Model':<15} {'Test RMSE':<12} {'Test R²':<12} {'Time (s)':<12}")
    print("-" * 60)

    for model_name, metrics in sorted(results.items(), key=lambda x: x[1]['test']['rmse']):
        print(f"{model_name:<15} {metrics['test']['rmse']:<12.4f} "
              f"{metrics['test']['r2']:<12.4f} {metrics['training_time']:<12.1f}")


if __name__ == "__main__":
    main()
