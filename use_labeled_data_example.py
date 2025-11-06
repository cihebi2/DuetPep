
# 使用修复后的数据集示例
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# 读取数据
train_df = pd.read_csv('data/ncaa_peptides_labeled/train.csv')
valid_df = pd.read_csv('data/ncaa_peptides_labeled/valid.csv')

# 获取标签
X_train = train_df['smiles'].values
y_train = train_df[['y_task1', 'y_task2', 'y_task3']].values

print(f"训练样本: {len(X_train)}")
print(f"标签维度: {y_train.shape}")
print(f"渗透性均值: {y_train[:, 0].mean():.2f}")
