"""
数据增强工具
- SMILES随机化
- Mixup
"""

import torch
import numpy as np
import random
from rdkit import Chem
from rdkit.Chem import AllChem


def randomize_smiles(smiles, random_type="restricted"):
    """
    SMILES随机化：生成同一分子的不同SMILES表示

    Args:
        smiles: 原始SMILES字符串
        random_type: 'restricted' 或 'unrestricted'

    Returns:
        randomized_smiles: 随机化后的SMILES (失败返回原始SMILES)
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles

        # 随机化原子顺序
        if random_type == "restricted":
            # 保留环的编号
            new_smiles = Chem.MolToSmiles(
                mol,
                canonical=False,
                doRandom=True,
                isomericSmiles=True
            )
        else:
            # 完全随机
            new_atom_order = list(range(mol.GetNumAtoms()))
            random.shuffle(new_atom_order)
            renumbered_mol = Chem.RenumberAtoms(mol, new_atom_order)
            new_smiles = Chem.MolToSmiles(
                renumbered_mol,
                canonical=False,
                isomericSmiles=True
            )

        return new_smiles if new_smiles else smiles

    except Exception:
        return smiles


def mixup_batch(inputs, labels, alpha=0.2):
    """
    Mixup数据增强

    在特征空间中线性插值两个样本：
    x_mix = lambda * x_i + (1 - lambda) * x_j
    y_mix = lambda * y_i + (1 - lambda) * y_j

    Args:
        inputs: 输入特征 [batch_size, ...]
        labels: 标签 [batch_size]
        alpha: Beta分布参数 (alpha=0.2表示适度混合)

    Returns:
        mixed_inputs: 混合后的输入
        mixed_labels: 混合后的标签
    """
    batch_size = inputs.size(0)

    # 从Beta分布采样lambda
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    # 随机打乱索引
    index = torch.randperm(batch_size).to(inputs.device)

    # 混合
    mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
    mixed_labels = lam * labels + (1 - lam) * labels[index]

    return mixed_inputs, mixed_labels


def cutmix_embeddings(embeddings, labels, alpha=1.0):
    """
    CutMix for embeddings (在embedding空间中应用)

    Args:
        embeddings: [batch_size, seq_len, hidden_size]
        labels: [batch_size]
        alpha: Beta分布参数

    Returns:
        mixed_embeddings: 混合后的embeddings
        mixed_labels: 混合后的标签
    """
    batch_size = embeddings.size(0)
    seq_len = embeddings.size(1)

    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    # 随机打乱索引
    index = torch.randperm(batch_size).to(embeddings.device)

    # 计算cut长度
    cut_len = int(seq_len * (1 - lam))
    cut_start = random.randint(0, seq_len - cut_len) if cut_len < seq_len else 0

    # 应用cut
    mixed_embeddings = embeddings.clone()
    mixed_embeddings[:, cut_start:cut_start+cut_len, :] = embeddings[index, cut_start:cut_start+cut_len, :]

    # 混合标签
    lam = 1 - (cut_len / seq_len)
    mixed_labels = lam * labels + (1 - lam) * labels[index]

    return mixed_embeddings, mixed_labels


class AugmentedDataset(torch.utils.data.Dataset):
    """
    支持数据增强的数据集包装器
    """

    def __init__(self, base_dataset, augment_prob=0.5, augment_type='smiles'):
        """
        Args:
            base_dataset: 原始数据集
            augment_prob: 应用数据增强的概率
            augment_type: 'smiles' 或 'none'
        """
        self.base_dataset = base_dataset
        self.augment_prob = augment_prob
        self.augment_type = augment_type

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        item = self.base_dataset[idx]

        # 随机应用SMILES增强
        if self.augment_type == 'smiles' and random.random() < self.augment_prob:
            # 获取原始SMILES
            # 注意：这需要base_dataset提供原始SMILES
            if hasattr(self.base_dataset, 'df'):
                smiles = self.base_dataset.df.iloc[idx]['SMILES']
                aug_smiles = randomize_smiles(smiles)

                # 重新tokenize
                token_ids = self.base_dataset.tokenize_smiles(aug_smiles)
                token_ids = [self.base_dataset.cls_id] + token_ids[:self.base_dataset.max_length-1]

                # Padding
                attention_mask = [1] * len(token_ids)
                padding_length = self.base_dataset.max_length - len(token_ids)
                token_ids += [self.base_dataset.pad_id] * padding_length
                attention_mask += [0] * padding_length

                item['input_ids'] = torch.tensor(token_ids, dtype=torch.long)
                item['attention_mask'] = torch.tensor(attention_mask, dtype=torch.long)

        return item


def apply_label_smoothing(labels, num_classes, smoothing=0.1):
    """
    标签平滑 (用于分类任务)

    Args:
        labels: [batch_size] 类别标签
        num_classes: 类别数
        smoothing: 平滑系数

    Returns:
        smoothed_labels: [batch_size, num_classes] 平滑后的one-hot标签
    """
    confidence = 1.0 - smoothing
    smoothed = torch.zeros(labels.size(0), num_classes).to(labels.device)
    smoothed.fill_(smoothing / (num_classes - 1))
    smoothed.scatter_(1, labels.unsqueeze(1), confidence)
    return smoothed


# ========== 渐进式解冻相关工具 ==========

class ProgressiveUnfreezing:
    """
    渐进式解冻训练策略

    训练阶段：
    - Phase 1: 冻结所有编码器，只训练任务头
    - Phase 2: 解冻最后N层
    - Phase 3: 解冻所有层
    """

    def __init__(self, model, freeze_schedule):
        """
        Args:
            model: 下游任务模型
            freeze_schedule: 解冻时间表
                例如: {
                    0: 'all',        # Epoch 0-10: 冻结所有编码器层
                    10: 'last_3',    # Epoch 10-30: 只解冻最后3层
                    30: 'none'       # Epoch 30+: 解冻所有层
                }
        """
        self.model = model
        self.freeze_schedule = sorted(freeze_schedule.items())
        self.current_phase = None

    def update(self, epoch):
        """
        根据当前epoch更新冻结状态

        Args:
            epoch: 当前epoch数
        """
        # 找到当前应用的阶段
        target_phase = None
        for phase_epoch, phase_name in self.freeze_schedule:
            if epoch >= phase_epoch:
                target_phase = phase_name

        if target_phase != self.current_phase:
            self.current_phase = target_phase
            self._apply_freeze(target_phase)
            print(f"\nEpoch {epoch}: 切换到解冻阶段 '{target_phase}'")

    def _apply_freeze(self, phase):
        """
        应用冻结策略

        Args:
            phase: 阶段名称 ('all', 'last_N', 'none')
        """
        encoder = self.model.encoder

        if phase == 'all':
            # 冻结所有编码器参数
            for param in encoder.parameters():
                param.requires_grad = False
            print("  ✓ 冻结所有编码器层")

        elif phase == 'none':
            # 解冻所有编码器参数
            for param in encoder.parameters():
                param.requires_grad = True
            print("  ✓ 解冻所有编码器层")

        elif phase.startswith('last_'):
            # 解冻最后N层
            n = int(phase.split('_')[1])
            num_layers = encoder.config.num_hidden_layers

            # 先冻结所有
            for param in encoder.parameters():
                param.requires_grad = False

            # 解冻最后N层
            for layer_idx in range(max(0, num_layers - n), num_layers):
                for param in encoder.layers[layer_idx].parameters():
                    param.requires_grad = True

            print(f"  ✓ 解冻最后 {n} 层 (Layer {max(0, num_layers-n)} - {num_layers-1})")

        else:
            raise ValueError(f"未知的冻结阶段: {phase}")

        # 统计可训练参数
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  可训练参数: {trainable_params/1e6:.1f}M / {total_params/1e6:.1f}M ({trainable_params/total_params*100:.1f}%)")


def create_progressive_schedule(total_epochs, strategy='conservative'):
    """
    创建渐进式解冻时间表

    Args:
        total_epochs: 总训练epoch数
        strategy: 策略类型
            - 'conservative': 保守策略 (前20%冻结, 中40%部分解冻, 后40%全解冻)
            - 'aggressive': 激进策略 (前10%冻结, 中30%部分解冻, 后60%全解冻)
            - 'gradual': 渐进策略 (前30%冻结, 中50%部分解冻, 后20%全解冻)

    Returns:
        schedule: 解冻时间表字典
    """
    if strategy == 'conservative':
        return {
            0: 'all',
            int(total_epochs * 0.2): 'last_3',
            int(total_epochs * 0.6): 'none'
        }
    elif strategy == 'aggressive':
        return {
            0: 'all',
            int(total_epochs * 0.1): 'last_3',
            int(total_epochs * 0.4): 'none'
        }
    elif strategy == 'gradual':
        return {
            0: 'all',
            int(total_epochs * 0.3): 'last_3',
            int(total_epochs * 0.8): 'none'
        }
    else:
        raise ValueError(f"未知的策略: {strategy}")
