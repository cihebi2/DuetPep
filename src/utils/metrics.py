"""
评估指标
实现MCC, AUPR, AUROC等肽链预测常用指标
"""

import torch
import numpy as np
from sklearn.metrics import (
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    accuracy_score
)
from typing import Dict, Optional, Tuple


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    probabilities: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    计算完整评估指标

    Args:
        predictions: 预测标签 (N,)
        labels: 真实标签 (N,)
        probabilities: 预测概率 (N, num_classes) or (N,)

    Returns:
        metrics: 指标字典
    """
    metrics = {}

    # 基础指标
    metrics['accuracy'] = accuracy_score(labels, predictions)
    metrics['mcc'] = matthews_corrcoef(labels, predictions)
    metrics['f1'] = f1_score(labels, predictions, average='binary', zero_division=0)
    metrics['precision'] = precision_score(labels, predictions, average='binary', zero_division=0)
    metrics['recall'] = recall_score(labels, predictions, average='binary', zero_division=0)

    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives'] = int(tp)

    # 特异性
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # ROC-AUC和AUPR
    if probabilities is not None:
        # 如果是多分类,取正类概率
        if probabilities.ndim == 2:
            probabilities = probabilities[:, 1]

        try:
            metrics['auroc'] = roc_auc_score(labels, probabilities)
        except:
            metrics['auroc'] = 0.0

        try:
            metrics['aupr'] = average_precision_score(labels, probabilities)
        except:
            metrics['aupr'] = 0.0

    return metrics


def compute_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    """
    直接从混淆矩阵计算MCC

    Args:
        tp, tn, fp, fn: 混淆矩阵元素

    Returns:
        mcc: Matthews相关系数
    """
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    if denominator == 0:
        return 0.0

    return numerator / denominator


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    计算类别权重(处理不平衡数据)

    Args:
        labels: 标签数组

    Returns:
        weights: 类别权重tensor
    """
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)

    # 反频率权重
    weights = total / (len(unique) * counts)

    weight_tensor = torch.zeros(len(unique))
    for idx, label in enumerate(unique):
        weight_tensor[int(label)] = weights[idx]

    return weight_tensor


def pr_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    num_thresholds: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算Precision-Recall曲线

    Args:
        labels: 真实标签
        probabilities: 预测概率
        num_thresholds: 阈值数量

    Returns:
        precisions, recalls, thresholds
    """
    thresholds = np.linspace(0, 1, num_thresholds)
    precisions = []
    recalls = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)

        precisions.append(precision)
        recalls.append(recall)

    return np.array(precisions), np.array(recalls), thresholds


def fp_per_correct(
    labels: np.ndarray,
    probabilities: np.ndarray,
    recall_threshold: float = 0.6
) -> float:
    """
    计算在给定召回率下的FP/TP比率(用于不平衡数据)

    Args:
        labels: 真实标签
        probabilities: 预测概率
        recall_threshold: 目标召回率

    Returns:
        fp_per_tp: FP/TP比率
    """
    precisions, recalls, thresholds = pr_curve(labels, probabilities)

    # 找到最接近目标召回率的阈值
    idx = np.argmin(np.abs(recalls - recall_threshold))
    threshold = thresholds[idx]

    # 计算该阈值下的混淆矩阵
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    if tp == 0:
        return float('inf')

    return fp / tp


class MetricsTracker:
    """指标追踪器"""

    def __init__(self):
        self.reset()

    def reset(self):
        """重置所有指标"""
        self.predictions = []
        self.labels = []
        self.probabilities = []
        self.losses = []

    def update(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None,
        loss: Optional[float] = None
    ):
        """更新指标"""
        self.predictions.extend(predictions.cpu().numpy().tolist())
        self.labels.extend(labels.cpu().numpy().tolist())

        if probabilities is not None:
            self.probabilities.extend(probabilities.cpu().numpy().tolist())

        if loss is not None:
            self.losses.append(loss)

    def compute(self) -> Dict[str, float]:
        """计算所有指标"""
        predictions = np.array(self.predictions)
        labels = np.array(self.labels)

        metrics = compute_metrics(
            predictions,
            labels,
            np.array(self.probabilities) if self.probabilities else None
        )

        if self.losses:
            metrics['loss'] = np.mean(self.losses)

        return metrics

    def get_confusion_matrix(self) -> np.ndarray:
        """获取混淆矩阵"""
        return confusion_matrix(
            np.array(self.labels),
            np.array(self.predictions)
        )


if __name__ == "__main__":
    print("="*50)
    print("测试评估指标")
    print("="*50)

    # 创建虚拟数据
    np.random.seed(42)
    n_samples = 1000

    # 模拟不平衡数据(10:1)
    labels = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    probabilities = np.random.rand(n_samples)

    # 让正类有更高的概率
    probabilities[labels == 1] = np.clip(probabilities[labels == 1] + 0.3, 0, 1)

    predictions = (probabilities > 0.5).astype(int)

    # 计算指标
    print("\n计算评估指标...")
    metrics = compute_metrics(predictions, labels, probabilities)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"MCC: {metrics['mcc']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"AUROC: {metrics['auroc']:.4f}")
    print(f"AUPR: {metrics['aupr']:.4f}")

    # 混淆矩阵
    print(f"\n混淆矩阵:")
    print(f"TN: {metrics['true_negatives']}, FP: {metrics['false_positives']}")
    print(f"FN: {metrics['false_negatives']}, TP: {metrics['true_positives']}")

    # FP per correct
    print(f"\nFP/TP @ 60% recall: {fp_per_correct(labels, probabilities, 0.6):.2f}")

    # 测试MetricsTracker
    print("\n测试MetricsTracker...")
    tracker = MetricsTracker()

    # 分批更新
    for i in range(0, n_samples, 100):
        batch_preds = torch.tensor(predictions[i:i+100])
        batch_labels = torch.tensor(labels[i:i+100])
        batch_probs = torch.tensor(probabilities[i:i+100])

        tracker.update(batch_preds, batch_labels, batch_probs, loss=0.5)

    tracked_metrics = tracker.compute()
    print(f"Tracked MCC: {tracked_metrics['mcc']:.4f}")
    print(f"Tracked AUROC: {tracked_metrics['auroc']:.4f}")

    print("\n评估指标测试通过! ✓")
