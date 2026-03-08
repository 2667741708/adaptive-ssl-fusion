"""Evaluation metrics for semi-supervised learning experiments."""

import torch
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    top_k_accuracy_score
)


class MetricsTracker:
    """Track and compute evaluation metrics across training epochs."""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self):
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
        self.total_loss = 0.0
        self.num_batches = 0

    def update(self, preds: torch.Tensor, labels: torch.Tensor,
               probs: Optional[torch.Tensor] = None, loss: float = 0.0):
        """
        Update metrics with batch predictions.

        Args:
            preds: (B,) predicted class indices
            labels: (B,) ground truth labels
            probs: (B, C) prediction probabilities (optional)
            loss: batch loss value
        """
        self.all_preds.extend(preds.cpu().numpy().tolist())
        self.all_labels.extend(labels.cpu().numpy().tolist())
        if probs is not None:
            self.all_probs.extend(probs.cpu().numpy().tolist())
        self.total_loss += loss
        self.num_batches += 1

    def compute(self) -> Dict[str, float]:
        """Compute all metrics."""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)

        results = {}

        # Top-1 accuracy
        results['accuracy'] = accuracy_score(labels, preds)

        # Per-class precision, recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )
        results['precision_macro'] = precision
        results['recall_macro'] = recall
        results['f1_macro'] = f1

        # Weighted F1
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        results['f1_weighted'] = f1_weighted

        # Top-5 accuracy (if probabilities available and num_classes > 5)
        if len(self.all_probs) > 0 and self.num_classes > 5:
            probs = np.array(self.all_probs)
            try:
                results['top5_accuracy'] = top_k_accuracy_score(
                    labels, probs, k=5, labels=list(range(self.num_classes))
                )
            except Exception:
                results['top5_accuracy'] = 0.0

        # Average loss
        if self.num_batches > 0:
            results['avg_loss'] = self.total_loss / self.num_batches

        return results

    def compute_per_class(self) -> Dict[str, Dict[str, float]]:
        """Compute per-class metrics."""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)

        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0, labels=list(range(self.num_classes))
        )

        per_class = {}
        for i in range(self.num_classes):
            per_class[self.class_names[i]] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i])
            }

        return per_class

    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        return confusion_matrix(labels, preds, labels=list(range(self.num_classes)))


class FusionDiagnostics:
    """Diagnostic metrics specific to model-KNN fusion analysis."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.entropy_values = []
        self.fusion_weights = []
        self.mask_ratios = []
        self.knn_agreement_rates = []
        self.model_confidence_scores = []

    def update(
        self,
        entropy: torch.Tensor,
        weights: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        model_pred: Optional[torch.Tensor] = None,
        knn_pred: Optional[torch.Tensor] = None
    ):
        """Update diagnostic metrics."""
        self.entropy_values.extend(entropy.cpu().numpy().tolist())
        self.fusion_weights.extend(weights.cpu().numpy().tolist())

        if mask is not None:
            self.mask_ratios.append(mask.float().mean().item())

        if model_pred is not None and knn_pred is not None:
            model_cls = model_pred.argmax(dim=-1)
            knn_cls = knn_pred.argmax(dim=-1)
            agreement = (model_cls == knn_cls).float().mean().item()
            self.knn_agreement_rates.append(agreement)

        if model_pred is not None:
            max_conf = model_pred.max(dim=-1)[0].mean().item()
            self.model_confidence_scores.append(max_conf)

    def compute(self) -> Dict[str, float]:
        """Compute fusion diagnostic summary."""
        results = {}

        if self.entropy_values:
            ent = np.array(self.entropy_values)
            results['entropy_mean'] = float(np.mean(ent))
            results['entropy_std'] = float(np.std(ent))
            results['entropy_median'] = float(np.median(ent))

        if self.fusion_weights:
            w = np.array(self.fusion_weights)
            results['weight_mean'] = float(np.mean(w))
            results['weight_std'] = float(np.std(w))
            results['weight_below_0.5'] = float(np.mean(w < 0.5))

        if self.mask_ratios:
            results['avg_mask_ratio'] = float(np.mean(self.mask_ratios))

        if self.knn_agreement_rates:
            results['avg_knn_agreement'] = float(np.mean(self.knn_agreement_rates))

        if self.model_confidence_scores:
            results['avg_model_confidence'] = float(np.mean(self.model_confidence_scores))

        return results
