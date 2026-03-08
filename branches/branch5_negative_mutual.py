"""
Branch 5: Pseudo-Negative Mutual Learning and Uncertainty Variance Correction

Core mechanism:
- Dual-model mutual learning with pseudo-negative label exchange
- Instead of sharing risky positive pseudo-labels, models share confident negatives
- MC-Dropout based uncertainty estimation for sample-level variance correction
- Uncertainty-aware loss weighting to down-weight unreliable samples
- Variance regularization as explicit penalty term

Key insight:
In fine-grained classification (CUB-200), positive pseudo-label confidence is often
insufficient. Negative labels ("this is definitely NOT class X") are more reliable
and safely reduce the search space without risking catastrophic confirmation bias.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import numpy as np

from utils.entropy import shannon_entropy, knn_search, mc_dropout_uncertainty


class PseudoNegativeLearning(nn.Module):
    """
    Pseudo-negative label generation and exclusion-based learning.

    Instead of asserting what class a sample belongs to, this module generates
    confident assertions about what classes a sample does NOT belong to.
    """

    def __init__(
        self,
        num_classes: int,
        top_n_negatives: int = 5,
        negative_confidence_threshold: float = 0.01,
        negative_loss_weight: float = 1.0,
        temperature: float = 1.0
    ):
        """
        Args:
            num_classes: total number of classes
            top_n_negatives: number of negative classes to generate per sample
            negative_confidence_threshold: max probability for a class to be labeled as negative
            negative_loss_weight: weight for the negative learning loss
            temperature: temperature for softmax calibration
        """
        super().__init__()
        self.num_classes = num_classes
        self.top_n = top_n_negatives
        self.neg_threshold = negative_confidence_threshold
        self.neg_weight = negative_loss_weight
        self.temperature = temperature

    def generate_negative_labels(
        self,
        logits: torch.Tensor,
        min_confidence: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate pseudo-negative labels from model predictions.

        A class is labeled as "negative" if:
        1. Its predicted probability is below neg_threshold
        2. The model's maximum prediction confidence exceeds min_confidence

        Args:
            logits: (B, C) raw logits from model
            min_confidence: minimum max-class confidence for the model to generate negatives

        Returns:
            neg_mask: (B, C) binary mask, 1 = confident negative class
            neg_confidence: (B,) overall confidence of negative assertion
        """
        probs = F.softmax(logits / self.temperature, dim=-1)
        max_conf = probs.max(dim=-1)[0]  # (B,)

        # Only generate negatives when model is sufficiently confident
        confident = max_conf > min_confidence  # (B,)

        # Sort classes by probability (ascending)
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=False)

        neg_mask = torch.zeros_like(probs)
        for i in range(min(self.top_n, self.num_classes - 1)):
            # Classes with very low probability are confident negatives
            low_prob_classes = sorted_idx[:, i]
            is_below_threshold = sorted_probs[:, i] < self.neg_threshold
            should_mark = confident & is_below_threshold
            neg_mask.scatter_(1, low_prob_classes.unsqueeze(1),
                              should_mark.float().unsqueeze(1))

        neg_confidence = confident.float() * max_conf

        return neg_mask, neg_confidence

    def negative_exclusion_loss(
        self,
        logits: torch.Tensor,
        neg_mask: torch.Tensor,
        neg_confidence: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute loss that penalizes high probability on negative classes.
        For each negative class, minimize its predicted probability.

        L_neg = sum(neg_mask * log(1 - softmax(logits)))

        Args:
            logits: (B, C) logits from the learning model
            neg_mask: (B, C) pseudo-negative mask from the teaching model
            neg_confidence: (B,) optional per-sample confidence weights

        Returns:
            Scalar negative exclusion loss
        """
        probs = F.softmax(logits, dim=-1)

        # For negative classes, we want P(class) -> 0, i.e., log(1 - P(class)) -> 0
        neg_probs = probs * neg_mask
        # Avoid log(0) by clamping
        neg_loss = -torch.log(1 - neg_probs.clamp(max=0.99) + 1e-8) * neg_mask

        if neg_confidence is not None:
            neg_loss = neg_loss * neg_confidence.unsqueeze(-1)

        # Average over non-zero entries
        n_negatives = neg_mask.sum()
        if n_negatives > 0:
            return neg_loss.sum() / n_negatives
        else:
            return torch.tensor(0.0, device=logits.device)


class UncertaintyVarianceCorrection(nn.Module):
    """
    MC-Dropout based uncertainty estimation with variance-aware loss correction.

    Performs multiple stochastic forward passes to estimate:
    1. Predictive mean (more robust than single pass)
    2. Predictive variance (uncertainty score)

    Uses variance to:
    - Down-weight unreliable samples in loss computation
    - Add explicit variance regularization penalty
    """

    def __init__(
        self,
        n_mc_passes: int = 10,
        variance_weight: float = 0.1,
        uncertainty_threshold: float = 0.5,
        dropout_rate: float = 0.1
    ):
        """
        Args:
            n_mc_passes: number of MC-Dropout forward passes
            variance_weight: weight for variance regularization term
            uncertainty_threshold: threshold for high-uncertainty masking
            dropout_rate: dropout probability for MC estimation
        """
        super().__init__()
        self.n_passes = n_mc_passes
        self.var_weight = variance_weight
        self.unc_threshold = uncertainty_threshold
        self.dropout_rate = dropout_rate

    @torch.no_grad()
    def estimate_uncertainty(
        self,
        model: nn.Module,
        x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Estimate prediction uncertainty via MC-Dropout.

        Args:
            model: neural network (must have dropout layers)
            x: (B, ...) input tensor

        Returns:
            Dict with mean prediction, variance, uncertainty scores
        """
        model.train()  # Enable dropout

        predictions = []
        for _ in range(self.n_passes):
            logits = model(x)
            probs = F.softmax(logits, dim=-1)
            predictions.append(probs)

        predictions = torch.stack(predictions, dim=0)  # (T, B, C)

        mean_pred = predictions.mean(dim=0)  # (B, C)
        variance = predictions.var(dim=0)  # (B, C)

        # Total predictive variance per sample
        total_var = variance.sum(dim=-1)  # (B,)

        # Uncertainty score (normalized)
        max_var = 0.25  # Maximum possible variance for binary prediction
        uncertainty = (total_var / max_var).clamp(max=1.0)

        # High uncertainty mask
        high_unc_mask = uncertainty > self.unc_threshold

        return {
            'mean_pred': mean_pred,
            'variance': variance,
            'total_variance': total_var,
            'uncertainty': uncertainty,
            'high_uncertainty_mask': high_unc_mask,
        }

    def variance_corrected_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        uncertainty: torch.Tensor,
        variance: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute uncertainty-aware loss with variance correction.

        1. Down-weight loss for high-uncertainty samples
        2. Add variance regularization penalty

        Args:
            logits: (B, C) model logits
            targets: (B, C) soft target distributions
            uncertainty: (B,) uncertainty scores
            variance: (B, C) predictive variance

        Returns:
            Dict with corrected loss and components
        """
        # Base cross-entropy loss
        log_probs = F.log_softmax(logits, dim=-1)
        per_sample_loss = -(targets * log_probs).sum(dim=-1)  # (B,)

        # Uncertainty-based sample weighting (inverse uncertainty)
        sample_weights = 1.0 / (1.0 + uncertainty)
        sample_weights = sample_weights / sample_weights.sum() * sample_weights.size(0)

        weighted_loss = (per_sample_loss * sample_weights).mean()

        # Variance regularization: penalize high variance on predicted class
        pred_class = targets.argmax(dim=-1)  # (B,)
        pred_var = variance[torch.arange(variance.size(0)), pred_class]  # (B,)
        var_reg = pred_var.mean()

        total_loss = weighted_loss + self.var_weight * var_reg

        return {
            'loss_total': total_loss,
            'loss_weighted': weighted_loss,
            'loss_var_reg': var_reg,
            'avg_uncertainty': uncertainty.mean(),
            'avg_sample_weight': sample_weights.mean(),
            'high_unc_ratio': (uncertainty > self.unc_threshold).float().mean(),
        }


class Branch5Trainer:
    """
    Training pipeline for Branch 5: Pseudo-Negative Mutual Learning.

    Orchestrates:
    - Two independent sub-models (model_a, model_b)
    - Alternating pseudo-negative label exchange
    - MC-Dropout uncertainty estimation
    - Variance-corrected loss computation
    """

    def __init__(
        self,
        model_pair: nn.Module,  # MutualLearningPair
        neg_module: PseudoNegativeLearning,
        unc_module: UncertaintyVarianceCorrection,
        optimizer_a: torch.optim.Optimizer,
        optimizer_b: torch.optim.Optimizer,
        scheduler_a: Optional[object] = None,
        scheduler_b: Optional[object] = None,
        feature_bank_size: int = 50000,
        feature_dim: int = 128,
        knn_k: int = 7,
        knn_temperature: float = 0.1,
        num_classes: int = 200,
        lambda_neg: float = 0.5,
        lambda_unsup: float = 1.0,
        device: str = 'cuda'
    ):
        self.model_pair = model_pair
        self.neg_module = neg_module
        self.unc_module = unc_module
        self.optimizer_a = optimizer_a
        self.optimizer_b = optimizer_b
        self.scheduler_a = scheduler_a
        self.scheduler_b = scheduler_b
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        self.num_classes = num_classes
        self.lambda_neg = lambda_neg
        self.lambda_unsup = lambda_unsup
        self.device = device

        # Separate feature banks for each sub-model
        self.bank_a = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.bank_b = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.bank_ptr = 0
        self.bank_filled = False
        self.bank_size = feature_bank_size

    @torch.no_grad()
    def update_banks(self, feats_a: torch.Tensor, feats_b: torch.Tensor,
                     labels: torch.Tensor):
        bs = feats_a.size(0)
        end = self.bank_ptr + bs
        if end > self.bank_size:
            overflow = end - self.bank_size
            self.bank_a[self.bank_ptr:] = feats_a[:bs - overflow]
            self.bank_b[self.bank_ptr:] = feats_b[:bs - overflow]
            self.label_bank[self.bank_ptr:] = labels[:bs - overflow]
            self.bank_a[:overflow] = feats_a[bs - overflow:]
            self.bank_b[:overflow] = feats_b[bs - overflow:]
            self.label_bank[:overflow] = labels[bs - overflow:]
            self.bank_filled = True
        else:
            self.bank_a[self.bank_ptr:end] = feats_a
            self.bank_b[self.bank_ptr:end] = feats_b
            self.label_bank[self.bank_ptr:end] = labels
        self.bank_ptr = (self.bank_ptr + bs) % self.bank_size

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None,
        current_role: str = 'a_teaches_b'
    ) -> Dict[str, float]:
        """
        One mutual learning step.

        Args:
            labeled_batch: labeled data dict
            unlabeled_batch: unlabeled data dict
            current_role: 'a_teaches_b' or 'b_teaches_a'
        """
        self.model_pair.train()

        img_l = labeled_batch['img'].to(self.device)
        labels = labeled_batch['label'].to(self.device)

        # Forward both models on labeled data
        logits_a, feats_a = self.model_pair.forward_a(img_l)
        logits_b, feats_b = self.model_pair.forward_b(img_l)

        loss_sup_a = F.cross_entropy(logits_a, labels)
        loss_sup_b = F.cross_entropy(logits_b, labels)

        self.update_banks(feats_a.detach(), feats_b.detach(), labels)

        loss_neg = torch.tensor(0.0, device=self.device)
        loss_unsup = torch.tensor(0.0, device=self.device)
        diagnostics = {}

        if unlabeled_batch is not None and self.bank_ptr > self.knn_k:
            img_uw = unlabeled_batch['img_weak'].to(self.device)
            img_us = unlabeled_batch['img_strong'].to(self.device)

            if current_role == 'a_teaches_b':
                teacher_forward = self.model_pair.forward_a
                student_forward = self.model_pair.forward_b
                bank_feats = self.bank_a[:self.bank_ptr] if not self.bank_filled else self.bank_a
            else:
                teacher_forward = self.model_pair.forward_b
                student_forward = self.model_pair.forward_a
                bank_feats = self.bank_b[:self.bank_ptr] if not self.bank_filled else self.bank_b

            bank_labels = self.label_bank[:self.bank_ptr] if not self.bank_filled else self.label_bank

            with torch.no_grad():
                teacher_logits, teacher_feats = teacher_forward(img_uw)

                # Generate pseudo-negative labels from teacher
                neg_mask, neg_conf = self.neg_module.generate_negative_labels(
                    teacher_logits
                )

                # KNN for positive signal
                knn_probs, _, _ = knn_search(
                    teacher_feats, bank_feats, bank_labels,
                    k=self.knn_k, temperature=self.knn_temperature,
                    num_classes=self.num_classes
                )

            # Student forward on strong augmentation
            student_logits_s = student_forward(img_us)[0]

            # Negative exclusion loss
            loss_neg = self.neg_module.negative_exclusion_loss(
                student_logits_s, neg_mask, neg_conf
            )

            # Optional: uncertainty-corrected positive fusion loss
            with torch.no_grad():
                unc_result = self.unc_module.estimate_uncertainty(
                    self.model_pair.model_a if current_role == 'a_teaches_b'
                    else self.model_pair.model_b,
                    img_uw
                )

            student_logits_w = student_forward(img_uw)[0]
            unc_loss_dict = self.unc_module.variance_corrected_loss(
                student_logits_w,
                knn_probs,
                unc_result['uncertainty'],
                unc_result['variance']
            )
            loss_unsup = unc_loss_dict['loss_total']

            diagnostics.update({
                'neg_ratio': neg_mask.mean().item(),
                'neg_confidence': neg_conf.mean().item(),
                'avg_uncertainty': unc_result['uncertainty'].mean().item(),
                'high_unc_ratio': unc_result['high_uncertainty_mask'].float().mean().item(),
            })

        # Total loss for both models
        if current_role == 'a_teaches_b':
            total_loss = (
                loss_sup_b
                + self.lambda_neg * loss_neg
                + self.lambda_unsup * loss_unsup
                + 0.1 * loss_sup_a  # Small supervised signal for teacher
            )
            self.optimizer_b.zero_grad()
            self.optimizer_a.zero_grad()
            total_loss.backward()
            self.optimizer_b.step()
            self.optimizer_a.step()
            if self.scheduler_b:
                self.scheduler_b.step()
            if self.scheduler_a:
                self.scheduler_a.step()
        else:
            total_loss = (
                loss_sup_a
                + self.lambda_neg * loss_neg
                + self.lambda_unsup * loss_unsup
                + 0.1 * loss_sup_b
            )
            self.optimizer_a.zero_grad()
            self.optimizer_b.zero_grad()
            total_loss.backward()
            self.optimizer_a.step()
            self.optimizer_b.step()
            if self.scheduler_a:
                self.scheduler_a.step()
            if self.scheduler_b:
                self.scheduler_b.step()

        results = {
            'loss_total': total_loss.item(),
            'loss_sup_a': loss_sup_a.item(),
            'loss_sup_b': loss_sup_b.item(),
            'loss_negative': loss_neg.item(),
            'loss_unsupervised': loss_unsup.item(),
        }
        results.update(diagnostics)
        return results
