"""
Branch 1: Entropy-Based Dynamic Masking and Confidence-Adaptive Weighting

Core mechanism:
- Compute Shannon entropy of model predictions as uncertainty measure
- Map entropy to per-sample fusion weights via exponential decay or linear penalty
- Maintain EMA-based dynamic entropy threshold for hard masking
- Adaptively fuse model predictions with KNN pseudo-labels at sample level

Key insight:
On CIFAR-10 (low entropy), most samples get high model weight -> preserves accuracy gains.
On fine-grained/crowdsourced data (high entropy), dynamic mask blocks noisy KNN fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np

from utils.entropy import (
    shannon_entropy,
    normalized_entropy,
    entropy_to_weight_exponential,
    entropy_to_weight_linear,
    compute_ema_threshold,
    adaptive_fusion,
    knn_search
)


class EntropyDynamicFusion(nn.Module):
    """
    Sample-level entropy-aware adaptive fusion module.

    Replaces static global fusion coefficient with per-sample dynamic weights
    computed from prediction entropy. Includes EMA-based dynamic masking to
    block KNN fusion for extremely uncertain samples.
    """

    def __init__(
        self,
        num_classes: int,
        gamma: float = 2.0,
        weight_mode: str = 'exponential',
        ema_momentum: float = 0.99,
        mask_quantile: float = 0.75,
        enable_masking: bool = True,
        temperature: float = 1.0
    ):
        """
        Args:
            num_classes: total number of classes C
            gamma: decay rate for exponential weight mapping
            weight_mode: 'exponential' or 'linear' weight computation
            ema_momentum: momentum for EMA threshold update
            mask_quantile: quantile for dynamic entropy threshold
            enable_masking: whether to enable hard masking for extreme cases
            temperature: temperature scaling for model logits before entropy computation
        """
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.weight_mode = weight_mode
        self.ema_momentum = ema_momentum
        self.mask_quantile = mask_quantile
        self.enable_masking = enable_masking
        self.temperature = temperature

        # EMA entropy threshold (initialized to maximum entropy)
        self.register_buffer('ema_threshold', torch.tensor(np.log(num_classes)))
        # Running statistics
        self.register_buffer('entropy_running_mean', torch.tensor(0.0))
        self.register_buffer('entropy_running_var', torch.tensor(1.0))
        self.register_buffer('num_updates', torch.tensor(0))

    def compute_weights(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute per-sample fusion weights from model logits.

        Args:
            logits: (B, C) raw model output logits

        Returns:
            weights: (B,) fusion weights in [0, 1], higher = trust model more
            entropy: (B,) entropy values
            mask: (B,) boolean mask, True = block KNN fusion
        """
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=-1)

        # Compute Shannon entropy
        entropy = shannon_entropy(probs)

        # Compute per-sample weights
        if self.weight_mode == 'exponential':
            weights = entropy_to_weight_exponential(entropy, self.gamma)
        elif self.weight_mode == 'linear':
            weights = entropy_to_weight_linear(entropy, self.num_classes)
        else:
            raise ValueError(f"Unknown weight_mode: {self.weight_mode}")

        # Compute dynamic mask
        mask = torch.zeros(logits.size(0), dtype=torch.bool, device=logits.device)
        if self.enable_masking:
            mask = entropy > self.ema_threshold

        return weights, entropy, mask

    @torch.no_grad()
    def update_threshold(self, entropy: torch.Tensor):
        """Update EMA entropy threshold from current batch statistics."""
        new_threshold = compute_ema_threshold(
            entropy,
            self.ema_threshold.item(),
            momentum=self.ema_momentum,
            quantile=self.mask_quantile
        )
        self.ema_threshold.fill_(new_threshold)

        # Update running statistics
        batch_mean = entropy.mean()
        batch_var = entropy.var()
        n = self.num_updates.item()

        if n == 0:
            self.entropy_running_mean.fill_(batch_mean.item())
            self.entropy_running_var.fill_(batch_var.item())
        else:
            self.entropy_running_mean.mul_(0.99).add_(batch_mean * 0.01)
            self.entropy_running_var.mul_(0.99).add_(batch_var * 0.01)

        self.num_updates.add_(1)

    def forward(
        self,
        model_logits: torch.Tensor,
        knn_probs: torch.Tensor,
        update_stats: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Perform entropy-aware adaptive fusion.

        Args:
            model_logits: (B, C) raw model logits
            knn_probs: (B, C) KNN pseudo-label distributions
            update_stats: whether to update EMA statistics

        Returns:
            Dict containing:
                - fused_probs: (B, C) adaptively fused probability distributions
                - model_probs: (B, C) model probabilities
                - weights: (B,) per-sample fusion weights
                - entropy: (B,) prediction entropy values
                - mask: (B,) dynamic masking flags
                - mask_ratio: scalar, fraction of masked samples
        """
        model_probs = F.softmax(model_logits / self.temperature, dim=-1)
        weights, entropy, mask = self.compute_weights(model_logits)

        # Perform adaptive fusion
        fused_probs = adaptive_fusion(model_probs, knn_probs, weights, mask)

        # Update EMA threshold
        if update_stats and self.training:
            self.update_threshold(entropy)

        mask_ratio = mask.float().mean()

        return {
            'fused_probs': fused_probs,
            'model_probs': model_probs,
            'weights': weights,
            'entropy': entropy,
            'mask': mask,
            'mask_ratio': mask_ratio,
        }


class Branch1Trainer:
    """
    Complete training pipeline for Branch 1: Entropy-Based Dynamic Masking.

    Integrates:
    - WideResNet backbone for feature extraction and classification
    - Feature bank for KNN pseudo-label generation
    - EntropyDynamicFusion module for adaptive fusion
    - Standard cross-entropy loss with optional consistency regularization
    """

    def __init__(
        self,
        model: nn.Module,
        fusion_module: EntropyDynamicFusion,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        feature_bank_size: int = 50000,
        feature_dim: int = 128,
        knn_k: int = 7,
        knn_temperature: float = 0.1,
        num_classes: int = 10,
        lambda_unsup: float = 1.0,
        device: str = 'cuda'
    ):
        self.model = model
        self.fusion = fusion_module
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        self.num_classes = num_classes
        self.lambda_unsup = lambda_unsup
        self.device = device

        # Initialize feature bank
        self.feature_bank = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.bank_ptr = 0
        self.bank_filled = False

    @torch.no_grad()
    def update_feature_bank(self, features: torch.Tensor, labels: torch.Tensor):
        """Update circular feature bank with new features and labels."""
        batch_size = features.size(0)
        bank_size = self.feature_bank.size(0)

        if self.bank_ptr + batch_size > bank_size:
            overflow = (self.bank_ptr + batch_size) - bank_size
            self.feature_bank[self.bank_ptr:] = features[:batch_size - overflow]
            self.label_bank[self.bank_ptr:] = labels[:batch_size - overflow]
            self.feature_bank[:overflow] = features[batch_size - overflow:]
            self.label_bank[:overflow] = labels[batch_size - overflow:]
            self.bank_filled = True
        else:
            self.feature_bank[self.bank_ptr:self.bank_ptr + batch_size] = features
            self.label_bank[self.bank_ptr:self.bank_ptr + batch_size] = labels

        self.bank_ptr = (self.bank_ptr + batch_size) % bank_size

    def get_valid_bank(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the currently filled portion of the feature bank."""
        if self.bank_filled:
            return self.feature_bank, self.label_bank
        else:
            return self.feature_bank[:self.bank_ptr], self.label_bank[:self.bank_ptr]

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, float]:
        """
        Single training step for Branch 1.

        Args:
            labeled_batch: dict with 'img', 'label'
            unlabeled_batch: dict with 'img_weak', 'img_strong', 'label'

        Returns:
            Dict of loss components and diagnostics
        """
        self.model.train()
        self.fusion.train()

        # === Labeled forward pass ===
        img_l = labeled_batch['img'].to(self.device)
        labels = labeled_batch['label'].to(self.device)

        logits_l, features_l = self.model.forward_with_features(img_l)
        loss_supervised = F.cross_entropy(logits_l, labels)

        # Update feature bank with labeled data
        self.update_feature_bank(features_l.detach(), labels)

        # === Unlabeled forward pass with KNN fusion ===
        loss_unsup = torch.tensor(0.0, device=self.device)
        diagnostics = {}

        if unlabeled_batch is not None and self.bank_ptr > self.knn_k:
            img_uw = unlabeled_batch['img_weak'].to(self.device)
            img_us = unlabeled_batch['img_strong'].to(self.device)

            with torch.no_grad():
                logits_uw, features_uw = self.model.forward_with_features(img_uw)

                # KNN search in feature bank
                bank_feats, bank_labels = self.get_valid_bank()
                knn_probs, knn_dists, knn_idx = knn_search(
                    features_uw, bank_feats, bank_labels,
                    k=self.knn_k,
                    temperature=self.knn_temperature,
                    num_classes=self.num_classes
                )

                # Entropy-aware adaptive fusion
                fusion_result = self.fusion(logits_uw, knn_probs)
                fused_targets = fusion_result['fused_probs']

                # Generate pseudo-labels from fused distributions
                max_probs, pseudo_labels = fused_targets.max(dim=-1)

            # Strong augmentation forward pass
            logits_us = self.model(img_us)
            log_probs_us = F.log_softmax(logits_us, dim=-1)

            # Cross-entropy with soft fused targets
            loss_unsup = -(fused_targets * log_probs_us).sum(dim=-1).mean()

            diagnostics.update({
                'entropy_mean': fusion_result['entropy'].mean().item(),
                'weight_mean': fusion_result['weights'].mean().item(),
                'mask_ratio': fusion_result['mask_ratio'].item(),
                'pseudo_label_acc': (
                    pseudo_labels == unlabeled_batch['label'].to(self.device)
                ).float().mean().item(),
            })

        # === Total loss ===
        total_loss = loss_supervised + self.lambda_unsup * loss_unsup

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        results = {
            'loss_total': total_loss.item(),
            'loss_supervised': loss_supervised.item(),
            'loss_unsupervised': loss_unsup.item(),
        }
        results.update(diagnostics)

        return results
