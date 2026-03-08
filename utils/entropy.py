"""Utility functions for entropy computation, confidence metrics, and fusion helpers."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


def shannon_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Shannon entropy of probability distributions.
    H(p) = -sum(p * log(p))

    Args:
        probs: (B, C) tensor of probability distributions
        eps: small constant for numerical stability

    Returns:
        (B,) tensor of entropy values
    """
    log_probs = torch.log(probs + eps)
    entropy = -torch.sum(probs * log_probs, dim=-1)
    return entropy


def normalized_entropy(probs: torch.Tensor, num_classes: int, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute normalized entropy in [0, 1] range.
    H_norm(p) = H(p) / log(C)

    Args:
        probs: (B, C) tensor of probability distributions
        num_classes: total number of classes C
        eps: small constant

    Returns:
        (B,) tensor of normalized entropy in [0, 1]
    """
    H = shannon_entropy(probs, eps)
    max_entropy = np.log(num_classes)
    return H / max_entropy


def entropy_to_weight_exponential(entropy: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    Convert entropy to fusion weight using exponential decay.
    w = exp(-gamma * H)

    Low entropy (confident) -> high weight on model prediction
    High entropy (uncertain) -> low weight on model prediction (more KNN)

    Args:
        entropy: (B,) tensor of entropy values
        gamma: decay rate controlling sensitivity

    Returns:
        (B,) tensor of weights in (0, 1]
    """
    return torch.exp(-gamma * entropy)


def entropy_to_weight_linear(entropy: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Convert entropy to fusion weight using normalized linear penalty.
    w = max(0, 1 - H / log(C))

    Args:
        entropy: (B,) tensor of entropy values
        num_classes: total number of classes

    Returns:
        (B,) tensor of weights in [0, 1]
    """
    max_entropy = np.log(num_classes)
    weights = 1.0 - entropy / max_entropy
    return torch.clamp(weights, min=0.0, max=1.0)


def compute_ema_threshold(
    current_entropy: torch.Tensor,
    prev_threshold: float,
    momentum: float = 0.99,
    quantile: float = 0.75
) -> float:
    """
    Compute EMA-based dynamic entropy threshold for masking.

    Args:
        current_entropy: (B,) entropy values from current batch
        prev_threshold: previous EMA threshold
        momentum: EMA momentum coefficient
        quantile: quantile of entropy distribution for threshold

    Returns:
        Updated EMA threshold
    """
    batch_threshold = torch.quantile(current_entropy, quantile).item()
    new_threshold = momentum * prev_threshold + (1 - momentum) * batch_threshold
    return new_threshold


def adaptive_fusion(
    model_pred: torch.Tensor,
    knn_pred: torch.Tensor,
    weights: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Perform sample-level adaptive fusion of model predictions and KNN labels.
    y_hat = w * y_model + (1-w) * y_knn

    When mask is active (True), force w=1 (use only model prediction).

    Args:
        model_pred: (B, C) model prediction probabilities
        knn_pred: (B, C) KNN pseudo-label distributions
        weights: (B,) per-sample fusion weights
        mask: (B,) boolean mask; True = block KNN fusion

    Returns:
        (B, C) fused prediction distributions
    """
    w = weights.unsqueeze(-1)  # (B, 1)

    if mask is not None:
        # Where mask is True, force weight to 1.0 (only model pred)
        w = torch.where(mask.unsqueeze(-1), torch.ones_like(w), w)

    fused = w * model_pred + (1 - w) * knn_pred
    # Re-normalize to ensure valid distribution
    fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-8)
    return fused


def mc_dropout_uncertainty(
    model: torch.nn.Module,
    x: torch.Tensor,
    n_forward: int = 10,
    dropout_rate: float = 0.1
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate prediction uncertainty via Monte Carlo Dropout.

    Args:
        model: neural network with dropout layers
        x: (B, ...) input tensor
        n_forward: number of stochastic forward passes
        dropout_rate: dropout probability (applied during inference)

    Returns:
        mean_pred: (B, C) mean prediction across passes
        uncertainty: (B,) predictive variance (uncertainty score)
    """
    model.train()  # Enable dropout
    predictions = []

    with torch.no_grad():
        for _ in range(n_forward):
            pred = F.softmax(model(x), dim=-1)
            predictions.append(pred)

    predictions = torch.stack(predictions, dim=0)  # (T, B, C)
    mean_pred = predictions.mean(dim=0)  # (B, C)

    # Predictive variance as uncertainty
    variance = predictions.var(dim=0).sum(dim=-1)  # (B,)

    return mean_pred, variance


def label_smoothing(
    pseudo_labels: torch.Tensor,
    num_classes: int,
    smoothing: float = 0.1
) -> torch.Tensor:
    """
    Apply label smoothing to pseudo-label distributions.
    y_smooth = (1 - r) * y + r/C * 1

    Args:
        pseudo_labels: (B, C) pseudo-label distributions (can be one-hot or soft)
        num_classes: total number of classes C
        smoothing: smoothing factor r in [0, 1]

    Returns:
        (B, C) smoothed label distributions
    """
    uniform = torch.ones_like(pseudo_labels) / num_classes
    smoothed = (1 - smoothing) * pseudo_labels + smoothing * uniform
    return smoothed


def knn_search(
    query_features: torch.Tensor,
    bank_features: torch.Tensor,
    bank_labels: torch.Tensor,
    k: int = 5,
    temperature: float = 0.1,
    num_classes: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform KNN search and generate soft pseudo-labels.

    Args:
        query_features: (B, D) query feature vectors
        bank_features: (N, D) feature bank
        bank_labels: (N,) labels for feature bank (can be soft: (N, C))
        k: number of nearest neighbors
        temperature: softmax temperature for distance weighting
        num_classes: number of classes

    Returns:
        knn_probs: (B, C) distance-weighted KNN pseudo-label distributions
        distances: (B, K) distances to K nearest neighbors
        indices: (B, K) indices of K nearest neighbors
    """
    # Normalize features
    query_norm = F.normalize(query_features, dim=-1)
    bank_norm = F.normalize(bank_features, dim=-1)

    # Cosine similarity
    sim_matrix = torch.mm(query_norm, bank_norm.t())  # (B, N)

    # Top-K neighbors
    topk_sim, topk_idx = sim_matrix.topk(k, dim=-1)  # (B, K)

    # Distance-weighted voting
    weights = F.softmax(topk_sim / temperature, dim=-1)  # (B, K)

    if bank_labels.dim() == 1:
        # Convert to one-hot
        neighbor_labels = F.one_hot(bank_labels[topk_idx], num_classes).float()  # (B, K, C)
    else:
        neighbor_labels = bank_labels[topk_idx]  # (B, K, C)

    # Weighted aggregation
    knn_probs = torch.einsum('bk,bkc->bc', weights, neighbor_labels)

    distances = 1 - topk_sim  # Convert similarity to distance
    return knn_probs, distances, topk_idx
