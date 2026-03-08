"""
Branch 4: Adaptive Graph Neural Learning with Dynamic Adjacency Matrix

Core mechanism:
- Sample-wise adaptive K selection based on local feature density
- Dynamic adjacency matrix that co-evolves with model training
- Dual graph structure: instance similarity graph + label correlation graph
- Graph-based label propagation with learnable edge weights
- Automatic edge pruning for confused class pairs

Key insight:
Fixed global K and static distance metrics fail when feature density varies
across the manifold. Dense regions (core samples) benefit from larger K,
while sparse boundary regions need smaller K to avoid cross-class contamination.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np

from utils.entropy import shannon_entropy


class AdaptiveKNN(nn.Module):
    """
    Sample-wise adaptive KNN with density-aware K selection.

    Instead of global K, computes local feature density and adjusts K per sample:
    - Dense regions (many close neighbors): use larger K for smooth label propagation
    - Sparse regions (few close neighbors): use smaller K to avoid boundary crossing
    """

    def __init__(
        self,
        k_min: int = 3,
        k_max: int = 15,
        density_percentile: float = 0.1,
        temperature: float = 0.1,
        num_classes: int = 10
    ):
        """
        Args:
            k_min: minimum number of neighbors
            k_max: maximum number of neighbors
            density_percentile: fraction of bank used to estimate local density
            temperature: softmax temperature for distance weighting
            num_classes: number of classes
        """
        super().__init__()
        self.k_min = k_min
        self.k_max = k_max
        self.density_percentile = density_percentile
        self.temperature = temperature
        self.num_classes = num_classes

    def estimate_local_density(
        self,
        query: torch.Tensor,
        bank: torch.Tensor
    ) -> torch.Tensor:
        """
        Estimate local feature density around each query point.

        Uses the average distance to the nearest density_percentile% of the bank
        as a proxy for local density. Lower distance = higher density.

        Args:
            query: (B, D) query features
            bank: (N, D) feature bank

        Returns:
            density: (B,) density scores (higher = denser region)
        """
        query_norm = F.normalize(query, dim=-1)
        bank_norm = F.normalize(bank, dim=-1)

        sim = torch.mm(query_norm, bank_norm.t())  # (B, N)

        # Number of neighbors to consider for density estimation
        n_density = max(1, int(bank.size(0) * self.density_percentile))
        n_density = min(n_density, bank.size(0))

        topk_sim, _ = sim.topk(n_density, dim=-1)  # (B, n_density)
        avg_similarity = topk_sim.mean(dim=-1)  # (B,)

        # Higher similarity = higher density
        return avg_similarity

    def compute_adaptive_k(self, density: torch.Tensor) -> torch.Tensor:
        """
        Map local density to adaptive K values.

        High density -> larger K (safe to aggregate more neighbors)
        Low density -> smaller K (restricted to avoid cross-class errors)

        Args:
            density: (B,) density scores

        Returns:
            k_values: (B,) integer K values per sample
        """
        # Normalize density to [0, 1]
        d_min, d_max = density.min(), density.max()
        if d_max - d_min < 1e-8:
            normalized = torch.ones_like(density) * 0.5
        else:
            normalized = (density - d_min) / (d_max - d_min)

        # Linear mapping to [k_min, k_max]
        k_float = self.k_min + normalized * (self.k_max - self.k_min)
        k_values = k_float.round().long().clamp(self.k_min, self.k_max)

        return k_values

    def forward(
        self,
        query: torch.Tensor,
        bank_features: torch.Tensor,
        bank_labels: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Perform adaptive KNN search with per-sample K values.

        Args:
            query: (B, D) query features
            bank_features: (N, D) feature bank
            bank_labels: (N,) or (N, C) labels

        Returns:
            Dict with knn_probs, k_values, density, etc.
        """
        density = self.estimate_local_density(query, bank_features)
        k_values = self.compute_adaptive_k(density)

        # Use k_max for initial retrieval, then mask based on per-sample K
        query_norm = F.normalize(query, dim=-1)
        bank_norm = F.normalize(bank_features, dim=-1)
        sim = torch.mm(query_norm, bank_norm.t())

        topk_sim, topk_idx = sim.topk(self.k_max, dim=-1)  # (B, k_max)

        # Create mask for variable K per sample
        k_mask = torch.arange(self.k_max, device=query.device).unsqueeze(0)  # (1, k_max)
        k_mask = k_mask < k_values.unsqueeze(-1)  # (B, k_max)

        # Mask out neighbors beyond per-sample K
        masked_sim = topk_sim.clone()
        masked_sim[~k_mask] = -1e9  # Very low similarity for masked positions

        # Distance-weighted voting
        weights = F.softmax(masked_sim / self.temperature, dim=-1)  # (B, k_max)
        weights = weights * k_mask.float()  # Zero out masked positions

        # Re-normalize weights
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Aggregate labels
        if bank_labels.dim() == 1:
            neighbor_labels = F.one_hot(bank_labels[topk_idx], self.num_classes).float()
        else:
            neighbor_labels = bank_labels[topk_idx]

        knn_probs = torch.einsum('bk,bkc->bc', weights, neighbor_labels)

        return {
            'knn_probs': knn_probs,
            'k_values': k_values,
            'density': density,
            'topk_sim': topk_sim,
            'topk_idx': topk_idx,
            'effective_weights': weights,
        }


class DynamicAdjacencyMatrix(nn.Module):
    """
    Learnable dynamic adjacency matrix for graph-based label propagation.

    Maintains two co-evolving graphs:
    1. Instance similarity graph: captures visual feature proximity
    2. Label correlation graph: captures class co-occurrence patterns

    Both graphs are updated during training based on model predictions
    and pseudo-label clustering compactness.
    """

    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        graph_hidden_dim: int = 64,
        pruning_threshold: float = 0.1,
        ema_decay: float = 0.99
    ):
        super().__init__()
        self.num_classes = num_classes
        self.pruning_threshold = pruning_threshold
        self.ema_decay = ema_decay

        # Learnable class-level adjacency
        self.class_adjacency = nn.Parameter(
            torch.eye(num_classes) + 0.01 * torch.randn(num_classes, num_classes)
        )

        # Graph attention for edge weight learning
        self.edge_attention = nn.Sequential(
            nn.Linear(feature_dim * 2, graph_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(graph_hidden_dim, 1),
            nn.Sigmoid()
        )

        # Label correlation matrix (EMA-updated)
        self.register_buffer(
            'label_correlation',
            torch.eye(num_classes)
        )

        # Confusion tracking for automatic pruning
        self.register_buffer(
            'confusion_count',
            torch.zeros(num_classes, num_classes)
        )

    def compute_edge_weights(
        self,
        features_i: torch.Tensor,
        features_j: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute learnable edge weights between pairs of nodes.

        Args:
            features_i: (B, D) features of source nodes
            features_j: (B, D) features of target nodes

        Returns:
            weights: (B,) edge weights in [0, 1]
        """
        concat = torch.cat([features_i, features_j], dim=-1)
        return self.edge_attention(concat).squeeze(-1)

    @torch.no_grad()
    def update_confusion_tracking(
        self,
        predictions: torch.Tensor,
        knn_labels: torch.Tensor
    ):
        """
        Track class confusion patterns for automatic edge pruning.

        When predictions and KNN frequently disagree on specific class pairs,
        increase their confusion count for potential pruning.
        """
        pred_classes = predictions.argmax(dim=-1)
        knn_classes = knn_labels.argmax(dim=-1) if knn_labels.dim() > 1 else knn_labels

        for i in range(pred_classes.size(0)):
            p, k = pred_classes[i].item(), knn_classes[i].item()
            if p != k:
                self.confusion_count[p, k] += 1
                self.confusion_count[k, p] += 1

    @torch.no_grad()
    def update_label_correlation(self, batch_labels: torch.Tensor):
        """
        Update EMA label co-occurrence correlation matrix.

        Args:
            batch_labels: (B,) batch of labels
        """
        one_hot = F.one_hot(batch_labels, self.num_classes).float()  # (B, C)
        batch_corr = torch.mm(one_hot.t(), one_hot) / max(batch_labels.size(0), 1)

        self.label_correlation = (
            self.ema_decay * self.label_correlation
            + (1 - self.ema_decay) * batch_corr
        )

    def get_pruned_adjacency(self) -> torch.Tensor:
        """
        Get adjacency matrix with confused class pairs pruned.

        Returns:
            adj: (C, C) pruned adjacency matrix
        """
        adj = torch.sigmoid(self.class_adjacency)

        # Normalize confusion counts
        total = self.confusion_count.sum()
        if total > 0:
            confusion_rate = self.confusion_count / total
            # Prune edges between highly confused class pairs
            prune_mask = confusion_rate > self.pruning_threshold
            adj = adj * (~prune_mask).float()

        # Enforce symmetry
        adj = (adj + adj.t()) / 2
        # Keep self-connections
        adj.fill_diagonal_(1.0)

        return adj

    def graph_label_propagation(
        self,
        knn_probs: torch.Tensor,
        n_iterations: int = 3
    ) -> torch.Tensor:
        """
        Perform label propagation on the dynamic class graph.

        Args:
            knn_probs: (B, C) initial KNN pseudo-label distributions
            n_iterations: number of propagation iterations

        Returns:
            propagated: (B, C) refined label distributions
        """
        adj = self.get_pruned_adjacency()

        # Normalize adjacency for propagation
        degree = adj.sum(dim=-1, keepdim=True)
        norm_adj = adj / (degree + 1e-8)

        current = knn_probs
        for _ in range(n_iterations):
            current = torch.mm(current, norm_adj)
            current = current / (current.sum(dim=-1, keepdim=True) + 1e-8)

        return current

    def forward(
        self,
        knn_probs: torch.Tensor,
        model_probs: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform graph-enhanced label fusion.

        Args:
            knn_probs: (B, C) raw KNN pseudo-labels
            model_probs: (B, C) model predictions
            features: (B, D) feature vectors (for edge weight computation)
            labels: (B,) true labels (for correlation tracking, labeled data only)

        Returns:
            Dict with refined predictions
        """
        # Update tracking statistics
        if labels is not None:
            self.update_label_correlation(labels)
        self.update_confusion_tracking(model_probs, knn_probs)

        # Graph-based label propagation
        propagated_knn = self.graph_label_propagation(knn_probs)

        # Get pruned adjacency for diagnostics
        adj = self.get_pruned_adjacency()
        sparsity = (adj < 0.1).float().mean()

        # Combine propagated KNN with model predictions
        # Use model confidence to determine fusion ratio
        model_conf = model_probs.max(dim=-1)[0]  # (B,)
        alpha = model_conf.unsqueeze(-1)  # High confidence -> trust model

        fused = alpha * model_probs + (1 - alpha) * propagated_knn
        fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-8)

        return {
            'fused_probs': fused,
            'propagated_knn': propagated_knn,
            'adjacency': adj,
            'adjacency_sparsity': sparsity,
            'model_confidence': model_conf.mean(),
        }


class Branch4Trainer:
    """Training pipeline for Branch 4: Adaptive Graph Learning."""

    def __init__(
        self,
        model: nn.Module,
        adaptive_knn: AdaptiveKNN,
        graph_module: DynamicAdjacencyMatrix,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        feature_bank_size: int = 50000,
        feature_dim: int = 128,
        num_classes: int = 10,
        lambda_unsup: float = 1.0,
        lambda_graph_reg: float = 0.01,
        device: str = 'cuda'
    ):
        self.model = model
        self.adaptive_knn = adaptive_knn
        self.graph_module = graph_module
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_classes = num_classes
        self.lambda_unsup = lambda_unsup
        self.lambda_graph_reg = lambda_graph_reg
        self.device = device

        self.feature_bank = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.bank_ptr = 0
        self.bank_filled = False

    @torch.no_grad()
    def update_bank(self, features: torch.Tensor, labels: torch.Tensor):
        bs = features.size(0)
        bank_size = self.feature_bank.size(0)
        end = self.bank_ptr + bs
        if end > bank_size:
            overflow = end - bank_size
            self.feature_bank[self.bank_ptr:] = features[:bs - overflow]
            self.label_bank[self.bank_ptr:] = labels[:bs - overflow]
            self.feature_bank[:overflow] = features[bs - overflow:]
            self.label_bank[:overflow] = labels[bs - overflow:]
            self.bank_filled = True
        else:
            self.feature_bank[self.bank_ptr:end] = features
            self.label_bank[self.bank_ptr:end] = labels
        self.bank_ptr = (self.bank_ptr + bs) % bank_size

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, float]:
        self.model.train()

        img_l = labeled_batch['img'].to(self.device)
        labels = labeled_batch['label'].to(self.device)

        logits_l, features_l = self.model.forward_with_features(img_l)
        loss_sup = F.cross_entropy(logits_l, labels)

        self.update_bank(features_l.detach(), labels)

        loss_unsup = torch.tensor(0.0, device=self.device)
        loss_graph_reg = torch.tensor(0.0, device=self.device)
        diagnostics = {}

        if unlabeled_batch is not None and self.bank_ptr > self.adaptive_knn.k_max:
            img_uw = unlabeled_batch['img_weak'].to(self.device)
            img_us = unlabeled_batch['img_strong'].to(self.device)

            with torch.no_grad():
                logits_uw, feats_uw = self.model.forward_with_features(img_uw)
                model_probs_uw = F.softmax(logits_uw, dim=-1)

                bank_f = self.feature_bank[:self.bank_ptr] if not self.bank_filled else self.feature_bank
                bank_l = self.label_bank[:self.bank_ptr] if not self.bank_filled else self.label_bank

                # Adaptive KNN search
                aknn_result = self.adaptive_knn(feats_uw, bank_f, bank_l)
                knn_probs = aknn_result['knn_probs']

                # Graph-enhanced fusion
                graph_result = self.graph_module(
                    knn_probs, model_probs_uw, feats_uw, labels=None
                )
                fused_targets = graph_result['fused_probs']

            logits_us = self.model(img_us)
            loss_unsup = -(fused_targets * F.log_softmax(logits_us, dim=-1)).sum(dim=-1).mean()

            # Graph structure regularization (encourage sparsity)
            adj = self.graph_module.get_pruned_adjacency()
            loss_graph_reg = adj.abs().mean()  # L1 regularization on adjacency

            diagnostics.update({
                'avg_k': aknn_result['k_values'].float().mean().item(),
                'avg_density': aknn_result['density'].mean().item(),
                'adj_sparsity': graph_result['adjacency_sparsity'].item(),
                'model_confidence': graph_result['model_confidence'].item(),
            })

        total_loss = (
            loss_sup
            + self.lambda_unsup * loss_unsup
            + self.lambda_graph_reg * loss_graph_reg
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        results = {
            'loss_total': total_loss.item(),
            'loss_supervised': loss_sup.item(),
            'loss_unsupervised': loss_unsup.item(),
            'loss_graph_reg': loss_graph_reg.item(),
        }
        results.update(diagnostics)
        return results
