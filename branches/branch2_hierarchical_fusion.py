"""
Branch 2: Hierarchical Joint Evidence Fusion for Fine-Grained Visual Classification

Core mechanism:
- Dual classification heads: coarse-grained (superclass) + fine-grained (subclass)
- Learnable gating between coarse and fine predictions
- Coarse-level consistency check before fine-grained KNN fusion
- Optional cross-modal semantic alignment using text embeddings (TEDS)
- Dirichlet-based evidence modeling for uncertainty quantification

Key insight:
Fine-grained KNN errors often cross superclass boundaries. By enforcing coarse-level
agreement as a prerequisite for fine-grained fusion, we eliminate the most egregious
mismatches (e.g., matching "dolphin" with "rose" in CIFAR-100).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import numpy as np

from utils.entropy import shannon_entropy, knn_search


class HierarchicalEvidenceFusion(nn.Module):
    """
    Hierarchical coarse-fine evidence fusion module.

    Performs KNN matching with coarse-level consistency filtering:
    1. Extract both coarse and fine predictions
    2. For each KNN candidate, verify coarse-level agreement
    3. Only fuse fine-grained information from coarse-consistent neighbors
    4. Weight fusion by learnable gating mechanism
    """

    def __init__(
        self,
        num_fine_classes: int = 100,
        num_coarse_classes: int = 20,
        fine_to_coarse_map: Optional[List[int]] = None,
        semantic_weight: float = 0.3,
        coarse_filter_threshold: float = 0.5,
        evidence_prior: float = 1.0
    ):
        """
        Args:
            num_fine_classes: number of fine-grained classes
            num_coarse_classes: number of coarse-grained superclasses
            fine_to_coarse_map: mapping from fine class index to coarse class index
            semantic_weight: lambda weight for semantic distance in hybrid metric
            coarse_filter_threshold: min probability for coarse agreement check
            evidence_prior: Dirichlet prior concentration parameter
        """
        super().__init__()
        self.num_fine = num_fine_classes
        self.num_coarse = num_coarse_classes
        self.semantic_weight = semantic_weight
        self.coarse_filter_threshold = coarse_filter_threshold
        self.evidence_prior = evidence_prior

        if fine_to_coarse_map is not None:
            self.register_buffer(
                'fine_to_coarse',
                torch.tensor(fine_to_coarse_map, dtype=torch.long)
            )
        else:
            # Default: evenly distribute fine classes across coarse classes
            mapping = [i % num_coarse_classes for i in range(num_fine_classes)]
            self.register_buffer(
                'fine_to_coarse',
                torch.tensor(mapping, dtype=torch.long)
            )

        # Learnable temperature for evidence calibration
        self.log_temperature = nn.Parameter(torch.zeros(1))

        # Optional: text semantic embedding projection
        self.semantic_projector = nn.Sequential(
            nn.Linear(num_fine_classes, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def dirichlet_evidence(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert logits to Dirichlet distribution parameters for evidence-based uncertainty.

        Args:
            logits: (B, C) raw logits

        Returns:
            alpha: (B, C) Dirichlet concentration parameters
            uncertainty: (B,) overall uncertainty (inversely proportional to total evidence)
        """
        # Evidence = softplus(logits) to ensure positivity
        evidence = F.softplus(logits)
        alpha = evidence + self.evidence_prior

        # Dirichlet strength (total evidence)
        S = alpha.sum(dim=-1, keepdim=True)

        # Uncertainty = C / S (maximum when evidence is minimal)
        uncertainty = self.num_fine / S.squeeze(-1)

        return alpha, uncertainty

    def coarse_consistency_filter(
        self,
        query_coarse_probs: torch.Tensor,
        neighbor_fine_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Filter KNN neighbors based on coarse-level consistency.

        Args:
            query_coarse_probs: (B, C_coarse) coarse prediction of query samples
            neighbor_fine_labels: (B, K) fine-grained labels of KNN neighbors

        Returns:
            filter_mask: (B, K) binary mask, 1 = keep this neighbor
        """
        B, K = neighbor_fine_labels.shape

        # Map neighbor fine labels to coarse labels
        neighbor_coarse = self.fine_to_coarse[neighbor_fine_labels]  # (B, K)

        # Get predicted coarse class of query
        query_coarse_pred = query_coarse_probs.argmax(dim=-1)  # (B,)
        query_coarse_conf = query_coarse_probs.max(dim=-1)[0]  # (B,)

        # Check if neighbor's coarse class matches query's predicted coarse class
        coarse_match = (neighbor_coarse == query_coarse_pred.unsqueeze(-1))  # (B, K)

        # Only enforce filter when query has sufficient coarse confidence
        confident_query = (query_coarse_conf > self.coarse_filter_threshold).unsqueeze(-1)  # (B, 1)
        filter_mask = torch.where(confident_query, coarse_match, torch.ones_like(coarse_match))

        return filter_mask.float()

    def hybrid_distance(
        self,
        visual_features: torch.Tensor,
        bank_features: torch.Tensor,
        model_fine_probs: torch.Tensor,
        bank_fine_probs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute hybrid visual-semantic distance for KNN search.
        D_hybrid = D_visual + lambda * D_semantic

        Args:
            visual_features: (B, D) query visual features
            bank_features: (N, D) bank visual features
            model_fine_probs: (B, C_fine) query model predictions
            bank_fine_probs: (N, C_fine) bank model predictions (optional)

        Returns:
            distances: (B, N) hybrid distance matrix
        """
        # Visual distance (cosine distance)
        vis_q = F.normalize(visual_features, dim=-1)
        vis_b = F.normalize(bank_features, dim=-1)
        visual_sim = torch.mm(vis_q, vis_b.t())  # (B, N)
        visual_dist = 1 - visual_sim

        if bank_fine_probs is not None and self.semantic_weight > 0:
            # Semantic distance via projected probability embeddings
            sem_q = self.semantic_projector(model_fine_probs)  # (B, 64)
            sem_b = self.semantic_projector(bank_fine_probs)  # (N, 64)
            sem_q = F.normalize(sem_q, dim=-1)
            sem_b = F.normalize(sem_b, dim=-1)
            semantic_sim = torch.mm(sem_q, sem_b.t())  # (B, N)
            semantic_dist = 1 - semantic_sim

            hybrid_dist = visual_dist + self.semantic_weight * semantic_dist
        else:
            hybrid_dist = visual_dist

        return hybrid_dist

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        knn_fine_probs: torch.Tensor,
        knn_neighbor_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform hierarchical evidence fusion.

        Args:
            model_outputs: dict from DualHeadWideResNet with keys:
                'features', 'coarse_logits', 'fine_logits', 'gate_alpha'
            knn_fine_probs: (B, C_fine) KNN-derived fine-grained pseudo-labels
            knn_neighbor_labels: (B, K) fine labels of K nearest neighbors (for filtering)

        Returns:
            Dict with fused predictions and diagnostics
        """
        fine_logits = model_outputs['fine_logits']
        coarse_logits = model_outputs['coarse_logits']
        gate_alpha = model_outputs['gate_alpha']  # (B, 1)

        # Temperature-scaled probabilities
        temp = torch.exp(self.log_temperature)
        fine_probs = F.softmax(fine_logits / temp, dim=-1)
        coarse_probs = F.softmax(coarse_logits / temp, dim=-1)

        # Dirichlet evidence for uncertainty
        fine_alpha, fine_uncertainty = self.dirichlet_evidence(fine_logits)
        coarse_alpha, coarse_uncertainty = self.dirichlet_evidence(coarse_logits)

        # Coarse-filtered KNN fusion
        if knn_neighbor_labels is not None:
            coarse_filter = self.coarse_consistency_filter(
                coarse_probs, knn_neighbor_labels
            )
            # Weight KNN probs by coarse filter (masked neighbors get zero weight)
            filtered_knn = knn_fine_probs * coarse_filter.mean(dim=-1, keepdim=True)
            # Re-normalize
            filtered_knn = filtered_knn / (filtered_knn.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            filtered_knn = knn_fine_probs

        # Adaptive gated fusion
        # gate_alpha: (B, 1) - learned weight between model and KNN
        # Also modulate by fine-grained uncertainty
        uncertainty_gate = 1.0 / (1.0 + fine_uncertainty.unsqueeze(-1))  # Higher certainty -> trust model more
        effective_alpha = gate_alpha * uncertainty_gate

        fused_fine = effective_alpha * fine_probs + (1 - effective_alpha) * filtered_knn
        fused_fine = fused_fine / (fused_fine.sum(dim=-1, keepdim=True) + 1e-8)

        return {
            'fused_fine_probs': fused_fine,
            'fine_probs': fine_probs,
            'coarse_probs': coarse_probs,
            'fine_uncertainty': fine_uncertainty,
            'coarse_uncertainty': coarse_uncertainty,
            'gate_alpha': gate_alpha.squeeze(-1),
            'effective_alpha': effective_alpha.squeeze(-1),
            'filtered_knn': filtered_knn,
            'temperature': temp,
        }


class HierarchicalLoss(nn.Module):
    """
    Combined loss function for hierarchical evidence fusion.
    L = L_fine + beta * L_coarse + gamma * L_consistency + delta * L_evidence_reg
    """

    def __init__(
        self,
        beta_coarse: float = 0.5,
        gamma_consistency: float = 0.1,
        delta_evidence_reg: float = 0.01,
        num_fine_classes: int = 100,
        fine_to_coarse_map: Optional[List[int]] = None
    ):
        super().__init__()
        self.beta = beta_coarse
        self.gamma = gamma_consistency
        self.delta = delta_evidence_reg
        self.num_fine = num_fine_classes

        if fine_to_coarse_map is not None:
            self.register_buffer(
                'fine_to_coarse',
                torch.tensor(fine_to_coarse_map, dtype=torch.long)
            )

    def forward(
        self,
        fine_logits: torch.Tensor,
        coarse_logits: torch.Tensor,
        fine_labels: torch.Tensor,
        coarse_labels: torch.Tensor,
        fine_alpha: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute hierarchical loss.

        Args:
            fine_logits: (B, C_fine) fine-grained logits
            coarse_logits: (B, C_coarse) coarse-grained logits
            fine_labels: (B,) ground truth fine labels
            coarse_labels: (B,) ground truth coarse labels
            fine_alpha: (B, C_fine) Dirichlet alpha params (for evidence regularization)
        """
        # Standard cross-entropy for both levels
        loss_fine = F.cross_entropy(fine_logits, fine_labels)
        loss_coarse = F.cross_entropy(coarse_logits, coarse_labels)

        # Consistency: fine predictions should be compatible with coarse predictions
        fine_probs = F.softmax(fine_logits, dim=-1)
        # Aggregate fine probs to coarse level
        coarse_from_fine = torch.zeros(
            fine_logits.size(0), coarse_logits.size(1),
            device=fine_logits.device
        )
        for c in range(self.num_fine):
            coarse_idx = self.fine_to_coarse[c].item()
            coarse_from_fine[:, coarse_idx] += fine_probs[:, c]

        coarse_probs = F.softmax(coarse_logits, dim=-1)
        loss_consistency = F.kl_div(
            coarse_from_fine.log().clamp(min=-100),
            coarse_probs,
            reduction='batchmean'
        )

        # Evidence regularization (penalize excessive evidence on wrong classes)
        loss_evidence = torch.tensor(0.0, device=fine_logits.device)
        if fine_alpha is not None:
            one_hot = F.one_hot(fine_labels, self.num_fine).float()
            wrong_evidence = fine_alpha * (1 - one_hot)
            loss_evidence = wrong_evidence.sum(dim=-1).mean()

        total_loss = (
            loss_fine
            + self.beta * loss_coarse
            + self.gamma * loss_consistency
            + self.delta * loss_evidence
        )

        return {
            'loss_total': total_loss,
            'loss_fine': loss_fine,
            'loss_coarse': loss_coarse,
            'loss_consistency': loss_consistency,
            'loss_evidence': loss_evidence,
        }


class Branch2Trainer:
    """
    Training pipeline for Branch 2: Hierarchical Evidence Fusion.
    """

    def __init__(
        self,
        model: nn.Module,  # DualHeadWideResNet
        fusion_module: HierarchicalEvidenceFusion,
        loss_fn: HierarchicalLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        feature_bank_size: int = 50000,
        feature_dim: int = 128,
        knn_k: int = 7,
        knn_temperature: float = 0.1,
        num_fine_classes: int = 100,
        num_coarse_classes: int = 20,
        fine_to_coarse_map: Optional[List[int]] = None,
        lambda_unsup: float = 1.0,
        device: str = 'cuda'
    ):
        self.model = model
        self.fusion = fusion_module
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        self.num_fine = num_fine_classes
        self.num_coarse = num_coarse_classes
        self.fine_to_coarse_map = fine_to_coarse_map
        self.lambda_unsup = lambda_unsup
        self.device = device

        # Feature bank
        self.feature_bank = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.fine_label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.coarse_label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.bank_ptr = 0
        self.bank_filled = False

    @torch.no_grad()
    def update_bank(self, features: torch.Tensor, fine_labels: torch.Tensor,
                    coarse_labels: torch.Tensor):
        bs = features.size(0)
        bank_size = self.feature_bank.size(0)
        end = self.bank_ptr + bs

        if end > bank_size:
            overflow = end - bank_size
            self.feature_bank[self.bank_ptr:] = features[:bs - overflow]
            self.fine_label_bank[self.bank_ptr:] = fine_labels[:bs - overflow]
            self.coarse_label_bank[self.bank_ptr:] = coarse_labels[:bs - overflow]
            self.feature_bank[:overflow] = features[bs - overflow:]
            self.fine_label_bank[:overflow] = fine_labels[bs - overflow:]
            self.coarse_label_bank[:overflow] = coarse_labels[bs - overflow:]
            self.bank_filled = True
        else:
            self.feature_bank[self.bank_ptr:end] = features
            self.fine_label_bank[self.bank_ptr:end] = fine_labels
            self.coarse_label_bank[self.bank_ptr:end] = coarse_labels

        self.bank_ptr = (self.bank_ptr + bs) % bank_size

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        coarse_labels: torch.Tensor,
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, float]:
        self.model.train()
        self.fusion.train()

        img_l = labeled_batch['img'].to(self.device)
        fine_labels = labeled_batch['label'].to(self.device)
        coarse_labels = coarse_labels.to(self.device)

        # Forward through dual-head model
        outputs = self.model(img_l)
        features = outputs['features']

        # Hierarchical supervised loss
        fine_alpha, _ = self.fusion.dirichlet_evidence(outputs['fine_logits'])
        loss_dict = self.loss_fn(
            outputs['fine_logits'], outputs['coarse_logits'],
            fine_labels, coarse_labels, fine_alpha
        )

        # Update feature bank
        self.update_bank(features.detach(), fine_labels, coarse_labels)

        # Unsupervised fusion loss
        loss_unsup = torch.tensor(0.0, device=self.device)
        if unlabeled_batch is not None and self.bank_ptr > self.knn_k:
            img_uw = unlabeled_batch['img_weak'].to(self.device)
            img_us = unlabeled_batch['img_strong'].to(self.device)

            with torch.no_grad():
                outputs_uw = self.model(img_uw)
                feats_uw = outputs_uw['features']

                bank_feats = self.feature_bank[:self.bank_ptr] if not self.bank_filled else self.feature_bank
                bank_labels = self.fine_label_bank[:self.bank_ptr] if not self.bank_filled else self.fine_label_bank

                knn_probs, _, knn_idx = knn_search(
                    feats_uw, bank_feats, bank_labels,
                    k=self.knn_k, temperature=self.knn_temperature,
                    num_classes=self.num_fine
                )

                # Get neighbor fine labels for coarse filtering
                neighbor_labels = bank_labels[knn_idx]  # (B, K)

                fusion_result = self.fusion(outputs_uw, knn_probs, neighbor_labels)
                fused_targets = fusion_result['fused_fine_probs']

            outputs_us = self.model(img_us)
            log_probs = F.log_softmax(outputs_us['fine_logits'], dim=-1)
            loss_unsup = -(fused_targets * log_probs).sum(dim=-1).mean()

        total_loss = loss_dict['loss_total'] + self.lambda_unsup * loss_unsup

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        if self.scheduler:
            self.scheduler.step()

        results = {k: v.item() for k, v in loss_dict.items()}
        results['loss_unsupervised'] = loss_unsup.item()
        results['loss_total_combined'] = total_loss.item()

        return results
