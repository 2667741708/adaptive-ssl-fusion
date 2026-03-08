"""Base neural network architectures for SSL experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict


class BasicBlock(nn.Module):
    """Basic residual block for WideResNet."""
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1,
                 dropout_rate: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.dropout(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out


class WideResNet(nn.Module):
    """
    Wide Residual Network (WRN-28-2 by default).
    Standard backbone for semi-supervised learning benchmarks.
    """

    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 2,
        num_classes: int = 10,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        assert (depth - 4) % 6 == 0, "Depth must satisfy (depth-4)%6==0"
        n = (depth - 4) // 6
        k = widen_factor

        nStages = [16, 16 * k, 32 * k, 64 * k]

        self.conv1 = nn.Conv2d(3, nStages[0], 3, padding=1, bias=False)

        self.layer1 = self._make_layer(BasicBlock, nStages[0], nStages[1], n, 1, dropout_rate)
        self.layer2 = self._make_layer(BasicBlock, nStages[1], nStages[2], n, 2, dropout_rate)
        self.layer3 = self._make_layer(BasicBlock, nStages[2], nStages[3], n, 2, dropout_rate)

        self.bn = nn.BatchNorm2d(nStages[3])
        self.feat_dim = nStages[3]

        self.classifier = nn.Linear(nStages[3], num_classes)

        self._initialize_weights()

    def _make_layer(self, block, in_planes, planes, num_blocks, stride, dropout_rate):
        layers = [block(in_planes, planes, stride, dropout_rate)]
        for _ in range(1, num_blocks):
            layers.append(block(planes, planes, 1, dropout_rate))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature vectors before classification head."""
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn(out))
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits."""
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning both logits and features."""
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits, features


class DualHeadWideResNet(nn.Module):
    """
    WideResNet with dual classification heads for hierarchical prediction.
    Used in Branch 2 (Hierarchical Evidence Fusion).
    Produces both coarse-grained and fine-grained predictions.
    """

    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 2,
        num_coarse_classes: int = 20,
        num_fine_classes: int = 100,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        self.backbone = WideResNet(depth, widen_factor, num_fine_classes, dropout_rate)
        feat_dim = self.backbone.feat_dim

        # Replace default classifier with fine-grained head
        self.fine_head = nn.Linear(feat_dim, num_fine_classes)
        # Add coarse-grained head
        self.coarse_head = nn.Linear(feat_dim, num_coarse_classes)

        # Learnable gating parameter for coarse-fine fusion
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Remove the default classifier from backbone
        self.backbone.classifier = nn.Identity()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass with hierarchical outputs.

        Returns:
            Dict with keys: 'features', 'coarse_logits', 'fine_logits', 'gate_alpha'
        """
        features = self.backbone.extract_features(x)
        coarse_logits = self.coarse_head(features)
        fine_logits = self.fine_head(features)
        alpha = self.gate(features)  # (B, 1) gating weight

        return {
            'features': features,
            'coarse_logits': coarse_logits,
            'fine_logits': fine_logits,
            'gate_alpha': alpha
        }


class MutualLearningPair(nn.Module):
    """
    Dual-model architecture for pseudo-negative mutual learning (Branch 5).
    Maintains two structurally identical but parameter-independent sub-models.
    """

    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 2,
        num_classes: int = 200,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        self.model_a = WideResNet(depth, widen_factor, num_classes, dropout_rate)
        self.model_b = WideResNet(depth, widen_factor, num_classes, dropout_rate)
        self.num_classes = num_classes

    def forward_a(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model_a.forward_with_features(x)

    def forward_b(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model_b.forward_with_features(x)

    def generate_pseudo_negatives(
        self,
        logits: torch.Tensor,
        top_n: int = 5,
        confidence_threshold: float = 0.9
    ) -> torch.Tensor:
        """
        Generate pseudo-negative labels from one model's predictions.
        Identifies classes the model is highly confident the sample does NOT belong to.

        Args:
            logits: (B, C) raw logits from one sub-model
            top_n: number of negative classes to select
            confidence_threshold: minimum confidence for negative assertion

        Returns:
            neg_mask: (B, C) binary mask where 1 = confident negative class
        """
        probs = F.softmax(logits, dim=-1)

        # Classes with very low probability are confident negatives
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=False)

        neg_mask = torch.zeros_like(probs)
        # Mark bottom-N classes as negatives if the model's max confidence is sufficient
        max_conf = probs.max(dim=-1, keepdim=True)[0]
        confident = (max_conf > confidence_threshold).float()

        for i in range(min(top_n, self.num_classes - 1)):
            neg_classes = sorted_idx[:, i]
            neg_mask.scatter_(1, neg_classes.unsqueeze(1), confident)

        return neg_mask


class EMAModel:
    """
    Exponential Moving Average model for teacher-student frameworks.
    Used in delayed fusion and momentum encoder strategies.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._init_shadow()

    def _init_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}
