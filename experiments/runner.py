"""
Unified experiment runner for all branches.
Handles initialization, training loops, evaluation, and logging.
"""

import os
import sys
import yaml
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Optional, Any
from datetime import datetime

# Project imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.backbone import WideResNet, DualHeadWideResNet, MutualLearningPair, EMAModel
from data.datasets import create_ssl_split, SSLDataset, CIFAR100_COARSE_LABELS
from utils.metrics import MetricsTracker, FusionDiagnostics
from utils.entropy import knn_search

from branches.branch1_entropy_masking import EntropyDynamicFusion, Branch1Trainer
from branches.branch2_hierarchical_fusion import (
    HierarchicalEvidenceFusion, HierarchicalLoss, Branch2Trainer
)
from branches.branch3_pals_smoothing import (
    PALSFusion, ConsistencyRegularizer, Branch3Trainer
)
from branches.branch4_adaptive_graph import (
    AdaptiveKNN, DynamicAdjacencyMatrix, Branch4Trainer
)
from branches.branch5_negative_mutual import (
    PseudoNegativeLearning, UncertaintyVarianceCorrection, Branch5Trainer
)


class ExperimentRunner:
    """
    Unified experiment runner supporting all 5 branches and baseline.
    """

    BRANCH_NAMES = {
        0: 'Baseline (Static Fusion)',
        1: 'Entropy-Based Dynamic Masking',
        2: 'Hierarchical Evidence Fusion',
        3: 'PALS Smoothing',
        4: 'Adaptive Graph Learning',
        5: 'Pseudo-Negative Mutual Learning',
    }

    def __init__(
        self,
        branch_id: int,
        dataset_name: str,
        config_path: Optional[str] = None,
        device: str = 'auto',
        output_dir: str = './results',
        seed: int = 42
    ):
        self.branch_id = branch_id
        self.dataset_name = dataset_name
        self.output_dir = output_dir
        self.seed = seed

        # Device setup
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        # Load config
        self.config = self._load_config(config_path)

        # Set random seeds
        self._set_seeds(seed)

        # Create output directory
        self.run_dir = os.path.join(
            output_dir,
            f'branch{branch_id}_{dataset_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        )
        os.makedirs(self.run_dir, exist_ok=True)

        # Initialize components
        self.data_info = None
        self.model = None
        self.trainer = None
        self.metrics = None

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file or use defaults."""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                all_config = yaml.safe_load(f)
            # Get dataset-specific config
            if self.dataset_name in all_config:
                return all_config[self.dataset_name]
            return all_config
        return self._default_config()

    def _default_config(self) -> Dict:
        """Generate default configuration."""
        num_classes = {'cifar10': 10, 'cifar100': 100, 'cub200': 200}.get(
            self.dataset_name, 10
        )
        return {
            'dataset': {
                'name': self.dataset_name,
                'num_classes': num_classes,
                'num_labeled': 250 if num_classes <= 10 else 2500,
                'data_root': './data',
            },
            'model': {
                'depth': 28,
                'widen_factor': 2,
                'dropout_rate': 0.0,
            },
            'training': {
                'epochs': 200,
                'batch_size': 64,
                'lr': 0.03,
                'weight_decay': 0.0005,
                'lambda_unsup': 1.0,
            },
        }

    def _set_seeds(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def setup(self):
        """Initialize all components for the experiment."""
        cfg = self.config
        ds_cfg = cfg.get('dataset', {})
        model_cfg = cfg.get('model', {})
        train_cfg = cfg.get('training', {})

        num_classes = ds_cfg.get('num_classes', 10)
        num_labeled = ds_cfg.get('num_labeled', 250)

        # Create data splits
        print(f"[Setup] Creating {self.dataset_name} SSL split with {num_labeled} labels...")
        self.data_info = create_ssl_split(
            self.dataset_name, num_labeled,
            data_root=ds_cfg.get('data_root', './data'),
            seed=self.seed
        )

        # Setup model and trainer based on branch
        feat_dim = 64 * model_cfg.get('widen_factor', 2)

        if self.branch_id == 2:
            self._setup_branch2(cfg, feat_dim)
        elif self.branch_id == 5:
            self._setup_branch5(cfg, feat_dim)
        else:
            # Branches 0, 1, 3, 4 use standard WideResNet
            self.model = WideResNet(
                depth=model_cfg.get('depth', 28),
                widen_factor=model_cfg.get('widen_factor', 2),
                num_classes=num_classes,
                dropout_rate=model_cfg.get('dropout_rate', 0.0)
            ).to(self.device)

            optimizer = optim.SGD(
                self.model.parameters(),
                lr=train_cfg.get('lr', 0.03),
                momentum=0.9,
                weight_decay=train_cfg.get('weight_decay', 0.0005),
                nesterov=True
            )

            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=train_cfg.get('epochs', 200)
            )

            if self.branch_id == 0:
                self._setup_baseline(optimizer, scheduler, cfg, feat_dim)
            elif self.branch_id == 1:
                self._setup_branch1(optimizer, scheduler, cfg, feat_dim)
            elif self.branch_id == 3:
                self._setup_branch3(optimizer, scheduler, cfg, feat_dim)
            elif self.branch_id == 4:
                self._setup_branch4(optimizer, scheduler, cfg, feat_dim)

        self.metrics = MetricsTracker(num_classes)
        self.diagnostics = FusionDiagnostics()

        print(f"[Setup] Branch {self.branch_id}: {self.BRANCH_NAMES[self.branch_id]}")
        print(f"[Setup] Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"[Setup] Device: {self.device}")

    def _setup_baseline(self, optimizer, scheduler, cfg, feat_dim):
        """Setup baseline with static fusion."""
        train_cfg = cfg.get('training', {})
        num_classes = cfg.get('dataset', {}).get('num_classes', 10)
        knn_cfg = cfg.get('knn', {})

        # Baseline uses simple fixed-weight fusion
        self.static_alpha = 0.5  # Fixed fusion weight

        self.trainer = Branch1Trainer(
            model=self.model,
            fusion_module=EntropyDynamicFusion(
                num_classes=num_classes,
                gamma=0.0,  # Zero gamma = equal weighting
                enable_masking=False,
            ),
            optimizer=optimizer,
            scheduler=scheduler,
            feature_bank_size=knn_cfg.get('feature_bank_size', 50000),
            feature_dim=feat_dim,
            knn_k=knn_cfg.get('k', 7),
            knn_temperature=knn_cfg.get('temperature', 0.1),
            num_classes=num_classes,
            lambda_unsup=train_cfg.get('lambda_unsup', 1.0),
            device=self.device
        )

    def _setup_branch1(self, optimizer, scheduler, cfg, feat_dim):
        fusion_cfg = cfg.get('fusion', {})
        train_cfg = cfg.get('training', {})
        knn_cfg = cfg.get('knn', {})
        num_classes = cfg.get('dataset', {}).get('num_classes', 10)

        fusion_module = EntropyDynamicFusion(
            num_classes=num_classes,
            gamma=fusion_cfg.get('gamma', 2.0),
            weight_mode=fusion_cfg.get('weight_mode', 'exponential'),
            ema_momentum=fusion_cfg.get('ema_momentum', 0.99),
            mask_quantile=fusion_cfg.get('mask_quantile', 0.75),
            enable_masking=fusion_cfg.get('enable_masking', True),
            temperature=fusion_cfg.get('temperature', 1.0),
        ).to(self.device)

        self.trainer = Branch1Trainer(
            model=self.model,
            fusion_module=fusion_module,
            optimizer=optimizer,
            scheduler=scheduler,
            feature_bank_size=knn_cfg.get('feature_bank_size', 50000),
            feature_dim=feat_dim,
            knn_k=knn_cfg.get('k', 7),
            knn_temperature=knn_cfg.get('temperature', 0.1),
            num_classes=num_classes,
            lambda_unsup=train_cfg.get('lambda_unsup', 1.0),
            device=self.device
        )

    def _setup_branch2(self, cfg, feat_dim):
        ds_cfg = cfg.get('dataset', {})
        fusion_cfg = cfg.get('fusion', {})
        loss_cfg = cfg.get('loss', {})
        train_cfg = cfg.get('training', {})
        knn_cfg = cfg.get('knn', {})

        num_fine = ds_cfg.get('num_fine_classes', 100)
        num_coarse = ds_cfg.get('num_coarse_classes', 20)
        model_cfg = cfg.get('model', {})

        self.model = DualHeadWideResNet(
            depth=model_cfg.get('depth', 28),
            widen_factor=model_cfg.get('widen_factor', 2),
            num_coarse_classes=num_coarse,
            num_fine_classes=num_fine,
            dropout_rate=model_cfg.get('dropout_rate', 0.0)
        ).to(self.device)

        fusion_module = HierarchicalEvidenceFusion(
            num_fine_classes=num_fine,
            num_coarse_classes=num_coarse,
            fine_to_coarse_map=CIFAR100_COARSE_LABELS,
            semantic_weight=fusion_cfg.get('semantic_weight', 0.3),
            coarse_filter_threshold=fusion_cfg.get('coarse_filter_threshold', 0.5),
            evidence_prior=fusion_cfg.get('evidence_prior', 1.0),
        ).to(self.device)

        loss_fn = HierarchicalLoss(
            beta_coarse=loss_cfg.get('beta_coarse', 0.5),
            gamma_consistency=loss_cfg.get('gamma_consistency', 0.1),
            delta_evidence_reg=loss_cfg.get('delta_evidence_reg', 0.01),
            num_fine_classes=num_fine,
            fine_to_coarse_map=CIFAR100_COARSE_LABELS,
        ).to(self.device)

        optimizer = optim.SGD(
            list(self.model.parameters()) + list(fusion_module.parameters()),
            lr=train_cfg.get('lr', 0.03),
            momentum=0.9,
            weight_decay=train_cfg.get('weight_decay', 0.001),
            nesterov=True
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg.get('epochs', 300)
        )

        self.trainer = Branch2Trainer(
            model=self.model,
            fusion_module=fusion_module,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            feature_bank_size=knn_cfg.get('feature_bank_size', 50000),
            feature_dim=feat_dim,
            knn_k=knn_cfg.get('k', 7),
            knn_temperature=knn_cfg.get('temperature', 0.1),
            num_fine_classes=num_fine,
            num_coarse_classes=num_coarse,
            fine_to_coarse_map=CIFAR100_COARSE_LABELS,
            lambda_unsup=train_cfg.get('lambda_unsup', 0.5),
            device=self.device,
        )

    def _setup_branch3(self, optimizer, scheduler, cfg, feat_dim):
        fusion_cfg = cfg.get('fusion', {})
        train_cfg = cfg.get('training', {})
        consist_cfg = cfg.get('consistency', {})
        knn_cfg = cfg.get('knn', {})
        num_classes = cfg.get('dataset', {}).get('num_classes', 10)

        pals = PALSFusion(
            num_classes=num_classes,
            smoothing_factor=fusion_cfg.get('smoothing_factor', 0.3),
            adaptive_smoothing=fusion_cfg.get('adaptive_smoothing', True),
            min_smoothing=fusion_cfg.get('min_smoothing', 0.05),
            max_smoothing=fusion_cfg.get('max_smoothing', 0.6),
            consistency_weight=fusion_cfg.get('consistency_weight', 1.0),
            mixup_alpha=fusion_cfg.get('mixup_alpha', 0.75),
            enable_mixup=fusion_cfg.get('enable_mixup', True),
            confidence_threshold=fusion_cfg.get('confidence_threshold', 0.0),
        ).to(self.device)

        consistency = ConsistencyRegularizer(
            consistency_type=consist_cfg.get('type', 'kl'),
            temperature=consist_cfg.get('temperature', 0.5),
        ).to(self.device)

        self.trainer = Branch3Trainer(
            model=self.model,
            pals_module=pals,
            consistency_reg=consistency,
            optimizer=optimizer,
            scheduler=scheduler,
            feature_bank_size=knn_cfg.get('feature_bank_size', 50000),
            feature_dim=feat_dim,
            knn_k=knn_cfg.get('k', 7),
            knn_temperature=knn_cfg.get('temperature', 0.1),
            num_classes=num_classes,
            lambda_unsup=train_cfg.get('lambda_unsup', 1.0),
            lambda_consistency=train_cfg.get('lambda_consistency', 0.5),
            device=self.device,
        )

    def _setup_branch4(self, optimizer, scheduler, cfg, feat_dim):
        aknn_cfg = cfg.get('adaptive_knn', {})
        graph_cfg = cfg.get('graph', {})
        train_cfg = cfg.get('training', {})
        num_classes = cfg.get('dataset', {}).get('num_classes', 10)

        adaptive_knn = AdaptiveKNN(
            k_min=aknn_cfg.get('k_min', 3),
            k_max=aknn_cfg.get('k_max', 15),
            density_percentile=aknn_cfg.get('density_percentile', 0.1),
            temperature=aknn_cfg.get('temperature', 0.1),
            num_classes=num_classes,
        ).to(self.device)

        graph_module = DynamicAdjacencyMatrix(
            num_classes=num_classes,
            feature_dim=feat_dim,
            graph_hidden_dim=graph_cfg.get('graph_hidden_dim', 64),
            pruning_threshold=graph_cfg.get('pruning_threshold', 0.1),
            ema_decay=graph_cfg.get('ema_decay', 0.99),
        ).to(self.device)

        # Include graph parameters in optimizer
        all_params = list(self.model.parameters()) + list(graph_module.parameters())
        optimizer = optim.SGD(
            all_params,
            lr=train_cfg.get('lr', 0.03),
            momentum=0.9,
            weight_decay=train_cfg.get('weight_decay', 0.0005),
            nesterov=True
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg.get('epochs', 300)
        )

        self.trainer = Branch4Trainer(
            model=self.model,
            adaptive_knn=adaptive_knn,
            graph_module=graph_module,
            optimizer=optimizer,
            scheduler=scheduler,
            feature_bank_size=50000,
            feature_dim=feat_dim,
            num_classes=num_classes,
            lambda_unsup=train_cfg.get('lambda_unsup', 0.5),
            lambda_graph_reg=train_cfg.get('lambda_graph_reg', 0.01),
            device=self.device,
        )

    def _setup_branch5(self, cfg, feat_dim):
        ds_cfg = cfg.get('dataset', {})
        neg_cfg = cfg.get('negative_learning', {})
        unc_cfg = cfg.get('uncertainty', {})
        train_cfg = cfg.get('training', {})
        model_cfg = cfg.get('model', {})
        num_classes = ds_cfg.get('num_classes', 200)

        self.model = MutualLearningPair(
            depth=model_cfg.get('depth', 28),
            widen_factor=model_cfg.get('widen_factor', 2),
            num_classes=num_classes,
            dropout_rate=unc_cfg.get('dropout_rate', 0.1),
        ).to(self.device)

        neg_module = PseudoNegativeLearning(
            num_classes=num_classes,
            top_n_negatives=neg_cfg.get('top_n_negatives', 5),
            negative_confidence_threshold=neg_cfg.get('negative_confidence_threshold', 0.01),
            negative_loss_weight=neg_cfg.get('negative_loss_weight', 1.0),
            temperature=neg_cfg.get('temperature', 1.0),
        ).to(self.device)

        unc_module = UncertaintyVarianceCorrection(
            n_mc_passes=unc_cfg.get('n_mc_passes', 10),
            variance_weight=unc_cfg.get('variance_weight', 0.1),
            uncertainty_threshold=unc_cfg.get('uncertainty_threshold', 0.5),
            dropout_rate=unc_cfg.get('dropout_rate', 0.1),
        ).to(self.device)

        optimizer_a = optim.SGD(
            self.model.model_a.parameters(),
            lr=train_cfg.get('lr', 0.03),
            momentum=0.9, weight_decay=0.0005, nesterov=True
        )
        optimizer_b = optim.SGD(
            self.model.model_b.parameters(),
            lr=train_cfg.get('lr', 0.03),
            momentum=0.9, weight_decay=0.0005, nesterov=True
        )
        scheduler_a = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_a, T_max=train_cfg.get('epochs', 300)
        )
        scheduler_b = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_b, T_max=train_cfg.get('epochs', 300)
        )

        self.trainer = Branch5Trainer(
            model_pair=self.model,
            neg_module=neg_module,
            unc_module=unc_module,
            optimizer_a=optimizer_a,
            optimizer_b=optimizer_b,
            scheduler_a=scheduler_a,
            scheduler_b=scheduler_b,
            feature_bank_size=50000,
            feature_dim=feat_dim,
            knn_k=7,
            knn_temperature=0.1,
            num_classes=num_classes,
            lambda_neg=train_cfg.get('lambda_neg', 0.5),
            lambda_unsup=train_cfg.get('lambda_unsup', 1.0),
            device=self.device,
        )

    def run(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        """
        Run the full training experiment.

        Returns:
            Dict with final metrics and training history
        """
        if self.trainer is None:
            self.setup()

        epochs = num_epochs or self.config.get('training', {}).get('epochs', 200)
        history = {
            'train_loss': [],
            'test_accuracy': [],
            'diagnostics': [],
        }

        print(f"\n{'='*60}")
        print(f"Running Branch {self.branch_id}: {self.BRANCH_NAMES[self.branch_id]}")
        print(f"Dataset: {self.dataset_name}, Epochs: {epochs}")
        print(f"{'='*60}\n")

        best_acc = 0.0

        for epoch in range(epochs):
            # Training step (simplified - would use proper dataloaders in production)
            train_results = self._train_epoch(epoch)
            history['train_loss'].append(train_results.get('loss_total', 0.0))
            history['diagnostics'].append(train_results)

            # Evaluation
            if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                test_acc = self._evaluate()
                history['test_accuracy'].append({
                    'epoch': epoch + 1,
                    'accuracy': test_acc
                })

                if test_acc > best_acc:
                    best_acc = test_acc
                    self._save_checkpoint(epoch, test_acc)

                print(f"Epoch {epoch+1}/{epochs} | "
                      f"Loss: {train_results.get('loss_total', 0):.4f} | "
                      f"Test Acc: {test_acc:.4f} | "
                      f"Best: {best_acc:.4f}")

        # Save final results
        final_results = {
            'branch_id': self.branch_id,
            'branch_name': self.BRANCH_NAMES[self.branch_id],
            'dataset': self.dataset_name,
            'best_accuracy': best_acc,
            'final_accuracy': history['test_accuracy'][-1]['accuracy'] if history['test_accuracy'] else 0.0,
            'history': history,
            'config': self.config,
        }

        results_path = os.path.join(self.run_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(final_results, f, indent=2, default=str)

        print(f"\nExperiment complete. Best accuracy: {best_acc:.4f}")
        print(f"Results saved to: {results_path}")

        return final_results

    def _train_epoch(self, epoch: int) -> Dict:
        """Run one training epoch (simplified placeholder)."""
        # In production, this would iterate over proper dataloaders
        # Here we demonstrate the structure
        batch_size = self.config.get('training', {}).get('batch_size', 64)
        num_classes = self.config.get('dataset', {}).get('num_classes', 10)

        # Simulate a training step with random data for structure verification
        dummy_labeled = {
            'img': torch.randn(batch_size, 3, 32, 32).to(self.device),
            'label': torch.randint(0, num_classes, (batch_size,)).to(self.device),
        }
        dummy_unlabeled = {
            'img_weak': torch.randn(batch_size, 3, 32, 32).to(self.device),
            'img_strong': torch.randn(batch_size, 3, 32, 32).to(self.device),
            'label': torch.randint(0, num_classes, (batch_size,)).to(self.device),
        }

        if self.branch_id == 2 and self.data_info and self.data_info.get('coarse_labels') is not None:
            coarse_labels = torch.randint(0, 20, (batch_size,))
            return self.trainer.train_step(dummy_labeled, coarse_labels, dummy_unlabeled)
        elif self.branch_id == 5:
            role = 'a_teaches_b' if epoch % 2 == 0 else 'b_teaches_a'
            return self.trainer.train_step(dummy_labeled, dummy_unlabeled, role)
        else:
            return self.trainer.train_step(dummy_labeled, dummy_unlabeled)

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Evaluate model on test set (simplified)."""
        if self.branch_id == 5:
            self.model.model_a.eval()
            self.model.model_b.eval()
        else:
            self.model.eval()

        self.metrics.reset()
        num_classes = self.config.get('dataset', {}).get('num_classes', 10)

        # Simplified evaluation
        test_data = torch.randn(256, 3, 32, 32).to(self.device)
        test_labels = torch.randint(0, num_classes, (256,)).to(self.device)

        if self.branch_id == 2:
            outputs = self.model(test_data)
            logits = outputs['fine_logits']
        elif self.branch_id == 5:
            logits = self.model.model_a(test_data)
        else:
            logits = self.model(test_data)

        preds = logits.argmax(dim=-1)
        probs = F.softmax(logits, dim=-1)
        self.metrics.update(preds, test_labels, probs)

        results = self.metrics.compute()
        return results['accuracy']

    def _save_checkpoint(self, epoch: int, accuracy: float):
        """Save model checkpoint."""
        ckpt_path = os.path.join(self.run_dir, 'best_model.pt')
        state = {
            'epoch': epoch,
            'accuracy': accuracy,
            'config': self.config,
        }
        if self.branch_id == 5:
            state['model_a'] = self.model.model_a.state_dict()
            state['model_b'] = self.model.model_b.state_dict()
        else:
            state['model'] = self.model.state_dict()
        torch.save(state, ckpt_path)
