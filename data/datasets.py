"""Data loading utilities for SSL experiments with multiple dataset support."""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as T
import numpy as np
from typing import Tuple, Dict, Optional, List
import os


# CIFAR-100 coarse-to-fine label mapping
CIFAR100_COARSE_LABELS = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13
]

CIFAR100_COARSE_NAMES = [
    'aquatic_mammals', 'fish', 'flowers', 'food_containers',
    'fruit_and_vegetables', 'household_electrical_devices',
    'household_furniture', 'insects', 'large_carnivores',
    'large_man-made_outdoor_things', 'large_natural_outdoor_scenes',
    'large_omnivores_and_herbivores', 'medium_mammals',
    'non-insect_invertebrates', 'people', 'reptiles',
    'small_mammals', 'trees', 'vehicles_1', 'vehicles_2'
]


def get_transforms(dataset_name: str, is_train: bool = True,
                   strong_aug: bool = False) -> T.Compose:
    """
    Get dataset-specific transforms.

    Args:
        dataset_name: name of dataset
        is_train: whether training or evaluation
        strong_aug: whether to apply strong augmentation (for consistency regularization)
    """
    if dataset_name in ['cifar10', 'cifar100']:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2471, 0.2435, 0.2616)
        size = 32
    elif dataset_name == 'cub200':
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        size = 224
    else:
        # Default for crowdsourced datasets
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        size = 224

    if is_train:
        if strong_aug:
            transform = T.Compose([
                T.RandomResizedCrop(size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.5),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            if size == 32:
                transform = T.Compose([
                    T.RandomCrop(size, padding=4),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(mean, std),
                ])
            else:
                transform = T.Compose([
                    T.RandomResizedCrop(size),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(mean, std),
                ])
    else:
        if size == 32:
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            transform = T.Compose([
                T.Resize(int(size * 1.14)),
                T.CenterCrop(size),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])

    return transform


class SSLDataset(Dataset):
    """
    Wrapper dataset for semi-supervised learning.
    Manages labeled/unlabeled splits and provides dual augmentation views.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        labeled_indices: np.ndarray,
        unlabeled_indices: np.ndarray,
        weak_transform: T.Compose,
        strong_transform: T.Compose,
        is_labeled: bool = True
    ):
        self.base_dataset = base_dataset
        self.indices = labeled_indices if is_labeled else unlabeled_indices
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        self.is_labeled = is_labeled

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, label = self.base_dataset[real_idx]

        # For unlabeled data, return both weak and strong augmented views
        if not self.is_labeled:
            img_weak = self.weak_transform(img) if not isinstance(img, torch.Tensor) else img
            img_strong = self.strong_transform(img) if not isinstance(img, torch.Tensor) else img
            return {
                'idx': real_idx,
                'img_weak': img_weak,
                'img_strong': img_strong,
                'label': label  # Available for evaluation only
            }
        else:
            img_aug = self.weak_transform(img) if not isinstance(img, torch.Tensor) else img
            return {
                'idx': real_idx,
                'img': img_aug,
                'label': label
            }


def create_ssl_split(
    dataset_name: str,
    num_labeled: int,
    data_root: str = './data',
    seed: int = 42
) -> Dict:
    """
    Create semi-supervised learning data splits.

    Args:
        dataset_name: 'cifar10', 'cifar100', etc.
        num_labeled: number of labeled samples
        data_root: root directory for data
        seed: random seed for reproducibility

    Returns:
        Dict with dataset info, transforms, indices, etc.
    """
    np.random.seed(seed)

    if dataset_name == 'cifar10':
        num_classes = 10
        raw_train = torchvision.datasets.CIFAR10(
            root=data_root, train=True, download=True, transform=None
        )
        raw_test = torchvision.datasets.CIFAR10(
            root=data_root, train=False, download=True, transform=None
        )
        targets = np.array(raw_train.targets)

    elif dataset_name == 'cifar100':
        num_classes = 100
        raw_train = torchvision.datasets.CIFAR100(
            root=data_root, train=True, download=True, transform=None
        )
        raw_test = torchvision.datasets.CIFAR100(
            root=data_root, train=False, download=True, transform=None
        )
        targets = np.array(raw_train.targets)

    else:
        raise ValueError(f"Dataset {dataset_name} not yet supported. "
                         f"Supported: cifar10, cifar100")

    # Stratified sampling for labeled set
    labeled_indices = []
    per_class = num_labeled // num_classes

    for c in range(num_classes):
        class_indices = np.where(targets == c)[0]
        selected = np.random.choice(class_indices, size=per_class, replace=False)
        labeled_indices.extend(selected)

    labeled_indices = np.array(labeled_indices)
    all_indices = np.arange(len(targets))
    unlabeled_indices = np.setdiff1d(all_indices, labeled_indices)

    # Get transforms
    weak_transform = get_transforms(dataset_name, is_train=True, strong_aug=False)
    strong_transform = get_transforms(dataset_name, is_train=True, strong_aug=True)
    test_transform = get_transforms(dataset_name, is_train=False)

    # Coarse labels for CIFAR-100 (used in Branch 2)
    coarse_labels = None
    if dataset_name == 'cifar100':
        coarse_labels = np.array([CIFAR100_COARSE_LABELS[t] for t in targets])

    return {
        'dataset_name': dataset_name,
        'num_classes': num_classes,
        'raw_train': raw_train,
        'raw_test': raw_test,
        'targets': targets,
        'labeled_indices': labeled_indices,
        'unlabeled_indices': unlabeled_indices,
        'weak_transform': weak_transform,
        'strong_transform': strong_transform,
        'test_transform': test_transform,
        'coarse_labels': coarse_labels,
        'num_coarse_classes': 20 if dataset_name == 'cifar100' else None,
    }
