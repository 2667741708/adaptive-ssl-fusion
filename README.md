# Adaptive SSL Fusion

Adaptive Model-Topology Fusion for Semi-Supervised Learning under Heterogeneous Data Distributions.

## Overview

This repository implements five experimental branches for adaptive fusion of model predictions and KNN pseudo-labels in semi-supervised learning, addressing the performance asymmetry between coarse-grained (CIFAR-10) and fine-grained/crowdsourced (CIFAR-100, CUB-200, Treeversity, Benthic, Plankton) datasets.

## Experimental Branches

| Branch | Name | Target Problem |
|--------|------|----------------|
| 1 | Entropy-Based Dynamic Masking | Sample-level adaptive weighting via prediction entropy |
| 2 | Hierarchical Evidence Fusion | Coarse-fine grained joint prediction with semantic constraints |
| 3 | PALS Smoothing | Pseudo-label smoothing for crowdsourced noisy data |
| 4 | Adaptive Graph Learning | Dynamic adjacency matrix with sample-wise adaptive KNN |
| 5 | Pseudo-Negative Mutual Learning | Exclusion-based learning with uncertainty correction |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run a specific branch experiment
python run_experiment.py --branch 1 --dataset cifar10 --config configs/branch1.yaml

# Run all branches comparison
python run_experiment.py --branch all --dataset cifar10
```

## Project Structure

```
adaptive-ssl-fusion/
├── configs/           # YAML configuration files per branch
├── models/            # Base model architectures
├── branches/          # Experimental branch implementations
├── data/              # Data loading and preprocessing
├── utils/             # Utilities (metrics, logging, entropy)
├── experiments/       # Experiment runners
├── scripts/           # Shell scripts for batch runs
└── run_experiment.py  # Main entry point
```
