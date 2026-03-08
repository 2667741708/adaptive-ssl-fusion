"""
Main entry point for running experiments.

Usage:
    python run_experiment.py --branch 1 --dataset cifar10
    python run_experiment.py --branch all --dataset cifar100
    python run_experiment.py --branch 1 2 3 --dataset cifar10 --epochs 100
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.runner import ExperimentRunner


def parse_args():
    parser = argparse.ArgumentParser(
        description='Adaptive SSL Fusion - Multi-Branch Experiment Runner'
    )
    parser.add_argument(
        '--branch', nargs='+', default=['1'],
        help='Branch ID(s) to run (0-5, or "all")'
    )
    parser.add_argument(
        '--dataset', type=str, default='cifar10',
        choices=['cifar10', 'cifar100', 'cub200'],
        help='Dataset to use'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to config YAML file'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='Override number of training epochs'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device to use (cuda/cpu/auto)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine which branches to run
    if 'all' in args.branch:
        branch_ids = list(range(6))  # 0 through 5
    else:
        branch_ids = [int(b) for b in args.branch]

    all_results = {}

    for branch_id in branch_ids:
        # Determine config path
        config_path = args.config
        if config_path is None and branch_id > 0:
            default_config = f'configs/branch{branch_id}.yaml'
            if os.path.exists(default_config):
                config_path = default_config

        print(f"\n{'#'*70}")
        print(f"# Branch {branch_id}: {ExperimentRunner.BRANCH_NAMES[branch_id]}")
        print(f"# Dataset: {args.dataset}")
        print(f"{'#'*70}")

        runner = ExperimentRunner(
            branch_id=branch_id,
            dataset_name=args.dataset,
            config_path=config_path,
            device=args.device,
            output_dir=args.output_dir,
            seed=args.seed
        )
        runner.setup()
        results = runner.run(num_epochs=args.epochs)
        all_results[f'branch_{branch_id}'] = results

    # Save comparison results
    comparison_path = os.path.join(args.output_dir, 'comparison_results.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(comparison_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Print comparison table
    print(f"\n{'='*70}")
    print("COMPARISON RESULTS")
    print(f"{'='*70}")
    print(f"{'Branch':<45} {'Best Acc':>10} {'Final Acc':>10}")
    print(f"{'-'*70}")
    for branch_key, result in all_results.items():
        name = result['branch_name']
        best = result['best_accuracy']
        final = result['final_accuracy']
        print(f"{name:<45} {best:>10.4f} {final:>10.4f}")
    print(f"{'='*70}")
    print(f"\nDetailed results saved to: {comparison_path}")


if __name__ == '__main__':
    main()
