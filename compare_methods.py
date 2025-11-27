#!/usr/bin/env python3
"""
Compare reconstruction method results across datasets

Analyzes JSON outputs from reconstruction scripts and creates comparison tables/plots
"""

import json
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_results(results_dir: str) -> dict:
    """Load all result JSON files from a directory"""
    results_path = Path(results_dir)
    all_results = {}

    # Check for summary file
    summary_file = results_path / "all_results.json"
    if summary_file.exists():
        with open(summary_file) as f:
            return json.load(f)

    # Otherwise load individual files
    for dataset_dir in results_path.iterdir():
        if dataset_dir.is_dir():
            json_file = dataset_dir / "comparison_results.json"
            if json_file.exists():
                with open(json_file) as f:
                    all_results[dataset_dir.name] = json.load(f)

    return all_results


def create_comparison_table(results: dict, metric: str = "chamfer_distance") -> pd.DataFrame:
    """Create a comparison table for a specific metric"""
    data = []

    for dataset, methods in results.items():
        row = {"dataset": dataset}
        for method, metrics in methods.items():
            if isinstance(metrics, dict) and metrics.get("success") and metric in metrics:
                row[method] = metrics[metric]
        data.append(row)

    df = pd.DataFrame(data)
    return df


def print_summary_statistics(results: dict):
    """Print summary statistics for all methods"""
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80 + "\n")

    # Collect all method names
    all_methods = set()
    for dataset_results in results.values():
        all_methods.update(dataset_results.keys())

    all_methods = sorted(all_methods)

    # Metrics to analyze
    metrics = ["chamfer_distance", "hausdorff_distance", "volume_ratio", "area_ratio", "porosity_error", "porosity_ratio"]

    for metric in metrics:
        print(f"\n{metric.upper().replace('_', ' ')}:")
        print("-" * 80)

        metric_data = {}

        for method in all_methods:
            values = []
            for dataset_results in results.values():
                if method in dataset_results:
                    m = dataset_results[method]
                    if isinstance(m, dict) and m.get("success") and metric in m:
                        values.append(m[metric])

            if values:
                metric_data[method] = {
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "min": np.min(values),
                    "max": np.max(values),
                    "count": len(values)
                }

        # Print sorted by mean
        sorted_methods = sorted(metric_data.items(), key=lambda x: x[1]["mean"])

        for method, stats in sorted_methods:
            print(f"  {method:25s}: {stats['mean']:8.4f} ± {stats['std']:8.4f}  "
                  f"[{stats['min']:8.4f}, {stats['max']:8.4f}]  (n={stats['count']})")


def create_visualization(results: dict, output_file: str = "comparison_viz.png"):
    """Create comprehensive visualization"""
    metrics = ["chamfer_distance", "hausdorff_distance", "volume_ratio"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Get all methods
    all_methods = set()
    for dataset_results in results.values():
        all_methods.update(dataset_results.keys())
    all_methods = sorted(all_methods)

    # Plot 1-3: Box plots for each metric
    for idx, metric in enumerate(metrics):
        ax = axes[idx]

        data_for_plot = []
        labels = []

        for method in all_methods:
            values = []
            for dataset_results in results.values():
                if method in dataset_results:
                    m = dataset_results[method]
                    if isinstance(m, dict) and m.get("success") and metric in m:
                        values.append(m[metric])

            if values:
                data_for_plot.append(values)
                labels.append(method.replace("_", "\n"))

        if data_for_plot:
            bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)

            # Color boxes
            colors = plt.cm.Set3(np.linspace(0, 1, len(data_for_plot)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)

            ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
            ax.set_title(f"{metric.replace('_', ' ').title()} Across All Datasets", fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    # Plot 4: Heatmap of average chamfer distance
    ax = axes[3]

    # Create matrix: datasets x methods
    datasets = sorted(results.keys())
    matrix_data = []

    for dataset in datasets:
        row = []
        for method in all_methods:
            if method in results[dataset]:
                m = results[dataset][method]
                if isinstance(m, dict) and m.get("success") and "chamfer_distance" in m:
                    row.append(m["chamfer_distance"])
                else:
                    row.append(np.nan)
            else:
                row.append(np.nan)
        matrix_data.append(row)

    matrix = np.array(matrix_data)

    # Plot heatmap
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xticks(np.arange(len(all_methods)))
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_xticklabels([m.replace("_", "\n") for m in all_methods], fontsize=9)
    ax.set_yticklabels([d.replace("synthetic_", "S") for d in datasets], fontsize=9)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.set_title("Chamfer Distance Heatmap\n(Dataset × Method)", fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Chamfer Distance', rotation=270, labelpad=20)

    plt.tight_layout()
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_file}")


def rank_methods(results: dict):
    """Rank methods by performance"""
    print("\n" + "="*80)
    print("METHOD RANKINGS (by Chamfer Distance)")
    print("="*80 + "\n")

    # Collect rankings for each dataset
    rankings = {method: [] for method in set(
        m for dr in results.values() for m in dr.keys()
    )}

    for dataset, methods in results.items():
        # Get chamfer distances for this dataset
        method_scores = []
        for method, metrics in methods.items():
            if isinstance(metrics, dict) and metrics.get("success") and "chamfer_distance" in metrics:
                method_scores.append((method, metrics["chamfer_distance"]))

        # Sort and assign ranks
        method_scores.sort(key=lambda x: x[1])
        for rank, (method, score) in enumerate(method_scores, 1):
            rankings[method].append(rank)

    # Compute average ranks
    avg_ranks = []
    for method, ranks in rankings.items():
        if ranks:
            avg_ranks.append((method, np.mean(ranks), np.std(ranks), len(ranks)))

    avg_ranks.sort(key=lambda x: x[1])

    print(f"{'Rank':<6} {'Method':<25} {'Avg Rank':<12} {'Std Dev':<10} {'Count'}")
    print("-" * 80)
    for overall_rank, (method, avg_rank, std, count) in enumerate(avg_ranks, 1):
        print(f"{overall_rank:<6} {method:<25} {avg_rank:<12.2f} {std:<10.2f} {count}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compare reconstruction results")
    parser.add_argument("results_dir", help="Directory containing results")
    parser.add_argument("--output", default="comparison_viz.png", help="Output visualization file")
    parser.add_argument("--export-csv", help="Export comparison table to CSV")

    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.results_dir}")
    results = load_results(args.results_dir)

    if not results:
        print("No results found!")
        return

    print(f"Found {len(results)} datasets")

    # Print statistics
    print_summary_statistics(results)

    # Rank methods
    rank_methods(results)

    # Create visualization
    create_visualization(results, args.output)

    # Export CSV if requested
    if args.export_csv:
        df = create_comparison_table(results, "chamfer_distance")
        df.to_csv(args.export_csv, index=False)
        print(f"\nExported comparison table to: {args.export_csv}")


if __name__ == "__main__":
    main()
