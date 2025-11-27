#!/usr/bin/env python3
"""
Generate publication-quality figures for poster presentation

Creates clean, high-resolution figures suitable for academic posters:
- Method comparison bar charts
- Performance heatmaps
- Statistical summaries
- Visual mesh comparisons
"""

import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from typing import Dict, List, Tuple

# Set publication-quality defaults
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.linewidth'] = 0.8
plt.rcParams['lines.linewidth'] = 2


class PosterFigureGenerator:
    """Generate publication-ready figures for poster"""

    def __init__(self, results_dir: str):
        self.results_dir = Path(results_dir)
        self.results = self.load_results()
        self.colors = self.setup_colors()

    def load_results(self) -> Dict:
        """Load all results from directory"""
        # Try summary file first
        summary_file = self.results_dir / "summary.json"
        if summary_file.exists():
            with open(summary_file) as f:
                return json.load(f)

        # Load individual files
        all_results = {}
        for dataset_dir in self.results_dir.iterdir():
            if dataset_dir.is_dir():
                json_file = dataset_dir / "results.json"
                if json_file.exists():
                    with open(json_file) as f:
                        all_results[dataset_dir.name] = json.load(f)

        return all_results

    def setup_colors(self) -> Dict:
        """Setup color scheme for methods"""
        # Professional color palette
        return {
            'mc_basic': '#2E86AB',      # Blue
            'mc_smooth': '#A23B72',     # Purple
            'mc_filled': '#F18F01',     # Orange
            'voxel_direct': '#C73E1D',  # Red
            'convex_hull': '#6A994E',   # Green
            'dual_contour': '#BC4B51',  # Rose
            'multiscale': '#8B5A3C',    # Brown
            'marching_cubes': '#2E86AB',
            'poisson': '#A23B72',
            'ball_pivoting': '#F18F01',
            'voxel_based': '#C73E1D'
        }

    def get_method_display_name(self, method: str) -> str:
        """Get display name for method"""
        names = {
            'mc_basic': 'Marching Cubes\n(Basic)',
            'mc_smooth': 'Marching Cubes\n(Smoothed)',
            'mc_filled': 'Marching Cubes\n(Hole-Filled)',
            'voxel_direct': 'Voxel\nDirect',
            'convex_hull': 'Convex\nHull',
            'dual_contour': 'Dual\nContouring',
            'multiscale': 'Multiscale',
            'marching_cubes': 'Marching\nCubes',
            'poisson': 'Poisson',
            'ball_pivoting': 'Ball\nPivoting',
            'voxel_based': 'Voxel\nBased'
        }
        return names.get(method, method.replace('_', '\n').title())

    def figure_1_method_comparison(self, output_file: str = "poster_fig1_comparison.png"):
        """
        Figure 1: Main comparison bar chart
        Shows mean ± std for Chamfer distance, Volume ratio, and Porosity error
        """
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

        # Collect data
        methods = self.get_all_methods()
        chamfer_data = {m: [] for m in methods}
        volume_data = {m: [] for m in methods}
        porosity_data = {m: [] for m in methods}

        for dataset_results in self.results.values():
            for method in methods:
                if method in dataset_results:
                    m = dataset_results[method]
                    if isinstance(m, dict) and m.get("success"):
                        if "chamfer_distance" in m:
                            chamfer_data[method].append(m["chamfer_distance"])
                        if "volume_ratio" in m:
                            volume_data[method].append(m["volume_ratio"])
                        if "porosity_error" in m:
                            porosity_data[method].append(m["porosity_error"])

        # Sort methods by performance
        avg_chamfer = {m: np.mean(v) if v else float('inf')
                      for m, v in chamfer_data.items()}
        sorted_methods = sorted(methods, key=lambda m: avg_chamfer[m])

        # Plot Chamfer Distance
        x_pos = np.arange(len(sorted_methods))
        means = [np.mean(chamfer_data[m]) if chamfer_data[m] else 0
                for m in sorted_methods]
        stds = [np.std(chamfer_data[m]) if chamfer_data[m] else 0
               for m in sorted_methods]
        colors = [self.colors.get(m, '#cccccc') for m in sorted_methods]

        bars1 = ax1.bar(x_pos, means, yerr=stds, capsize=5,
                       color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        ax1.set_xlabel('Reconstruction Method', fontweight='bold')
        ax1.set_ylabel('Chamfer Distance (lower is better)', fontweight='bold')
        ax1.set_title('Reconstruction Accuracy', fontweight='bold', pad=15)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([self.get_method_display_name(m) for m in sorted_methods],
                           rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_axisbelow(True)

        # Add value labels on bars
        for i, (bar, mean, std) in enumerate(zip(bars1, means, stds)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + std,
                    f'{mean:.2f}', ha='center', va='bottom', fontsize=9)

        # Plot Volume Ratio
        means_vol = [np.mean(volume_data[m]) if volume_data[m] else 0
                    for m in sorted_methods]
        stds_vol = [np.std(volume_data[m]) if volume_data[m] else 0
                   for m in sorted_methods]

        bars2 = ax2.bar(x_pos, means_vol, yerr=stds_vol, capsize=5,
                       color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2,
                   label='Perfect Match', alpha=0.7)
        ax2.set_xlabel('Reconstruction Method', fontweight='bold')
        ax2.set_ylabel('Volume Ratio (1.0 = perfect)', fontweight='bold')
        ax2.set_title('Volume Accuracy', fontweight='bold', pad=15)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([self.get_method_display_name(m) for m in sorted_methods],
                           rotation=45, ha='right')
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.set_axisbelow(True)
        ax2.legend(loc='upper right')

        # Add value labels
        for bar, mean, std in zip(bars2, means_vol, stds_vol):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + std,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=9)

        # Plot Porosity Error
        means_por = [np.mean(porosity_data[m]) if porosity_data[m] else 0
                    for m in sorted_methods]
        stds_por = [np.std(porosity_data[m]) if porosity_data[m] else 0
                   for m in sorted_methods]

        bars3 = ax3.bar(x_pos, means_por, yerr=stds_por, capsize=5,
                       color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        ax3.set_xlabel('Reconstruction Method', fontweight='bold')
        ax3.set_ylabel('Porosity Error (lower is better)', fontweight='bold')
        ax3.set_title('Porosity Accuracy', fontweight='bold', pad=15)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels([self.get_method_display_name(m) for m in sorted_methods],
                           rotation=45, ha='right')
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        ax3.set_axisbelow(True)

        # Add value labels
        for bar, mean, std in zip(bars3, means_por, stds_por):
            height = bar.get_height()
            if height > 0:  # Only add label if there's data
                ax3.text(bar.get_x() + bar.get_width()/2., height + std,
                        f'{mean:.4f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def figure_2_performance_heatmap(self, output_file: str = "poster_fig2_heatmap.png"):
        """
        Figure 2: Performance heatmap across all datasets
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        methods = self.get_all_methods()
        datasets = sorted(self.results.keys())

        # Create matrices for Chamfer and Volume Ratio
        chamfer_matrix = []
        volume_matrix = []

        for dataset in datasets:
            chamfer_row = []
            volume_row = []
            for method in methods:
                if method in self.results[dataset]:
                    m = self.results[dataset][method]
                    if isinstance(m, dict) and m.get("success"):
                        chamfer_row.append(m.get("chamfer_distance", np.nan))
                        volume_row.append(abs(m.get("volume_ratio", np.nan) - 1.0))
                    else:
                        chamfer_row.append(np.nan)
                        volume_row.append(np.nan)
                else:
                    chamfer_row.append(np.nan)
                    volume_row.append(np.nan)
            chamfer_matrix.append(chamfer_row)
            volume_matrix.append(volume_row)

        chamfer_matrix = np.array(chamfer_matrix)
        volume_matrix = np.array(volume_matrix)

        # Plot Chamfer Distance heatmap
        im1 = axes[0].imshow(chamfer_matrix, cmap='RdYlGn_r', aspect='auto')
        axes[0].set_xticks(np.arange(len(methods)))
        axes[0].set_yticks(np.arange(len(datasets)))
        axes[0].set_xticklabels([self.get_method_display_name(m) for m in methods],
                               rotation=45, ha='right')
        axes[0].set_yticklabels([d.replace('synthetic_', 'Dataset ') for d in datasets])
        axes[0].set_title('Chamfer Distance by Dataset', fontweight='bold', pad=15)
        axes[0].set_xlabel('Method', fontweight='bold')
        axes[0].set_ylabel('Dataset', fontweight='bold')

        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        cbar1.set_label('Chamfer Distance', rotation=270, labelpad=20, fontweight='bold')

        # Add text annotations
        for i in range(len(datasets)):
            for j in range(len(methods)):
                val = chamfer_matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val > np.nanmedian(chamfer_matrix) else 'black'
                    axes[0].text(j, i, f'{val:.1f}', ha='center', va='center',
                               color=color, fontsize=8, fontweight='bold')

        # Plot Volume Error heatmap
        im2 = axes[1].imshow(volume_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=0.3)
        axes[1].set_xticks(np.arange(len(methods)))
        axes[1].set_yticks(np.arange(len(datasets)))
        axes[1].set_xticklabels([self.get_method_display_name(m) for m in methods],
                               rotation=45, ha='right')
        axes[1].set_yticklabels([d.replace('synthetic_', 'Dataset ') for d in datasets])
        axes[1].set_title('Volume Error by Dataset', fontweight='bold', pad=15)
        axes[1].set_xlabel('Method', fontweight='bold')
        axes[1].set_ylabel('Dataset', fontweight='bold')

        # Add colorbar
        cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        cbar2.set_label('|Volume Ratio - 1.0|', rotation=270, labelpad=20, fontweight='bold')

        # Add text annotations
        for i in range(len(datasets)):
            for j in range(len(methods)):
                val = volume_matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val > np.nanmedian(volume_matrix) else 'black'
                    axes[1].text(j, i, f'{val:.2f}', ha='center', va='center',
                               color=color, fontsize=8, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def figure_3_boxplot_distribution(self, output_file: str = "poster_fig3_distribution.png"):
        """
        Figure 3: Box plots showing distribution of metrics including porosity
        """
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

        methods = self.get_all_methods()
        metrics = [
            ('chamfer_distance', 'Chamfer Distance', 'lower'),
            ('hausdorff_distance', 'Hausdorff Distance', 'lower'),
            ('volume_ratio', 'Volume Ratio', 'closer to 1.0'),
            ('area_ratio', 'Surface Area Ratio', 'closer to 1.0'),
            ('porosity_error', 'Porosity Error', 'lower'),
            ('porosity_ratio', 'Porosity Ratio', 'closer to 1.0')
        ]

        for idx, (metric_key, metric_name, better) in enumerate(metrics):
            ax = fig.add_subplot(gs[idx // 3, idx % 3])

            # Collect data
            data_for_plot = []
            labels = []
            colors_list = []

            for method in methods:
                values = []
                for dataset_results in self.results.values():
                    if method in dataset_results:
                        m = dataset_results[method]
                        if isinstance(m, dict) and m.get("success") and metric_key in m:
                            values.append(m[metric_key])

                if values:
                    data_for_plot.append(values)
                    labels.append(self.get_method_display_name(method))
                    colors_list.append(self.colors.get(method, '#cccccc'))

            # Create box plot
            bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True,
                           showmeans=True, meanline=True,
                           boxprops=dict(linewidth=1.5),
                           whiskerprops=dict(linewidth=1.5),
                           capprops=dict(linewidth=1.5),
                           medianprops=dict(color='red', linewidth=2),
                           meanprops=dict(color='blue', linewidth=2, linestyle='--'))

            # Color boxes
            for patch, color in zip(bp['boxes'], colors_list):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.set_ylabel(metric_name, fontweight='bold')
            ax.set_title(f'{metric_name} Distribution\n({better} is better)',
                        fontweight='bold', pad=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

            # Add reference line for ratio metrics
            if 'ratio' in metric_key:
                ax.axhline(y=1.0, color='green', linestyle='--',
                          linewidth=2, alpha=0.5, label='Perfect')
                ax.legend(loc='upper right')

        plt.suptitle('Distribution of Reconstruction Metrics Across All Datasets',
                    fontsize=18, fontweight='bold', y=0.995)

        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def figure_4_ranking_summary(self, output_file: str = "poster_fig4_rankings.png"):
        """
        Figure 4: Method rankings across datasets
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        methods = self.get_all_methods()

        # Compute rankings for each dataset
        rankings = {method: [] for method in methods}

        for dataset, dataset_results in self.results.items():
            # Get chamfer distances
            method_scores = []
            for method, metrics in dataset_results.items():
                if isinstance(metrics, dict) and metrics.get("success") and "chamfer_distance" in metrics:
                    method_scores.append((method, metrics["chamfer_distance"]))

            # Rank them
            method_scores.sort(key=lambda x: x[1])
            for rank, (method, score) in enumerate(method_scores, 1):
                rankings[method].append(rank)

        # Calculate statistics
        method_stats = []
        for method in methods:
            if rankings[method]:
                method_stats.append({
                    'method': method,
                    'avg_rank': np.mean(rankings[method]),
                    'std_rank': np.std(rankings[method]),
                    'best_rank': np.min(rankings[method]),
                    'worst_rank': np.max(rankings[method]),
                    'count': len(rankings[method])
                })

        method_stats.sort(key=lambda x: x['avg_rank'])

        # Plot 1: Average ranking
        methods_sorted = [s['method'] for s in method_stats]
        avg_ranks = [s['avg_rank'] for s in method_stats]
        std_ranks = [s['std_rank'] for s in method_stats]
        colors_sorted = [self.colors.get(m, '#cccccc') for m in methods_sorted]

        x_pos = np.arange(len(methods_sorted))
        bars = ax1.barh(x_pos, avg_ranks, xerr=std_ranks, capsize=5,
                       color=colors_sorted, alpha=0.8, edgecolor='black', linewidth=1.2)

        ax1.set_yticks(x_pos)
        ax1.set_yticklabels([self.get_method_display_name(m).replace('\n', ' ')
                             for m in methods_sorted])
        ax1.set_xlabel('Average Rank (lower is better)', fontweight='bold')
        ax1.set_title('Method Rankings Across Datasets', fontweight='bold', pad=15)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3, linestyle='--')
        ax1.set_axisbelow(True)

        # Add value labels
        for i, (avg, std) in enumerate(zip(avg_ranks, std_ranks)):
            ax1.text(avg + std + 0.1, i, f'{avg:.2f}±{std:.2f}',
                    va='center', fontsize=9, fontweight='bold')

        # Plot 2: Win/Loss distribution
        win_counts = []
        top3_counts = []

        for method in methods_sorted:
            if rankings[method]:
                wins = sum(1 for r in rankings[method] if r == 1)
                top3 = sum(1 for r in rankings[method] if r <= 3)
                win_counts.append(wins)
                top3_counts.append(top3 - wins)  # Top 3 excluding wins
            else:
                win_counts.append(0)
                top3_counts.append(0)

        x_pos = np.arange(len(methods_sorted))
        width = 0.6

        p1 = ax2.barh(x_pos, win_counts, width, label='1st Place',
                     color='gold', alpha=0.9, edgecolor='black', linewidth=1.2)
        p2 = ax2.barh(x_pos, top3_counts, width, left=win_counts,
                     label='2nd-3rd Place', color='silver', alpha=0.9,
                     edgecolor='black', linewidth=1.2)

        ax2.set_yticks(x_pos)
        ax2.set_yticklabels([self.get_method_display_name(m).replace('\n', ' ')
                             for m in methods_sorted])
        ax2.set_xlabel('Number of Datasets', fontweight='bold')
        ax2.set_title('Top Performance Frequency', fontweight='bold', pad=15)
        ax2.legend(loc='lower right')
        ax2.invert_yaxis()
        ax2.grid(axis='x', alpha=0.3, linestyle='--')
        ax2.set_axisbelow(True)

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def figure_5_summary_table(self, output_file: str = "poster_fig5_table.png"):
        """
        Figure 5: Summary statistics table
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('tight')
        ax.axis('off')

        methods = self.get_all_methods()

        # Collect statistics
        table_data = []
        headers = ['Method', 'Chamfer ↓', 'Hausdorff ↓', 'Volume Ratio',
                  'Porosity Err ↓', 'Avg Rank', 'N']

        for method in methods:
            chamfers = []
            hausdorffs = []
            vol_ratios = []
            area_ratios = []
            porosity_errs = []
            ranks = []

            # Collect data
            for dataset_results in self.results.values():
                if method in dataset_results:
                    m = dataset_results[method]
                    if isinstance(m, dict) and m.get("success"):
                        if "chamfer_distance" in m:
                            chamfers.append(m["chamfer_distance"])
                        if "hausdorff_distance" in m:
                            hausdorffs.append(m["hausdorff_distance"])
                        if "porosity_error" in m:
                            porosity_errs.append(m["porosity_error"])
                        if "volume_ratio" in m:
                            vol_ratios.append(m["volume_ratio"])
                        if "area_ratio" in m:
                            area_ratios.append(m["area_ratio"])

            # Compute rankings
            for dataset_results in self.results.values():
                scores = []
                for m_name, m_data in dataset_results.items():
                    if isinstance(m_data, dict) and m_data.get("success") and "chamfer_distance" in m_data:
                        scores.append((m_name, m_data["chamfer_distance"]))
                scores.sort(key=lambda x: x[1])
                for rank, (m_name, _) in enumerate(scores, 1):
                    if m_name == method:
                        ranks.append(rank)
                        break

            if chamfers:
                row = [
                    self.get_method_display_name(method).replace('\n', ' '),
                    f'{np.mean(chamfers):.2f}±{np.std(chamfers):.2f}',
                    f'{np.mean(hausdorffs):.1f}±{np.std(hausdorffs):.1f}' if hausdorffs else 'N/A',
                    f'{np.mean(vol_ratios):.3f}±{np.std(vol_ratios):.3f}' if vol_ratios else 'N/A',
                    f'{np.mean(porosity_errs):.4f}±{np.std(porosity_errs):.4f}' if porosity_errs else 'N/A',
                    f'{np.mean(ranks):.2f}' if ranks else 'N/A',
                    str(len(chamfers))
                ]
                table_data.append(row)

        # Sort by Chamfer distance
        table_data.sort(key=lambda x: float(x[1].split('±')[0]))

        # Create table
        table = ax.table(cellText=table_data, colLabels=headers,
                        cellLoc='center', loc='center',
                        colWidths=[0.2, 0.15, 0.15, 0.13, 0.13, 0.12, 0.07])

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)

        # Style header
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#2E86AB')
            cell.set_text_props(weight='bold', color='white')

        # Color rows alternating
        for i in range(1, len(table_data) + 1):
            for j in range(len(headers)):
                cell = table[(i, j)]
                if i % 2 == 0:
                    cell.set_facecolor('#f0f0f0')
                else:
                    cell.set_facecolor('#ffffff')

                # Highlight best in each column (except Method and N)
                if j in [1, 2, 5]:  # Chamfer, Hausdorff, Rank (lower is better)
                    if i == 1:  # First row after sorting
                        cell.set_facecolor('#90EE90')
                        cell.set_text_props(weight='bold')
                elif j in [3, 4]:  # Volume and Area ratio (closest to 1.0)
                    try:
                        val = float(cell.get_text().get_text().split('±')[0])
                        if abs(val - 1.0) < 0.05:
                            cell.set_facecolor('#90EE90')
                            cell.set_text_props(weight='bold')
                    except:
                        pass

        plt.title('Reconstruction Methods: Comprehensive Performance Summary',
                 fontsize=16, fontweight='bold', pad=20)

        # Add legend
        legend_text = ('↓ = Lower is better | Highlighted = Best performance | '
                      'N = Number of datasets')
        plt.figtext(0.5, 0.02, legend_text, ha='center', fontsize=10,
                   style='italic', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def figure_6_performance_vs_complexity(self, output_file: str = "poster_fig6_scatter.png"):
        """
        Figure 6: Performance vs mesh complexity scatter plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        methods = self.get_all_methods()

        # Collect data for scatter plots
        for method in methods:
            vertices = []
            faces = []
            chamfers = []
            vol_ratios = []

            for dataset_results in self.results.values():
                if method in dataset_results:
                    m = dataset_results[method]
                    if isinstance(m, dict) and m.get("success"):
                        if "n_vertices" in m and "chamfer_distance" in m:
                            vertices.append(m["n_vertices"])
                            chamfers.append(m["chamfer_distance"])
                        if "n_faces" in m and "volume_ratio" in m:
                            faces.append(m["n_faces"])
                            vol_ratios.append(abs(m["volume_ratio"] - 1.0))

            if vertices and chamfers:
                color = self.colors.get(method, '#cccccc')
                label = self.get_method_display_name(method).replace('\n', ' ')

                ax1.scatter(vertices, chamfers, s=100, alpha=0.7,
                           color=color, edgecolor='black', linewidth=1,
                           label=label)

                ax2.scatter(faces, vol_ratios, s=100, alpha=0.7,
                           color=color, edgecolor='black', linewidth=1,
                           label=label)

        ax1.set_xlabel('Number of Vertices', fontweight='bold')
        ax1.set_ylabel('Chamfer Distance', fontweight='bold')
        ax1.set_title('Accuracy vs Mesh Complexity (Vertices)', fontweight='bold', pad=15)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_xscale('log')

        ax2.set_xlabel('Number of Faces', fontweight='bold')
        ax2.set_ylabel('Volume Error |ratio - 1.0|', fontweight='bold')
        ax2.set_title('Volume Accuracy vs Mesh Complexity (Faces)', fontweight='bold', pad=15)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_xscale('log')

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Generated: {output_file}")
        plt.close()

    def get_all_methods(self) -> List[str]:
        """Get sorted list of all methods"""
        methods = set()
        for dataset_results in self.results.values():
            methods.update(dataset_results.keys())
        return sorted(methods)

    def generate_all_figures(self, output_dir: str = None):
        """Generate all poster figures"""
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            prefix = str(output_dir) + "/"
        else:
            prefix = ""

        print("\n" + "="*60)
        print("GENERATING POSTER FIGURES")
        print("="*60 + "\n")

        self.figure_1_method_comparison(f"{prefix}poster_fig1_comparison.png")
        self.figure_2_performance_heatmap(f"{prefix}poster_fig2_heatmap.png")
        self.figure_3_boxplot_distribution(f"{prefix}poster_fig3_distribution.png")
        self.figure_4_ranking_summary(f"{prefix}poster_fig4_rankings.png")
        self.figure_5_summary_table(f"{prefix}poster_fig5_table.png")
        self.figure_6_performance_vs_complexity(f"{prefix}poster_fig6_scatter.png")

        print("\n" + "="*60)
        print("ALL FIGURES GENERATED SUCCESSFULLY!")
        print("="*60)
        print("\nFigure descriptions:")
        print("  Fig 1: Method comparison (bar charts)")
        print("  Fig 2: Performance heatmaps")
        print("  Fig 3: Distribution box plots")
        print("  Fig 4: Method rankings")
        print("  Fig 5: Summary statistics table")
        print("  Fig 6: Performance vs complexity")
        print("\nAll figures are 300 DPI, publication quality")
        print("="*60 + "\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate poster-quality figures from reconstruction results"
    )
    parser.add_argument("results_dir", help="Directory containing results (e.g., results_simple/)")
    parser.add_argument("--output-dir", help="Output directory for figures (default: same as results_dir)")
    parser.add_argument("--figure", type=int, choices=[1,2,3,4,5,6],
                       help="Generate specific figure only (1-6)")

    args = parser.parse_args()

    generator = PosterFigureGenerator(args.results_dir)

    output_dir = args.output_dir or args.results_dir

    if args.figure:
        prefix = f"{output_dir}/" if output_dir else ""
        if args.figure == 1:
            generator.figure_1_method_comparison(f"{prefix}poster_fig1_comparison.png")
        elif args.figure == 2:
            generator.figure_2_performance_heatmap(f"{prefix}poster_fig2_heatmap.png")
        elif args.figure == 3:
            generator.figure_3_boxplot_distribution(f"{prefix}poster_fig3_distribution.png")
        elif args.figure == 4:
            generator.figure_4_ranking_summary(f"{prefix}poster_fig4_rankings.png")
        elif args.figure == 5:
            generator.figure_5_summary_table(f"{prefix}poster_fig5_table.png")
        elif args.figure == 6:
            generator.figure_6_performance_vs_complexity(f"{prefix}poster_fig6_scatter.png")
    else:
        generator.generate_all_figures(output_dir)


if __name__ == "__main__":
    main()
