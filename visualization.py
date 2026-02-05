"""
Visualization Module for Comparative Literature Knowledge Graphs

Generates visualizations that reveal structural differences between
knowledge graphs extracted from different literary traditions.
"""

import json
from pathlib import Path
from typing import Optional
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import networkx as nx

from analysis import (
    GraphMetrics,
    ComparisonResult,
    build_networkx_graph,
    compute_metrics,
)


# =============================================================================
# Color Schemes
# =============================================================================

# Distinct colors for each literary work
WORK_COLORS = {
    "iliad": "#E63946",      # Crimson red - war, blood
    "crime": "#457B9D",      # Steel blue - St. Petersburg, psychological depth
    "dune": "#E9C46A",       # Desert gold - sand, spice
}

# Fallback colors for additional works
FALLBACK_COLORS = ["#2A9D8F", "#264653", "#F4A261", "#A8DADC"]

# Entity type colors (shared across works for comparison)
ENTITY_COLORS = {
    # Iliad types
    "HERO": "#DC143C",
    "DEITY": "#FFD700",
    "MORTAL": "#808080",
    "ARMY": "#228B22",
    "LOCATION": "#4169E1",
    "ARTIFACT": "#8B4513",
    "PROPHECY": "#9932CC",
    "BATTLE": "#FF4500",

    # Crime and Punishment types
    "PROTAGONIST": "#1E3A5F",
    "CHARACTER": "#5C8DB8",
    "PSYCHOLOGICAL_STATE": "#9B2335",
    "IDEA": "#6B4984",
    "EVENT": "#CD853F",
    "OBJECT": "#708090",
    "INSTITUTION": "#2F4F4F",

    # Dune types
    "FACTION": "#8B7355",
    "RESOURCE": "#DAA520",
    "TECHNOLOGY": "#4682B4",
    "CREATURE": "#556B2F",
    "CONCEPT": "#9370DB",
    "RITUAL": "#8B0000",
    "TITLE": "#C0C0C0",
}

DEFAULT_ENTITY_COLOR = "#CCCCCC"


def get_work_color(work_key: str, idx: int = 0) -> str:
    """Get color for a literary work."""
    return WORK_COLORS.get(work_key, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def get_entity_color(label: str) -> str:
    """Get color for an entity type."""
    return ENTITY_COLORS.get(label, DEFAULT_ENTITY_COLOR)


# =============================================================================
# Comparative Bar Charts
# =============================================================================

def plot_size_comparison(
    metrics: dict,  # work_key -> GraphMetrics
    save_path: Optional[str] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Create bar chart comparing graph sizes.

    Args:
        metrics: Dict of GraphMetrics by work key
        save_path: Optional path to save figure
        figsize: Figure dimensions

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    works = list(metrics.keys())
    names = [metrics[k].work_name for k in works]
    colors = [get_work_color(k, i) for i, k in enumerate(works)]

    # Node counts
    node_counts = [metrics[k].node_count for k in works]
    axes[0].bar(names, node_counts, color=colors, edgecolor='black', linewidth=1.2)
    axes[0].set_title("Entity Count", fontsize=14, fontweight='bold')
    axes[0].set_ylabel("Number of Entities")
    for i, v in enumerate(node_counts):
        axes[0].text(i, v + max(node_counts) * 0.02, str(v), ha='center', fontweight='bold')

    # Edge counts
    edge_counts = [metrics[k].edge_count for k in works]
    axes[1].bar(names, edge_counts, color=colors, edgecolor='black', linewidth=1.2)
    axes[1].set_title("Relationship Count", fontsize=14, fontweight='bold')
    axes[1].set_ylabel("Number of Relationships")
    for i, v in enumerate(edge_counts):
        axes[1].text(i, v + max(edge_counts) * 0.02, str(v), ha='center', fontweight='bold')

    plt.suptitle("Knowledge Graph Size Comparison", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


def plot_structural_metrics(
    metrics: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """
    Create grouped bar chart comparing structural metrics.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    works = list(metrics.keys())
    names = [metrics[k].work_name for k in works]
    colors = [get_work_color(k, i) for i, k in enumerate(works)]
    x = np.arange(len(works))

    # Density
    densities = [metrics[k].density for k in works]
    axes[0].bar(x, densities, color=colors, edgecolor='black', linewidth=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha='right')
    axes[0].set_title("Graph Density", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Density")
    for i, v in enumerate(densities):
        axes[0].text(i, v + max(densities) * 0.05, f"{v:.3f}", ha='center', fontsize=9)

    # Centralization
    centralizations = [metrics[k].degree_centralization for k in works]
    axes[1].bar(x, centralizations, color=colors, edgecolor='black', linewidth=1.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, ha='right')
    axes[1].set_title("Degree Centralization", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Centralization")
    for i, v in enumerate(centralizations):
        axes[1].text(i, v + max(centralizations) * 0.05, f"{v:.3f}", ha='center', fontsize=9)

    # Clustering
    clustering = [metrics[k].avg_clustering for k in works]
    axes[2].bar(x, clustering, color=colors, edgecolor='black', linewidth=1.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=15, ha='right')
    axes[2].set_title("Average Clustering", fontsize=12, fontweight='bold')
    axes[2].set_ylabel("Clustering Coefficient")
    for i, v in enumerate(clustering):
        axes[2].text(i, v + max(clustering) * 0.05 if max(clustering) > 0 else 0.01, f"{v:.3f}", ha='center', fontsize=9)

    plt.suptitle("Structural Metrics Comparison", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


# =============================================================================
# Entity Type Distribution
# =============================================================================

def plot_entity_distribution(
    metrics: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """
    Create stacked bar chart showing entity type distribution.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)

    if len(metrics) == 1:
        axes = [axes]

    for ax, (work_key, m) in zip(axes, metrics.items()):
        dist = m.entity_type_distribution
        labels = list(dist.keys())
        values = list(dist.values())
        colors = [get_entity_color(l) for l in labels]

        # Sort by count
        sorted_data = sorted(zip(labels, values, colors), key=lambda x: -x[1])
        labels, values, colors = zip(*sorted_data) if sorted_data else ([], [], [])

        bars = ax.barh(labels, values, color=colors, edgecolor='black', linewidth=0.5)
        ax.set_xlabel("Count")
        ax.set_title(f"{m.work_name}\nEntity Types", fontsize=11, fontweight='bold')
        ax.invert_yaxis()

        # Add count labels
        for bar, v in zip(bars, values):
            ax.text(v + max(values) * 0.02, bar.get_y() + bar.get_height() / 2,
                   str(v), va='center', fontsize=9)

    plt.suptitle("Entity Type Distribution by Work", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


def plot_relation_distribution(
    metrics: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 8),
    top_n: int = 10,
) -> plt.Figure:
    """
    Create horizontal bar charts showing top relationship types.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)

    if len(metrics) == 1:
        axes = [axes]

    for ax, (work_key, m) in zip(axes, metrics.items()):
        dist = m.relation_type_distribution
        # Get top N
        sorted_items = sorted(dist.items(), key=lambda x: -x[1])[:top_n]

        if not sorted_items:
            ax.text(0.5, 0.5, "No relations", ha='center', va='center')
            ax.set_title(f"{m.work_name}")
            continue

        labels, values = zip(*sorted_items)
        color = get_work_color(work_key)

        bars = ax.barh(labels, values, color=color, edgecolor='black', linewidth=0.5, alpha=0.8)
        ax.set_xlabel("Count")
        ax.set_title(f"{m.work_name}\nTop {top_n} Relations", fontsize=11, fontweight='bold')
        ax.invert_yaxis()

        for bar, v in zip(bars, values):
            ax.text(v + max(values) * 0.02, bar.get_y() + bar.get_height() / 2,
                   str(v), va='center', fontsize=9)

    plt.suptitle("Relationship Type Distribution", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


# =============================================================================
# Radar Chart for Multi-dimensional Comparison
# =============================================================================

def plot_radar_comparison(
    metrics: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 10),
) -> plt.Figure:
    """
    Create radar chart comparing multiple dimensions across works.
    """
    # Metrics to compare (normalized 0-1)
    dimensions = [
        ("Density", lambda m: m.density),
        ("Centralization", lambda m: m.degree_centralization),
        ("Clustering", lambda m: m.avg_clustering),
        ("Reciprocity", lambda m: m.reciprocity),
        ("Type Diversity", lambda m: m.entity_types / 15),  # Normalize by max expected
        ("Connectivity", lambda m: m.largest_wcc_size / m.node_count if m.node_count > 0 else 0),
    ]

    # Compute values for each work
    works = list(metrics.keys())
    values_dict = {}
    for work_key in works:
        m = metrics[work_key]
        values_dict[work_key] = [func(m) for _, func in dimensions]

    # Normalize each dimension across works for fair comparison
    num_dims = len(dimensions)
    for i in range(num_dims):
        max_val = max(values_dict[k][i] for k in works) or 1
        for k in works:
            values_dict[k][i] = values_dict[k][i] / max_val

    # Create radar chart
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()
    angles += angles[:1]  # Close the loop

    labels = [dim[0] for dim in dimensions]

    for i, work_key in enumerate(works):
        values = values_dict[work_key]
        values += values[:1]  # Close the loop
        color = get_work_color(work_key, i)

        ax.plot(angles, values, 'o-', linewidth=2, label=metrics[work_key].work_name, color=color)
        ax.fill(angles, values, alpha=0.25, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.title("Multi-dimensional Structure Comparison\n(Normalized)", fontsize=14, fontweight='bold', y=1.08)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


# =============================================================================
# Network Visualizations
# =============================================================================

def plot_knowledge_graph(
    nodes: list,
    relations: list,
    work_name: str,
    work_key: str = None,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 14),
    max_nodes: int = 100,
    layout: str = "spring",
) -> plt.Figure:
    """
    Visualize a single knowledge graph with node coloring by type.

    Args:
        nodes: List of nodes
        relations: List of relations
        work_name: Display name
        work_key: Work identifier
        save_path: Optional save path
        figsize: Figure size
        max_nodes: Maximum nodes to display
        layout: Layout algorithm (spring, kamada_kawai, circular)

    Returns:
        Matplotlib figure
    """
    G = build_networkx_graph(nodes, relations)

    # If too many nodes, show only the most connected
    if len(G.nodes) > max_nodes:
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:max_nodes]
        G = G.subgraph(top_nodes).copy()

    fig, ax = plt.subplots(figsize=figsize)

    # Compute layout
    if layout == "spring":
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)
    elif layout == "circular":
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, seed=42)

    # Node colors by type
    node_colors = [get_entity_color(G.nodes[n].get('label', 'UNKNOWN')) for n in G.nodes]

    # Node sizes by degree
    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1
    node_sizes = [300 + 1500 * (degrees.get(n, 0) / max_deg) for n in G.nodes]

    # Draw
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                          alpha=0.9, edgecolors='black', linewidths=0.5, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.3, arrows=True, arrowsize=10,
                          edge_color='gray', ax=ax)

    # Labels for high-degree nodes
    high_degree_nodes = [n for n, d in degrees.items() if d >= max_deg * 0.3]
    labels = {n: G.nodes[n].get('name', n)[:15] for n in high_degree_nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold', ax=ax)

    # Legend for entity types
    unique_labels = list(set(G.nodes[n].get('label', 'UNKNOWN') for n in G.nodes))
    legend_patches = [mpatches.Patch(color=get_entity_color(l), label=l) for l in sorted(unique_labels)]
    ax.legend(handles=legend_patches, loc='upper left', fontsize=8, title="Entity Types")

    ax.set_title(f"{work_name}\nKnowledge Graph ({len(G.nodes)} nodes, {len(G.edges)} edges)",
                fontsize=14, fontweight='bold')
    ax.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


def plot_side_by_side_graphs(
    graphs: dict,  # work_key -> (nodes, relations)
    work_names: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (20, 7),
    max_nodes: int = 60,
) -> plt.Figure:
    """
    Create side-by-side visualization of multiple knowledge graphs.
    """
    n_graphs = len(graphs)
    fig, axes = plt.subplots(1, n_graphs, figsize=figsize)

    if n_graphs == 1:
        axes = [axes]

    for ax, (work_key, (nodes, relations)) in zip(axes, graphs.items()):
        G = build_networkx_graph(nodes, relations)

        # Limit nodes if needed
        if len(G.nodes) > max_nodes:
            degrees = dict(G.degree())
            top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:max_nodes]
            G = G.subgraph(top_nodes).copy()

        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)

        # Node colors and sizes
        node_colors = [get_entity_color(G.nodes[n].get('label', 'UNKNOWN')) for n in G.nodes]
        degrees = dict(G.degree())
        max_deg = max(degrees.values()) if degrees else 1
        node_sizes = [100 + 800 * (degrees.get(n, 0) / max_deg) for n in G.nodes]

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                              alpha=0.85, edgecolors='black', linewidths=0.3, ax=ax)
        nx.draw_networkx_edges(G, pos, alpha=0.2, arrows=True, arrowsize=6,
                              edge_color='gray', ax=ax)

        # Label top nodes
        high_degree = [n for n, d in degrees.items() if d >= max_deg * 0.4]
        labels = {n: G.nodes[n].get('name', n)[:12] for n in high_degree}
        nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)

        name = work_names.get(work_key, work_key)
        ax.set_title(f"{name}\n({len(G.nodes)} nodes)", fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.suptitle("Knowledge Graph Structure Comparison", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


# =============================================================================
# Degree Distribution
# =============================================================================

def plot_degree_distribution(
    graphs: dict,
    work_names: dict,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Plot degree distribution for each work (log-log scale).
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Regular histogram
    ax1 = axes[0]
    for i, (work_key, (nodes, relations)) in enumerate(graphs.items()):
        G = build_networkx_graph(nodes, relations)
        degrees = [d for n, d in G.degree()]
        color = get_work_color(work_key, i)
        name = work_names.get(work_key, work_key)
        ax1.hist(degrees, bins=20, alpha=0.6, label=name, color=color, edgecolor='black')

    ax1.set_xlabel("Degree")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Degree Distribution", fontweight='bold')
    ax1.legend()

    # Log-log plot (power law check)
    ax2 = axes[1]
    for i, (work_key, (nodes, relations)) in enumerate(graphs.items()):
        G = build_networkx_graph(nodes, relations)
        degrees = sorted([d for n, d in G.degree()], reverse=True)
        color = get_work_color(work_key, i)
        name = work_names.get(work_key, work_key)

        if degrees and max(degrees) > 0:
            # Rank-frequency plot
            ranks = range(1, len(degrees) + 1)
            ax2.loglog(ranks, degrees, 'o-', alpha=0.7, label=name, color=color, markersize=4)

    ax2.set_xlabel("Rank")
    ax2.set_ylabel("Degree")
    ax2.set_title("Degree Rank Plot (log-log)", fontweight='bold')
    ax2.legend()

    plt.suptitle("Degree Distribution Analysis", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")

    return fig


# =============================================================================
# Generate All Visualizations
# =============================================================================

def generate_all_visualizations(
    graphs: dict,
    work_names: dict,
    output_dir: str,
    prefix: str = "",
) -> list:
    """
    Generate all visualization types and save to directory.

    Args:
        graphs: Dict of work_key -> (nodes, relations)
        work_names: Dict of work_key -> display name
        output_dir: Directory to save figures
        prefix: Optional prefix for filenames

    Returns:
        List of saved file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files = []

    # Compute metrics
    metrics = {}
    for work_key, (nodes, relations) in graphs.items():
        G = build_networkx_graph(nodes, relations)
        name = work_names.get(work_key, work_key)
        metrics[work_key] = compute_metrics(G, work_key, name)

    # Generate visualizations
    viz_funcs = [
        ("size_comparison", lambda: plot_size_comparison(metrics)),
        ("structural_metrics", lambda: plot_structural_metrics(metrics)),
        ("entity_distribution", lambda: plot_entity_distribution(metrics)),
        ("relation_distribution", lambda: plot_relation_distribution(metrics)),
        ("radar_comparison", lambda: plot_radar_comparison(metrics)),
        ("degree_distribution", lambda: plot_degree_distribution(graphs, work_names)),
        ("graphs_comparison", lambda: plot_side_by_side_graphs(graphs, work_names)),
    ]

    for name, func in viz_funcs:
        try:
            filename = f"{prefix}{name}.png" if prefix else f"{name}.png"
            filepath = output_path / filename
            fig = func()
            fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            saved_files.append(str(filepath))
            print(f"✓ Generated: {filepath}")
        except Exception as e:
            print(f"✗ Failed to generate {name}: {e}")

    # Individual graph visualizations
    for work_key, (nodes, relations) in graphs.items():
        try:
            name = work_names.get(work_key, work_key)
            filename = f"{prefix}{work_key}_graph.png" if prefix else f"{work_key}_graph.png"
            filepath = output_path / filename
            fig = plot_knowledge_graph(nodes, relations, name, work_key)
            fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            saved_files.append(str(filepath))
            print(f"✓ Generated: {filepath}")
        except Exception as e:
            print(f"✗ Failed to generate {work_key} graph: {e}")

    return saved_files


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate visualizations for literary knowledge graphs"
    )
    parser.add_argument(
        "json_files",
        nargs="+",
        help="Paths to extracted KG JSON files"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="./visualizations",
        help="Output directory for figures"
    )

    args = parser.parse_args()

    # Load graphs
    from extraction import load_result_from_json

    graphs = {}
    work_names = {}

    for json_path in args.json_files:
        result = load_result_from_json(json_path)
        graphs[result.work_key] = (result.nodes, result.relations)
        work_names[result.work_key] = result.work_name

    # Generate visualizations
    saved = generate_all_visualizations(graphs, work_names, args.output_dir)
    print(f"\nGenerated {len(saved)} visualizations in {args.output_dir}")
