"""
Comparative Analysis Module for Literary Knowledge Graphs

Computes structural metrics and comparative statistics to reveal
differences in narrative architecture across literary traditions.
"""

import json
from pathlib import Path
from dataclasses import dataclass, field
from collections import Counter
from typing import Optional
import math

import networkx as nx

# Optional import - only needed if using EntityNode/Relation objects directly
try:
    from llama_index.core.graph_stores.types import EntityNode, Relation
    LLAMA_INDEX_AVAILABLE = True
except ImportError:
    LLAMA_INDEX_AVAILABLE = False
    EntityNode = None
    Relation = None


# =============================================================================
# Graph Construction
# =============================================================================

def build_networkx_graph(
    nodes: list,
    relations: list,
    include_node_labels: bool = True,
) -> nx.DiGraph:
    """
    Convert extraction results to NetworkX directed graph.

    Args:
        nodes: List of EntityNode or dict nodes
        relations: List of Relation or dict relations
        include_node_labels: Whether to include node type as attribute

    Returns:
        NetworkX DiGraph
    """
    G = nx.DiGraph()

    # Add nodes
    for node in nodes:
        if hasattr(node, 'id'):
            node_id = node.id
            node_name = node.name
            node_label = node.label
            node_props = node.properties
        else:
            node_id = node['id']
            node_name = node['name']
            node_label = node['label']
            node_props = node.get('properties', {})

        G.add_node(
            node_id,
            name=node_name,
            label=node_label,
            **node_props
        )

    # Add edges
    for rel in relations:
        if hasattr(rel, 'source_id'):
            source = rel.source_id
            target = rel.target_id
            rel_label = rel.label
            rel_props = rel.properties
        else:
            source = rel['source_id']
            target = rel['target_id']
            rel_label = rel['label']
            rel_props = rel.get('properties', {})

        if source in G.nodes and target in G.nodes:
            G.add_edge(
                source,
                target,
                label=rel_label,
                **rel_props
            )

    return G


# =============================================================================
# Structural Metrics
# =============================================================================

@dataclass
class GraphMetrics:
    """Container for graph structural metrics."""
    work_key: str
    work_name: str

    # Basic counts
    node_count: int = 0
    edge_count: int = 0
    entity_types: int = 0
    relation_types: int = 0

    # Density and connectivity
    density: float = 0.0
    avg_degree: float = 0.0
    avg_in_degree: float = 0.0
    avg_out_degree: float = 0.0

    # Centralization
    degree_centralization: float = 0.0
    betweenness_centralization: float = 0.0

    # Clustering and structure
    avg_clustering: float = 0.0
    transitivity: float = 0.0
    reciprocity: float = 0.0

    # Components
    num_weakly_connected: int = 0
    num_strongly_connected: int = 0
    largest_wcc_size: int = 0
    largest_scc_size: int = 0

    # Hub analysis
    max_degree_node: str = ""
    max_degree: int = 0
    top_5_hubs: list = field(default_factory=list)

    # Degree distribution stats
    degree_variance: float = 0.0
    degree_skewness: float = 0.0

    # Type distributions
    entity_type_distribution: dict = field(default_factory=dict)
    relation_type_distribution: dict = field(default_factory=dict)

    # Relationship patterns
    self_loop_count: int = 0
    multi_edge_pairs: int = 0


def compute_metrics(
    G: nx.DiGraph,
    work_key: str,
    work_name: str,
) -> GraphMetrics:
    """
    Compute comprehensive structural metrics for a knowledge graph.

    Args:
        G: NetworkX directed graph
        work_key: Identifier for the literary work
        work_name: Display name

    Returns:
        GraphMetrics with all computed values
    """
    metrics = GraphMetrics(work_key=work_key, work_name=work_name)

    if len(G.nodes) == 0:
        return metrics

    # Basic counts
    metrics.node_count = G.number_of_nodes()
    metrics.edge_count = G.number_of_edges()

    # Type counts
    entity_labels = [G.nodes[n].get('label', 'UNKNOWN') for n in G.nodes]
    edge_labels = [G.edges[e].get('label', 'UNKNOWN') for e in G.edges]
    metrics.entity_types = len(set(entity_labels))
    metrics.relation_types = len(set(edge_labels))
    metrics.entity_type_distribution = dict(Counter(entity_labels))
    metrics.relation_type_distribution = dict(Counter(edge_labels))

    # Density
    metrics.density = nx.density(G)

    # Degree statistics
    degrees = [d for _, d in G.degree()]
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]

    metrics.avg_degree = sum(degrees) / len(degrees) if degrees else 0
    metrics.avg_in_degree = sum(in_degrees) / len(in_degrees) if in_degrees else 0
    metrics.avg_out_degree = sum(out_degrees) / len(out_degrees) if out_degrees else 0

    # Degree variance and skewness
    if len(degrees) > 1:
        mean_deg = metrics.avg_degree
        metrics.degree_variance = sum((d - mean_deg) ** 2 for d in degrees) / len(degrees)
        std_deg = math.sqrt(metrics.degree_variance) if metrics.degree_variance > 0 else 1
        metrics.degree_skewness = sum(((d - mean_deg) / std_deg) ** 3 for d in degrees) / len(degrees)

    # Centralization (how much the graph depends on central nodes)
    if metrics.node_count > 2:
        max_deg = max(degrees)
        sum_diff = sum(max_deg - d for d in degrees)
        max_possible = (metrics.node_count - 1) * (metrics.node_count - 2)
        metrics.degree_centralization = sum_diff / max_possible if max_possible > 0 else 0

        # Betweenness centralization
        betweenness = nx.betweenness_centrality(G)
        max_betw = max(betweenness.values()) if betweenness else 0
        sum_betw_diff = sum(max_betw - b for b in betweenness.values())
        # Theoretical max for star graph
        max_possible_betw = (metrics.node_count - 1) * (metrics.node_count - 2) / 2
        metrics.betweenness_centralization = sum_betw_diff / max_possible_betw if max_possible_betw > 0 else 0

    # Clustering
    G_undirected = G.to_undirected()
    metrics.avg_clustering = nx.average_clustering(G_undirected)
    metrics.transitivity = nx.transitivity(G_undirected)

    # Reciprocity (bidirectional relationships)
    metrics.reciprocity = nx.reciprocity(G)

    # Connected components
    weakly_connected = list(nx.weakly_connected_components(G))
    metrics.num_weakly_connected = len(weakly_connected)
    metrics.largest_wcc_size = max(len(c) for c in weakly_connected) if weakly_connected else 0

    strongly_connected = list(nx.strongly_connected_components(G))
    metrics.num_strongly_connected = len(strongly_connected)
    metrics.largest_scc_size = max(len(c) for c in strongly_connected) if strongly_connected else 0

    # Hub analysis
    degree_dict = dict(G.degree())
    if degree_dict:
        max_node = max(degree_dict, key=degree_dict.get)
        metrics.max_degree_node = G.nodes[max_node].get('name', max_node)
        metrics.max_degree = degree_dict[max_node]

        # Top 5 hubs
        sorted_nodes = sorted(degree_dict.items(), key=lambda x: -x[1])[:5]
        metrics.top_5_hubs = [
            {"name": G.nodes[n].get('name', n), "degree": d, "label": G.nodes[n].get('label', 'UNKNOWN')}
            for n, d in sorted_nodes
        ]

    # Self-loops and multi-edges
    metrics.self_loop_count = nx.number_of_selfloops(G)

    # Count node pairs with multiple edges
    edge_pairs = [(e[0], e[1]) for e in G.edges]
    pair_counts = Counter(edge_pairs)
    metrics.multi_edge_pairs = sum(1 for c in pair_counts.values() if c > 1)

    return metrics


# =============================================================================
# Comparative Analysis
# =============================================================================

@dataclass
class ComparisonResult:
    """Results of comparing multiple literary knowledge graphs."""
    metrics: dict  # work_key -> GraphMetrics
    comparisons: dict = field(default_factory=dict)
    insights: list = field(default_factory=list)


def compare_graphs(
    graphs: dict,  # work_key -> (nodes, relations)
    work_names: dict = None,  # work_key -> display name
) -> ComparisonResult:
    """
    Perform comparative analysis across multiple literary knowledge graphs.

    Args:
        graphs: Dict mapping work_key to (nodes, relations) tuple
        work_names: Optional dict mapping work_key to display name

    Returns:
        ComparisonResult with metrics, comparisons, and insights
    """
    work_names = work_names or {}

    # Compute metrics for each graph
    metrics = {}
    for work_key, (nodes, relations) in graphs.items():
        G = build_networkx_graph(nodes, relations)
        name = work_names.get(work_key, work_key)
        metrics[work_key] = compute_metrics(G, work_key, name)

    result = ComparisonResult(metrics=metrics)

    # Generate comparisons
    result.comparisons = _generate_comparisons(metrics)

    # Generate insights
    result.insights = _generate_insights(metrics)

    return result


def _generate_comparisons(metrics: dict) -> dict:
    """Generate pairwise and aggregate comparisons."""
    comparisons = {}

    # Aggregate statistics
    all_keys = list(metrics.keys())

    comparisons["size_comparison"] = {
        k: {"nodes": m.node_count, "edges": m.edge_count}
        for k, m in metrics.items()
    }

    comparisons["density_comparison"] = {
        k: m.density for k, m in metrics.items()
    }

    comparisons["centralization_comparison"] = {
        k: {
            "degree": m.degree_centralization,
            "betweenness": m.betweenness_centralization,
        }
        for k, m in metrics.items()
    }

    comparisons["clustering_comparison"] = {
        k: {
            "avg_clustering": m.avg_clustering,
            "transitivity": m.transitivity,
        }
        for k, m in metrics.items()
    }

    comparisons["type_diversity"] = {
        k: {
            "entity_types": m.entity_types,
            "relation_types": m.relation_types,
        }
        for k, m in metrics.items()
    }

    comparisons["hub_dominance"] = {
        k: {
            "max_hub": m.max_degree_node,
            "max_degree": m.max_degree,
            "hub_ratio": m.max_degree / m.node_count if m.node_count > 0 else 0,
        }
        for k, m in metrics.items()
    }

    comparisons["connectivity"] = {
        k: {
            "weakly_connected_components": m.num_weakly_connected,
            "largest_component_ratio": m.largest_wcc_size / m.node_count if m.node_count > 0 else 0,
            "reciprocity": m.reciprocity,
        }
        for k, m in metrics.items()
    }

    return comparisons


def _generate_insights(metrics: dict) -> list:
    """Generate natural language insights from metrics."""
    insights = []
    keys = list(metrics.keys())

    if len(keys) < 2:
        return insights

    # Most centralized graph
    centralization_scores = {k: m.degree_centralization for k, m in metrics.items()}
    most_centralized = max(centralization_scores, key=centralization_scores.get)
    least_centralized = min(centralization_scores, key=centralization_scores.get)

    insights.append({
        "category": "structure",
        "finding": f"{metrics[most_centralized].work_name} has the most centralized structure "
                   f"(degree centralization: {centralization_scores[most_centralized]:.3f}), "
                   f"while {metrics[least_centralized].work_name} is more distributed "
                   f"({centralization_scores[least_centralized]:.3f}).",
        "interpretation": "Higher centralization suggests the narrative revolves around fewer "
                         "central characters/concepts, while lower centralization indicates "
                         "a more ensemble or systems-based narrative structure."
    })

    # Entity type diversity
    type_counts = {k: m.entity_types for k, m in metrics.items()}
    most_diverse = max(type_counts, key=type_counts.get)
    insights.append({
        "category": "ontology",
        "finding": f"{metrics[most_diverse].work_name} has the most diverse entity ontology "
                   f"with {type_counts[most_diverse]} distinct entity types.",
        "interpretation": "Greater type diversity often correlates with more complex worldbuilding "
                         "or multi-layered narrative systems."
    })

    # Hub analysis
    for k, m in metrics.items():
        if m.node_count > 0:
            hub_ratio = m.max_degree / m.node_count
            if hub_ratio > 0.3:
                insights.append({
                    "category": "character",
                    "finding": f"In {m.work_name}, '{m.max_degree_node}' is a dominant hub, "
                               f"connected to {m.max_degree} other entities ({hub_ratio:.1%} of all nodes).",
                    "interpretation": "This character/concept serves as the narrative's gravitational center."
                })

    # Clustering comparison
    clustering_scores = {k: m.avg_clustering for k, m in metrics.items()}
    most_clustered = max(clustering_scores, key=clustering_scores.get)
    if clustering_scores[most_clustered] > 0.1:
        insights.append({
            "category": "community",
            "finding": f"{metrics[most_clustered].work_name} has the highest clustering coefficient "
                       f"({clustering_scores[most_clustered]:.3f}), indicating more tightly-knit subgroups.",
            "interpretation": "Higher clustering suggests distinct communities or factions "
                            "with dense internal relationships."
        })

    # Reciprocity (bidirectional relationships)
    reciprocity_scores = {k: m.reciprocity for k, m in metrics.items()}
    most_reciprocal = max(reciprocity_scores, key=reciprocity_scores.get)
    if reciprocity_scores[most_reciprocal] > 0.1:
        insights.append({
            "category": "relationship",
            "finding": f"{metrics[most_reciprocal].work_name} has the highest relationship reciprocity "
                       f"({reciprocity_scores[most_reciprocal]:.3f}).",
            "interpretation": "Higher reciprocity indicates more mutual/bidirectional relationships, "
                            "common in psychological or interpersonal narratives."
        })

    return insights


# =============================================================================
# Export Functions
# =============================================================================

def metrics_to_dict(metrics: GraphMetrics) -> dict:
    """Convert GraphMetrics to dictionary."""
    return {
        "work_key": metrics.work_key,
        "work_name": metrics.work_name,
        "basic": {
            "node_count": metrics.node_count,
            "edge_count": metrics.edge_count,
            "entity_types": metrics.entity_types,
            "relation_types": metrics.relation_types,
        },
        "structure": {
            "density": metrics.density,
            "avg_degree": metrics.avg_degree,
            "degree_centralization": metrics.degree_centralization,
            "betweenness_centralization": metrics.betweenness_centralization,
            "avg_clustering": metrics.avg_clustering,
            "transitivity": metrics.transitivity,
            "reciprocity": metrics.reciprocity,
        },
        "connectivity": {
            "weakly_connected_components": metrics.num_weakly_connected,
            "strongly_connected_components": metrics.num_strongly_connected,
            "largest_wcc_size": metrics.largest_wcc_size,
            "largest_scc_size": metrics.largest_scc_size,
        },
        "hubs": {
            "max_degree_node": metrics.max_degree_node,
            "max_degree": metrics.max_degree,
            "top_5_hubs": metrics.top_5_hubs,
        },
        "distributions": {
            "entity_types": metrics.entity_type_distribution,
            "relation_types": metrics.relation_type_distribution,
            "degree_variance": metrics.degree_variance,
            "degree_skewness": metrics.degree_skewness,
        },
    }


def save_comparison_report(result: ComparisonResult, output_path: str):
    """Save comparison results to JSON."""
    data = {
        "metrics": {k: metrics_to_dict(m) for k, m in result.metrics.items()},
        "comparisons": result.comparisons,
        "insights": result.insights,
    }

    path = Path(output_path)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved comparison report to: {path}")


def print_comparison_summary(result: ComparisonResult):
    """Print a formatted summary of the comparison."""
    print("\n" + "=" * 70)
    print("COMPARATIVE ANALYSIS SUMMARY")
    print("=" * 70)

    # Size comparison
    print("\n📊 GRAPH SIZE:")
    for k, m in result.metrics.items():
        print(f"  {m.work_name}: {m.node_count} nodes, {m.edge_count} edges")

    # Structure comparison
    print("\n🏗️ STRUCTURAL METRICS:")
    print(f"  {'Work':<30} {'Density':>10} {'Centralization':>15} {'Clustering':>12}")
    print("  " + "-" * 67)
    for k, m in result.metrics.items():
        print(f"  {m.work_name:<30} {m.density:>10.4f} {m.degree_centralization:>15.4f} {m.avg_clustering:>12.4f}")

    # Top hubs
    print("\n🎯 CENTRAL CHARACTERS/CONCEPTS:")
    for k, m in result.metrics.items():
        print(f"\n  {m.work_name}:")
        for hub in m.top_5_hubs[:3]:
            print(f"    - {hub['name']} ({hub['label']}): degree {hub['degree']}")

    # Insights
    print("\n💡 KEY INSIGHTS:")
    for i, insight in enumerate(result.insights, 1):
        print(f"\n  {i}. [{insight['category'].upper()}]")
        print(f"     {insight['finding']}")
        print(f"     → {insight['interpretation']}")

    print("\n" + "=" * 70)


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze and compare literary knowledge graphs"
    )
    parser.add_argument(
        "json_files",
        nargs="+",
        help="Paths to extracted KG JSON files"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output path for comparison report"
    )

    args = parser.parse_args()

    # Load graphs from JSON files
    from extraction import load_result_from_json

    graphs = {}
    work_names = {}

    for json_path in args.json_files:
        result = load_result_from_json(json_path)
        graphs[result.work_key] = (result.nodes, result.relations)
        work_names[result.work_key] = result.work_name

    # Run comparison
    comparison = compare_graphs(graphs, work_names)

    # Print summary
    print_comparison_summary(comparison)

    # Save if output specified
    if args.output:
        save_comparison_report(comparison, args.output)
