#!/usr/bin/env python3
"""
Comparative Literature Knowledge Graph Extraction Pipeline

This script orchestrates the complete workflow:
1. Extract knowledge graphs from literary texts
2. Compute comparative metrics
3. Generate visualizations
4. Produce analysis report

Usage:
    # Extract from sample excerpts (quick test)
    python run_comparison.py --samples

    # Extract from full text files
    python run_comparison.py --iliad path/to/iliad.txt --crime path/to/crime.txt --dune path/to/dune.txt

    # Load previously extracted graphs
    python run_comparison.py --load iliad_kg.json crime_kg.json dune_kg.json
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

from extraction import (
    LiteratureKGExtractor,
    ExtractionConfig,
    ExtractionResult,
    get_sample_excerpt,
    save_result_to_json,
    load_result_from_json,
)
from analysis import (
    compare_graphs,
    print_comparison_summary,
    save_comparison_report,
)
from visualization import generate_all_visualizations
from schemas import SCHEMA_REGISTRY


# =============================================================================
# Pipeline Configuration
# =============================================================================

DEFAULT_OUTPUT_DIR = "./output"

WORK_METADATA = {
    "iliad": {
        "title": "The Iliad",
        "author": "Homer",
        "era": "Ancient Greek (c. 8th century BCE)",
        "genre": "Epic Poetry",
    },
    "crime": {
        "title": "Crime and Punishment",
        "author": "Fyodor Dostoevsky",
        "era": "19th Century Russian",
        "genre": "Psychological Realism",
    },
    "dune": {
        "title": "Dune",
        "author": "Frank Herbert",
        "era": "20th Century American",
        "genre": "Science Fiction",
    },
}


# =============================================================================
# Pipeline Functions
# =============================================================================

def run_extraction(
    work_key: str,
    text: str = None,
    file_path: str = None,
    config: ExtractionConfig = None,
    max_chars: int = None,
) -> ExtractionResult:
    """
    Run extraction for a single work.

    Args:
        work_key: Identifier (iliad, crime, dune)
        text: Direct text input
        file_path: Path to text file
        config: Extraction configuration
        max_chars: Optional character limit

    Returns:
        ExtractionResult
    """
    config = config or ExtractionConfig()
    extractor = LiteratureKGExtractor(config)

    metadata = WORK_METADATA.get(work_key, {})
    title = metadata.get("title", work_key)
    author = metadata.get("author", "Unknown")

    if text:
        return extractor.extract(text, work_key, title, author)
    elif file_path:
        return extractor.extract_from_file(file_path, work_key, title, author, max_chars)
    else:
        # Use sample excerpt
        text = get_sample_excerpt(work_key)
        return extractor.extract(text, work_key, title, author)


def run_full_pipeline(
    work_sources: dict,  # work_key -> (text or file_path)
    output_dir: str = DEFAULT_OUTPUT_DIR,
    config: ExtractionConfig = None,
    skip_extraction: bool = False,
    load_from: list = None,
    max_chars: int = None,
) -> dict:
    """
    Run the complete comparison pipeline.

    Args:
        work_sources: Dict mapping work_key to text or file path
        output_dir: Directory for all outputs
        config: Extraction configuration
        skip_extraction: If True, skip extraction (use with load_from)
        load_from: List of JSON paths to load instead of extracting
        max_chars: Optional character limit for testing

    Returns:
        Dict with results, comparison, and file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = {}
    graphs = {}
    work_names = {}

    print("\n" + "=" * 70)
    print("COMPARATIVE LITERATURE KNOWLEDGE GRAPH ANALYSIS")
    print("=" * 70)
    print(f"Output directory: {output_path.absolute()}")
    print(f"Timestamp: {datetime.now().isoformat()}")

    # ===========================================
    # Step 1: Extract or Load Knowledge Graphs
    # ===========================================
    print("\n" + "-" * 70)
    print("STEP 1: Knowledge Graph Extraction")
    print("-" * 70)

    if load_from:
        # Load from existing JSON files
        print(f"Loading from {len(load_from)} JSON files...")
        for json_path in load_from:
            result = load_result_from_json(json_path)
            results[result.work_key] = result
            graphs[result.work_key] = (result.nodes, result.relations)
            work_names[result.work_key] = result.work_name
            print(f"  ✓ Loaded {result.work_name}: {result.node_count} nodes, {result.relation_count} relations")
    else:
        # Extract from sources
        config = config or ExtractionConfig()
        print(f"Extraction mode: {'Schema-guided' if config.use_schema_guided else 'Open-domain'}")
        print(f"LLM model: {config.llm_model}")

        for work_key, source in work_sources.items():
            print(f"\nExtracting: {work_key}")

            if isinstance(source, str) and Path(source).exists():
                result = run_extraction(work_key, file_path=source, config=config, max_chars=max_chars)
            elif isinstance(source, str):
                result = run_extraction(work_key, text=source, config=config)
            else:
                result = run_extraction(work_key, config=config)

            results[work_key] = result
            graphs[work_key] = (result.nodes, result.relations)
            work_names[work_key] = result.work_name

            # Save individual results
            json_path = output_path / f"{work_key}_kg.json"
            save_result_to_json(result, str(json_path))

    # ===========================================
    # Step 2: Comparative Analysis
    # ===========================================
    print("\n" + "-" * 70)
    print("STEP 2: Comparative Analysis")
    print("-" * 70)

    comparison = compare_graphs(graphs, work_names)
    print_comparison_summary(comparison)

    # Save comparison report
    report_path = output_path / "comparison_report.json"
    save_comparison_report(comparison, str(report_path))

    # ===========================================
    # Step 3: Generate Visualizations
    # ===========================================
    print("\n" + "-" * 70)
    print("STEP 3: Generating Visualizations")
    print("-" * 70)

    viz_dir = output_path / "visualizations"
    saved_viz = generate_all_visualizations(graphs, work_names, str(viz_dir))

    # ===========================================
    # Step 4: Summary Report
    # ===========================================
    print("\n" + "-" * 70)
    print("STEP 4: Final Summary")
    print("-" * 70)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "works_analyzed": list(work_names.values()),
        "total_entities": sum(r.node_count for r in results.values()),
        "total_relations": sum(r.relation_count for r in results.values()),
        "output_files": {
            "knowledge_graphs": [str(output_path / f"{k}_kg.json") for k in results.keys()],
            "comparison_report": str(report_path),
            "visualizations": saved_viz,
        },
        "key_findings": [insight["finding"] for insight in comparison.insights[:3]],
    }

    summary_path = output_path / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n📊 Analysis Complete!")
    print(f"   Works analyzed: {', '.join(work_names.values())}")
    print(f"   Total entities: {summary['total_entities']}")
    print(f"   Total relations: {summary['total_relations']}")
    print(f"   Visualizations: {len(saved_viz)} files")
    print(f"\n📁 All outputs saved to: {output_path.absolute()}")

    return {
        "results": results,
        "comparison": comparison,
        "summary": summary,
        "output_dir": str(output_path),
    }


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Comparative Literature Knowledge Graph Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with sample excerpts
  python run_comparison.py --samples

  # Full extraction from text files
  python run_comparison.py --iliad iliad.txt --crime crime.txt --dune dune.txt

  # Open-domain extraction (no schema constraints)
  python run_comparison.py --samples --open-domain

  # Load previously extracted graphs
  python run_comparison.py --load iliad_kg.json crime_kg.json dune_kg.json

  # Limit text length for testing
  python run_comparison.py --samples --max-chars 5000
        """
    )

    # Input sources
    input_group = parser.add_argument_group("Input Sources")
    input_group.add_argument(
        "--samples",
        action="store_true",
        help="Use built-in sample excerpts (quick test)"
    )
    input_group.add_argument(
        "--iliad",
        help="Path to Iliad text file"
    )
    input_group.add_argument(
        "--crime",
        help="Path to Crime and Punishment text file"
    )
    input_group.add_argument(
        "--dune",
        help="Path to Dune text file"
    )
    input_group.add_argument(
        "--load",
        nargs="+",
        help="Load from existing JSON files instead of extracting"
    )

    # Extraction options
    extract_group = parser.add_argument_group("Extraction Options")
    extract_group.add_argument(
        "--open-domain",
        action="store_true",
        help="Use open-domain extraction (LLM discovers types)"
    )
    extract_group.add_argument(
        "--soft-guidance",
        action="store_true",
        help="Use soft guidance hints for open-domain extraction"
    )
    extract_group.add_argument(
        "--max-chars",
        type=int,
        help="Limit text to N characters (for testing)"
    )
    extract_group.add_argument(
        "--model",
        default="gpt-4o",
        help="LLM model to use (default: gpt-4o)"
    )

    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument(
        "--output-dir", "-o",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})"
    )

    args = parser.parse_args()

    # Determine work sources
    work_sources = {}

    if args.load:
        # Load from JSON files
        pipeline_result = run_full_pipeline(
            work_sources={},
            output_dir=args.output_dir,
            load_from=args.load,
        )
    elif args.samples:
        # Use sample excerpts for all works
        work_sources = {
            "iliad": None,  # Will use sample
            "crime": None,
            "dune": None,
        }
    else:
        # Use provided file paths
        if args.iliad:
            work_sources["iliad"] = args.iliad
        if args.crime:
            work_sources["crime"] = args.crime
        if args.dune:
            work_sources["dune"] = args.dune

    if not args.load and not work_sources:
        print("Error: No input sources specified. Use --samples or provide file paths.")
        print("Run with --help for usage information.")
        return

    # Configure extraction
    config = ExtractionConfig(
        use_schema_guided=not args.open_domain,
        use_soft_guidance=args.soft_guidance,
        llm_model=args.model,
    )

    # Run pipeline
    if not args.load:
        run_full_pipeline(
            work_sources=work_sources,
            output_dir=args.output_dir,
            config=config,
            max_chars=args.max_chars,
        )


if __name__ == "__main__":
    main()
