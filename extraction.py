"""
Unified Knowledge Graph Extraction for Comparative Literature Analysis

Supports both schema-guided and open-domain extraction across multiple
literary works with consistent output format for comparison.
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

from llama_index.core import Document, Settings
from llama_index.core.indices.property_graph import PropertyGraphIndex
from llama_index.core.indices.property_graph import (
    SchemaLLMPathExtractor,
    DynamicLLMPathExtractor,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.graph_stores.types import EntityNode, Relation
from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

from schemas import (
    get_schema,
    get_entity_type_list,
    get_relation_type_list,
    get_open_domain_hints,
    LiterarySchema,
)


load_dotenv()

# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExtractionConfig:
    """Configuration for knowledge graph extraction."""
    # LLM settings
    llm_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.0

    # Chunking settings
    chunk_size: int = 1200
    chunk_overlap: int = 200

    # Extraction settings
    max_triplets_per_chunk: int = 20
    num_workers: int = 4

    # Extraction mode
    use_schema_guided: bool = True
    use_soft_guidance: bool = False  # Only for open-domain


@dataclass
class ExtractionResult:
    """Container for extraction results with metadata."""
    work_key: str
    work_name: str
    nodes: list
    relations: list
    metadata: dict = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def relation_count(self) -> int:
        return len(self.relations)

    def get_entity_type_distribution(self) -> dict:
        """Count entities by type."""
        dist = {}
        for node in self.nodes:
            label = node.label if hasattr(node, 'label') else node.get('label', 'UNKNOWN')
            dist[label] = dist.get(label, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))

    def get_relation_type_distribution(self) -> dict:
        """Count relations by type."""
        dist = {}
        for rel in self.relations:
            label = rel.label if hasattr(rel, 'label') else rel.get('label', 'UNKNOWN')
            dist[label] = dist.get(label, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))


# =============================================================================
# Extraction Pipeline
# =============================================================================

class LiteratureKGExtractor:
    """
    Knowledge graph extractor for literary works.

    Supports both schema-guided extraction (constrained to domain-specific types)
    and open-domain extraction (LLM discovers types freely).
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()
        self._setup_llm()

    def _setup_llm(self):
        """Configure LLM and embedding settings."""
        Settings.llm = OpenAI(
            model=self.config.llm_model,
            temperature=self.config.temperature
        )
        Settings.embed_model = OpenAIEmbedding(model=self.config.embedding_model)
        Settings.chunk_size = self.config.chunk_size
        Settings.chunk_overlap = self.config.chunk_overlap

    def _create_schema_extractor(self, schema: LiterarySchema) -> SchemaLLMPathExtractor:
        """Create schema-guided extractor for a specific literary work."""
        return SchemaLLMPathExtractor(
            llm=Settings.llm,
            possible_entities=schema.entity_types,
            possible_relations=schema.relation_types,
            kg_validation_schema=schema.validation_schema,
            strict=True,
            num_workers=self.config.num_workers,
            max_triplets_per_chunk=self.config.max_triplets_per_chunk,
        )

    def _create_open_domain_extractor(
        self,
        work_key: str = None
    ) -> DynamicLLMPathExtractor:
        """Create open-domain extractor, optionally with soft guidance."""
        if self.config.use_soft_guidance and work_key:
            hints = get_open_domain_hints(work_key)
            return DynamicLLMPathExtractor(
                llm=Settings.llm,
                allowed_entity_types=hints.get("entity_hints"),
                allowed_relation_types=hints.get("relation_hints"),
                max_triplets_per_chunk=self.config.max_triplets_per_chunk,
                num_workers=self.config.num_workers,
            )
        else:
            return DynamicLLMPathExtractor(
                llm=Settings.llm,
                max_triplets_per_chunk=self.config.max_triplets_per_chunk,
                num_workers=self.config.num_workers,
            )

    def _create_node_parser(self) -> SentenceSplitter:
        """Create text chunker optimized for literary prose."""
        return SentenceSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            paragraph_separator="\n\n",
        )

    def extract(
        self,
        text: str,
        work_key: str,
        title: str = None,
        author: str = None,
    ) -> ExtractionResult:
        """
        Extract knowledge graph from literary text.

        Args:
            text: The literary text to process
            work_key: Key identifying the work (iliad, crime, dune)
            title: Optional title override
            author: Optional author override

        Returns:
            ExtractionResult with nodes, relations, and metadata
        """
        schema = get_schema(work_key)
        title = title or schema.name
        author = author or "Unknown"

        print(f"\n{'='*60}")
        print(f"Extracting KG from: {title}")
        print(f"Mode: {'Schema-guided' if self.config.use_schema_guided else 'Open-domain'}")
        print(f"Text length: {len(text):,} characters")
        print(f"{'='*60}\n")

        # Create document
        document = Document(
            text=text,
            metadata={
                "title": title,
                "author": author,
                "work_key": work_key,
            }
        )

        # Choose extractor
        if self.config.use_schema_guided:
            kg_extractor = self._create_schema_extractor(schema)
        else:
            kg_extractor = self._create_open_domain_extractor(work_key)

        # Use in-memory graph store
        memory_store = SimplePropertyGraphStore()

        # Build index and extract
        index = PropertyGraphIndex.from_documents(
            documents=[document],
            kg_extractors=[kg_extractor],
            property_graph_store=memory_store,
            show_progress=True,
        )

        # Extract nodes and relations
        all_nodes = list(memory_store.graph.nodes.values())
        nodes = [n for n in all_nodes if isinstance(n, EntityNode)]
        entity_ids = {n.id for n in nodes}

        all_relations = list(memory_store.graph.relations.values())
        relations = [
            r for r in all_relations
            if r.source_id in entity_ids and r.target_id in entity_ids
        ]

        print(f"\nExtraction complete!")
        print(f"  Entities: {len(nodes)}")
        print(f"  Relations: {len(relations)}")

        # Build result
        result = ExtractionResult(
            work_key=work_key,
            work_name=title,
            nodes=nodes,
            relations=relations,
            metadata={
                "extracted_at": datetime.now().isoformat(),
                "extraction_mode": "schema_guided" if self.config.use_schema_guided else "open_domain",
                "text_length": len(text),
                "chunk_size": self.config.chunk_size,
                "llm_model": self.config.llm_model,
                "schema_structure": schema.primary_structure,
                "narrative_focus": schema.narrative_focus,
            }
        )

        return result

    def extract_from_file(
        self,
        file_path: str,
        work_key: str,
        title: str = None,
        author: str = None,
        max_chars: int = None,
    ) -> ExtractionResult:
        """
        Extract from a text file.

        Args:
            file_path: Path to text file
            work_key: Key identifying the work
            title: Optional title
            author: Optional author
            max_chars: Optionally limit text length (for testing)

        Returns:
            ExtractionResult
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        text = path.read_text(encoding="utf-8")

        if max_chars:
            text = text[:max_chars]
            print(f"Truncated text to {max_chars:,} characters for testing")

        return self.extract(text, work_key, title, author)


# =============================================================================
# Serialization
# =============================================================================

def serialize_node(node: EntityNode) -> dict:
    """Convert EntityNode to serializable dictionary."""
    return {
        "id": node.id,
        "name": node.name,
        "label": node.label,
        "properties": node.properties,
    }


def serialize_relation(rel: Relation) -> dict:
    """Convert Relation to serializable dictionary."""
    return {
        "source_id": rel.source_id,
        "target_id": rel.target_id,
        "label": rel.label,
        "properties": rel.properties,
    }


def save_result_to_json(result: ExtractionResult, output_path: str) -> str:
    """Save extraction result to JSON."""
    data = {
        "metadata": {
            "work_key": result.work_key,
            "work_name": result.work_name,
            "node_count": result.node_count,
            "relation_count": result.relation_count,
            "entity_type_distribution": result.get_entity_type_distribution(),
            "relation_type_distribution": result.get_relation_type_distribution(),
            **result.metadata,
        },
        "nodes": [serialize_node(n) for n in result.nodes],
        "relations": [serialize_relation(r) for r in result.relations],
    }

    path = Path(output_path)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to: {path}")
    return str(path)


def load_result_from_json(json_path: str) -> ExtractionResult:
    """Load extraction result from JSON."""
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    nodes = [
        EntityNode(
            id=n["id"],
            name=n["name"],
            label=n["label"],
            properties=n.get("properties", {}),
        )
        for n in data["nodes"]
    ]

    relations = [
        Relation(
            source_id=r["source_id"],
            target_id=r["target_id"],
            label=r["label"],
            properties=r.get("properties", {}),
        )
        for r in data["relations"]
    ]

    metadata = data.get("metadata", {})

    return ExtractionResult(
        work_key=metadata.get("work_key", "unknown"),
        work_name=metadata.get("work_name", "Unknown"),
        nodes=nodes,
        relations=relations,
        metadata=metadata,
    )


# =============================================================================
# Sample Text Excerpts for Testing
# =============================================================================

SAMPLE_EXCERPTS = {
    "iliad": """
    Sing, O goddess, the anger of Achilles son of Peleus, that brought countless
    ills upon the Achaeans. Many a brave soul did it send hurrying down to Hades,
    and many a hero did it yield a prey to dogs and vultures, for so were the
    counsels of Jove fulfilled from the day on which the son of Atreus, king of
    men, and great Achilles, first fell out with one another.

    And which of the gods was it that set them on to quarrel? It was the son of
    Jove and Leto; for he was angry with the king and sent a pestilence upon the
    host to plague the people, because the son of Atreus had dishonoured Chryses
    his priest.

    Achilles was the bravest of all the Greeks, swift-footed and beloved of the
    gods. His mother Thetis, a sea goddess, had dipped him in the river Styx to
    make him invulnerable, all except his heel where she held him. He commanded
    the Myrmidons, fierce warriors from Thessaly.

    Hector, prince of Troy, was the greatest of the Trojan warriors, son of King
    Priam and Queen Hecuba. He loved his wife Andromache and their son Astyanax,
    and fought bravely to defend his city against the Greek invaders.

    Zeus, king of the gods on Mount Olympus, watched over the war with great
    interest. Athena and Hera favored the Greeks, while Apollo and Aphrodite
    supported the Trojans. The gods often descended to the battlefield to aid
    their favored mortals.

    The quarrel began when Agamemnon, leader of the Greek forces, dishonored
    Achilles by taking his war prize, the maiden Briseis. In his rage, Achilles
    withdrew from battle, and his mother Thetis begged Zeus to let the Trojans
    win until her son's honor was restored.

    Without Achilles, the Greeks suffered terribly. Hector led charge after charge
    against their ships. Only when Patroclus, Achilles' beloved companion, was
    killed by Hector did Achilles return to battle, seeking vengeance.
    """,

    "crime": """
    On an exceptionally hot evening early in July a young man came out of the
    garret in which he lodged in S. Place and walked slowly, as though in
    hesitation, towards K. bridge. He had successfully avoided meeting his
    landlady on the staircase.

    Raskolnikov was crushed by poverty, but the anxieties of his position had of
    late ceased to weigh upon him. He had given up attending to matters of
    practical importance; he had lost all desire to do so. Nothing that any
    landlady could do had a real terror for him. But to be stopped on the stairs,
    to be forced to listen to her trivial, irrelevant gossip, to pestering demands
    for payment, threats and complaints, and to rack his brains for excuses, to
    prevaricate, to lie—no, rather than that, he would creep down the stairs like
    a cat and slip out unseen.

    "I want to attempt a thing like that and am frightened by these trifles," he
    thought, with an odd smile. "Hm... yes, all is in a man's hands and he lets
    it all slip from cowardice, that's an axiom. It would be interesting to know
    what it is men are most afraid of."

    He had become so completely absorbed in himself, and isolated from his fellows
    that he dreaded meeting, not only his landlady, but anyone at all. His theory
    tormented him—the idea that extraordinary men, men like Napoleon, were above
    ordinary moral law, that they had the right to transgress, to step over
    obstacles, even to shed blood if necessary for their great purposes.

    Sonya Marmeladov, daughter of a ruined clerk, had been forced into prostitution
    to support her family. Despite her degradation, she maintained a pure heart
    and deep faith. She would become Raskolnikov's path to redemption.

    Porfiry Petrovich, the examining magistrate, suspected Raskolnikov from the
    beginning. He engaged in psychological games, never accusing directly but
    applying subtle pressure until guilt consumed the young man's mind.

    The murder of the old pawnbroker Alyona Ivanovna and her innocent sister
    Lizaveta haunted Raskolnikov's every moment. Fever, paranoia, and guilt
    plagued him. Only through confession to Sonya and eventual surrender to
    the authorities did he begin his journey toward spiritual rebirth.
    """,

    "dune": """
    In the week before their departure to Arrakis, when all the final scurrying
    about had reached a nearly unbearable frenzy, an old crone came to visit the
    mother of the boy, Paul.

    Paul Atreides was fifteen, the son of Duke Leto Atreides and the Lady Jessica,
    a Bene Gesserit of the Sisterhood. Jessica had been ordered to bear only
    daughters for the breeding program, but her love for the Duke led her to give
    him the son he wanted. This son might be the Kwisatz Haderach, the male Bene
    Gesserit who could bridge space and time.

    The Reverend Mother Gaius Helen Mohiam came to test Paul with the gom jabbar,
    the high-handed enemy, a needle tipped with meta-cyanide. She placed his hand
    in a box of pain and held the needle to his neck. "You will feel pain in this
    hand. If you withdraw your hand from the box, you die."

    House Atreides had been granted the fief of Arrakis, the desert planet, the
    only source of the spice melange in the known universe. The spice extended
    life, expanded consciousness, and was essential for space navigation. Without
    it, the Spacing Guild could not fold space, and interstellar travel would end.

    But the gift was a trap. The Harkonnens, led by the vile Baron Vladimir
    Harkonnen, had ruled Arrakis for eighty years. They would not surrender their
    spice profits easily. The Emperor Shaddam IV conspired with them against
    House Atreides, whose popularity among the Landsraad threatened his power.

    On Arrakis, Paul encountered the Fremen, the desert people who had adapted to
    the harsh environment. They wore stillsuits that reclaimed their body's
    moisture. They rode the giant sandworms, Shai-Hulud, makers of the spice.
    Among them, Paul would become Muad'Dib, the one who fulfilled their ancient
    prophecy of the Lisan al-Gaib, the Voice from the Outer World.

    The spice changed Paul. His prescient visions showed him terrible futures—
    a jihad spreading across the universe in his name, billions dying. Yet every
    path he saw led through violence. The Kwisatz Haderach was awakening, and
    with him, the seeds of humanity's transformation.
    """
}


def get_sample_excerpt(work_key: str) -> str:
    """Get sample excerpt for testing."""
    if work_key not in SAMPLE_EXCERPTS:
        raise ValueError(f"No sample for: {work_key}. Available: {list(SAMPLE_EXCERPTS.keys())}")
    return SAMPLE_EXCERPTS[work_key]


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract knowledge graphs from literary works"
    )
    parser.add_argument(
        "work_key",
        choices=["iliad", "crime", "dune"],
        help="Which literary work to process"
    )
    parser.add_argument(
        "--file", "-f",
        help="Path to text file (uses sample excerpt if not provided)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON path"
    )
    parser.add_argument(
        "--open-domain",
        action="store_true",
        help="Use open-domain extraction instead of schema-guided"
    )
    parser.add_argument(
        "--soft-guidance",
        action="store_true",
        help="Use soft guidance hints for open-domain extraction"
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        help="Limit text to N characters (for testing)"
    )

    args = parser.parse_args()

    # Configure extraction
    config = ExtractionConfig(
        use_schema_guided=not args.open_domain,
        use_soft_guidance=args.soft_guidance,
    )

    extractor = LiteratureKGExtractor(config)

    # Run extraction
    if args.file:
        result = extractor.extract_from_file(
            args.file,
            args.work_key,
            max_chars=args.max_chars,
        )
    else:
        print("Using sample excerpt (no file provided)")
        text = get_sample_excerpt(args.work_key)
        result = extractor.extract(text, args.work_key)

    # Print summary
    print("\n" + "="*60)
    print("EXTRACTION SUMMARY")
    print("="*60)
    print(f"\nEntity Types:")
    for label, count in result.get_entity_type_distribution().items():
        print(f"  {label}: {count}")

    print(f"\nRelation Types:")
    for label, count in result.get_relation_type_distribution().items():
        print(f"  {label}: {count}")

    # Save if output specified
    if args.output:
        save_result_to_json(result, args.output)
    else:
        default_path = f"{args.work_key}_kg.json"
        save_result_to_json(result, default_path)
