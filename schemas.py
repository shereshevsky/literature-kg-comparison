"""
Domain-Specific Schemas for Comparative Literature Knowledge Graph Extraction

Each literary work has a unique narrative structure that benefits from tailored
entity and relationship types. This module defines schemas optimized for:
- Homer's Iliad (ancient epic)
- Dostoevsky's Crime and Punishment (psychological realism)
- Frank Herbert's Dune (science fiction worldbuilding)
"""

from typing import Literal
from dataclasses import dataclass


# =============================================================================
# ILIAD SCHEMA - Ancient Epic Structure
# =============================================================================
# Characteristics: Hierarchical (gods → heroes → mortals), honor-driven,
# fate and divine intervention, oral tradition patterns

IliadEntityType = Literal[
    "HERO",           # Achilles, Hector, Ajax - warriors of renown
    "DEITY",          # Zeus, Athena, Apollo - Olympian gods
    "MORTAL",         # Common soldiers, heralds, servants
    "ARMY",           # Greeks/Achaeans, Trojans, Myrmidons
    "LOCATION",       # Troy, Mount Olympus, Greek ships
    "ARTIFACT",       # Achilles' armor, Hector's sword, ships
    "PROPHECY",       # Fate declarations, oracles
    "BATTLE",         # Named conflicts, duels
]

IliadRelationType = Literal[
    # Combat & Conflict
    "FIGHTS",
    "KILLS",
    "WOUNDS",
    "DEFEATS",
    "CHALLENGES",

    # Divine Relations
    "FAVORS",           # Divine patronage
    "OPPOSES",          # Divine antagonism
    "INVOKES",          # Prayer/supplication
    "GRANTS_POWER",     # Divine blessing

    # Social Hierarchy
    "COMMANDS",
    "SERVES",
    "ALLIES_WITH",
    "RIVALS",

    # Kinship
    "FATHER_OF",
    "MOTHER_OF",
    "SON_OF",
    "MARRIED_TO",

    # Honor & Glory
    "DISHONORS",
    "AVENGES",
    "MOURNS",

    # Spatial/Temporal
    "LOCATED_IN",
    "POSSESSES",
    "PARTICIPATES_IN",
    "CAUSES",
]

ILIAD_VALIDATION_SCHEMA = [
    ("HERO", "FIGHTS", "HERO"),
    ("HERO", "KILLS", "HERO"),
    ("HERO", "KILLS", "MORTAL"),
    ("HERO", "WOUNDS", "HERO"),
    ("HERO", "COMMANDS", "ARMY"),
    ("HERO", "SERVES", "HERO"),
    ("HERO", "ALLIES_WITH", "HERO"),
    ("HERO", "RIVALS", "HERO"),
    ("HERO", "POSSESSES", "ARTIFACT"),
    ("HERO", "PARTICIPATES_IN", "BATTLE"),
    ("HERO", "LOCATED_IN", "LOCATION"),
    ("HERO", "INVOKES", "DEITY"),
    ("HERO", "AVENGES", "HERO"),
    ("HERO", "MOURNS", "HERO"),
    ("DEITY", "FAVORS", "HERO"),
    ("DEITY", "FAVORS", "ARMY"),
    ("DEITY", "OPPOSES", "HERO"),
    ("DEITY", "OPPOSES", "ARMY"),
    ("DEITY", "GRANTS_POWER", "HERO"),
    ("DEITY", "CAUSES", "BATTLE"),
    ("DEITY", "FATHER_OF", "HERO"),
    ("DEITY", "MOTHER_OF", "HERO"),
    ("DEITY", "MARRIED_TO", "DEITY"),
    ("DEITY", "LOCATED_IN", "LOCATION"),
    ("ARMY", "FIGHTS", "ARMY"),
    ("ARMY", "LOCATED_IN", "LOCATION"),
    ("BATTLE", "LOCATED_IN", "LOCATION"),
    ("PROPHECY", "CAUSES", "BATTLE"),
    ("HERO", "FATHER_OF", "HERO"),
    ("HERO", "MOTHER_OF", "HERO"),
    ("HERO", "SON_OF", "HERO"),
    ("HERO", "SON_OF", "DEITY"),
    ("HERO", "MARRIED_TO", "HERO"),
    ("HERO", "DISHONORS", "HERO"),
]


# =============================================================================
# CRIME AND PUNISHMENT SCHEMA - Psychological Realism
# =============================================================================
# Characteristics: Radial structure (Raskolnikov at center), internal conflict,
# moral/philosophical themes, dense psychological relationships

CrimeEntityType = Literal[
    "PROTAGONIST",     # Raskolnikov - the psychological center
    "CHARACTER",       # Other named individuals
    "PSYCHOLOGICAL_STATE",  # Guilt, fever, paranoia, redemption
    "LOCATION",        # St. Petersburg, the room, Siberia
    "INSTITUTION",     # Police, university, church
    "IDEA",            # Philosophical concepts (Übermensch theory, etc.)
    "EVENT",           # Murder, confession, trial
    "OBJECT",          # Axe, money, cross, letters
]

CrimeRelationType = Literal[
    # Psychological Relations
    "EXPERIENCES",       # Character → Psychological state
    "TRIGGERS",          # Event/Character → Psychological state
    "OBSESSES_OVER",
    "FEARS",
    "LOVES",
    "RESENTS",
    "SUSPECTS",

    # Moral/Philosophical
    "BELIEVES_IN",       # Character → Idea
    "REJECTS",
    "CONFESSES_TO",
    "REDEEMS",
    "CORRUPTS",
    "JUDGES",

    # Social Relations
    "FAMILY_OF",
    "FRIEND_OF",
    "LANDLORD_OF",
    "INVESTIGATES",
    "MANIPULATES",
    "SUPPORTS",
    "ABANDONS",

    # Narrative Actions
    "MURDERS",
    "WITNESSES",
    "CONCEALS",
    "REVEALS",
    "PAWNS",           # Financial desperation

    # Spatial
    "LIVES_IN",
    "VISITS",
    "FLEES_TO",
    "CONFINED_IN",
]

CRIME_VALIDATION_SCHEMA = [
    ("PROTAGONIST", "EXPERIENCES", "PSYCHOLOGICAL_STATE"),
    ("PROTAGONIST", "BELIEVES_IN", "IDEA"),
    ("PROTAGONIST", "REJECTS", "IDEA"),
    ("PROTAGONIST", "MURDERS", "CHARACTER"),
    ("PROTAGONIST", "LOVES", "CHARACTER"),
    ("PROTAGONIST", "FEARS", "CHARACTER"),
    ("PROTAGONIST", "CONFESSES_TO", "CHARACTER"),
    ("PROTAGONIST", "LIVES_IN", "LOCATION"),
    ("PROTAGONIST", "VISITS", "LOCATION"),
    ("PROTAGONIST", "FLEES_TO", "LOCATION"),
    ("PROTAGONIST", "OBSESSES_OVER", "EVENT"),
    ("PROTAGONIST", "OBSESSES_OVER", "OBJECT"),
    ("CHARACTER", "EXPERIENCES", "PSYCHOLOGICAL_STATE"),
    ("CHARACTER", "LOVES", "PROTAGONIST"),
    ("CHARACTER", "LOVES", "CHARACTER"),
    ("CHARACTER", "SUPPORTS", "PROTAGONIST"),
    ("CHARACTER", "INVESTIGATES", "PROTAGONIST"),
    ("CHARACTER", "SUSPECTS", "PROTAGONIST"),
    ("CHARACTER", "MANIPULATES", "CHARACTER"),
    ("CHARACTER", "FAMILY_OF", "PROTAGONIST"),
    ("CHARACTER", "FAMILY_OF", "CHARACTER"),
    ("CHARACTER", "FRIEND_OF", "PROTAGONIST"),
    ("CHARACTER", "FRIEND_OF", "CHARACTER"),
    ("CHARACTER", "LIVES_IN", "LOCATION"),
    ("CHARACTER", "REDEEMS", "PROTAGONIST"),
    ("CHARACTER", "JUDGES", "PROTAGONIST"),
    ("EVENT", "TRIGGERS", "PSYCHOLOGICAL_STATE"),
    ("EVENT", "LOCATED_IN", "LOCATION"),
    ("IDEA", "CORRUPTS", "PROTAGONIST"),
    ("INSTITUTION", "INVESTIGATES", "PROTAGONIST"),
    ("INSTITUTION", "CONFINED_IN", "LOCATION"),
    ("OBJECT", "TRIGGERS", "PSYCHOLOGICAL_STATE"),
    ("PROTAGONIST", "POSSESSES", "OBJECT"),
    ("PROTAGONIST", "CONCEALS", "OBJECT"),
]


# =============================================================================
# DUNE SCHEMA - Science Fiction Worldbuilding
# =============================================================================
# Characteristics: Multi-layered networks (political, religious, ecological),
# systems thinking, prescience, complex factions

DuneEntityType = Literal[
    "CHARACTER",       # Paul, Jessica, Leto, Baron
    "FACTION",         # Atreides, Harkonnen, Fremen, Bene Gesserit, Guild
    "LOCATION",        # Arrakis, Caladan, Giedi Prime
    "RESOURCE",        # Spice melange, water
    "TECHNOLOGY",      # Stillsuit, ornithopter, hunter-seeker
    "CREATURE",        # Sandworm, Shai-Hulud
    "CONCEPT",         # Kwisatz Haderach, prescience, jihad
    "RITUAL",          # Water of Life, spice agony
    "PROPHECY",        # Bene Gesserit predictions, Paul's visions
    "TITLE",           # Duke, Baron, Reverend Mother, Mahdi
]

DuneRelationType = Literal[
    # Political Relations
    "LEADS",
    "SERVES",
    "ALLIES_WITH",
    "BETRAYS",
    "OPPOSES",
    "RULES",
    "PLOTS_AGAINST",

    # Genetic/Breeding
    "PARENT_OF",
    "CHILD_OF",
    "BRED_BY",          # Bene Gesserit breeding program
    "ANCESTOR_OF",

    # Power & Control
    "CONTROLS",         # Faction → Resource/Location
    "DEPENDS_ON",       # Faction → Resource
    "MONOPOLIZES",
    "EXPLOITS",

    # Knowledge & Ability
    "POSSESSES_ABILITY",  # Character → Concept (prescience, Voice)
    "TRAINS_IN",
    "AWAKENS_TO",         # Paul → Kwisatz Haderach
    "PROPHESIES",

    # Ecological
    "INHABITS",
    "PRODUCES",          # Sandworm → Spice
    "TRANSFORMS",

    # Religious/Cultural
    "WORSHIPS",
    "FULFILLS",          # Character → Prophecy
    "PERFORMS",          # Character → Ritual
    "HOLDS_TITLE",

    # Conflict
    "ASSASSINATES",
    "WAGES_WAR",
    "DEFEATS",
]

DUNE_VALIDATION_SCHEMA = [
    ("CHARACTER", "LEADS", "FACTION"),
    ("CHARACTER", "SERVES", "FACTION"),
    ("CHARACTER", "SERVES", "CHARACTER"),
    ("CHARACTER", "ALLIES_WITH", "CHARACTER"),
    ("CHARACTER", "BETRAYS", "CHARACTER"),
    ("CHARACTER", "BETRAYS", "FACTION"),
    ("CHARACTER", "OPPOSES", "CHARACTER"),
    ("CHARACTER", "PARENT_OF", "CHARACTER"),
    ("CHARACTER", "CHILD_OF", "CHARACTER"),
    ("CHARACTER", "BRED_BY", "FACTION"),
    ("CHARACTER", "POSSESSES_ABILITY", "CONCEPT"),
    ("CHARACTER", "AWAKENS_TO", "CONCEPT"),
    ("CHARACTER", "PERFORMS", "RITUAL"),
    ("CHARACTER", "FULFILLS", "PROPHECY"),
    ("CHARACTER", "PROPHESIES", "PROPHECY"),
    ("CHARACTER", "HOLDS_TITLE", "TITLE"),
    ("CHARACTER", "ASSASSINATES", "CHARACTER"),
    ("CHARACTER", "RULES", "LOCATION"),
    ("CHARACTER", "INHABITS", "LOCATION"),
    ("FACTION", "CONTROLS", "RESOURCE"),
    ("FACTION", "CONTROLS", "LOCATION"),
    ("FACTION", "DEPENDS_ON", "RESOURCE"),
    ("FACTION", "MONOPOLIZES", "RESOURCE"),
    ("FACTION", "OPPOSES", "FACTION"),
    ("FACTION", "ALLIES_WITH", "FACTION"),
    ("FACTION", "PLOTS_AGAINST", "FACTION"),
    ("FACTION", "WAGES_WAR", "FACTION"),
    ("FACTION", "EXPLOITS", "LOCATION"),
    ("FACTION", "TRAINS_IN", "CONCEPT"),
    ("CREATURE", "INHABITS", "LOCATION"),
    ("CREATURE", "PRODUCES", "RESOURCE"),
    ("RESOURCE", "TRANSFORMS", "CHARACTER"),
    ("RITUAL", "TRANSFORMS", "CHARACTER"),
    ("PROPHECY", "INVOLVES", "CHARACTER"),
    ("TECHNOLOGY", "DEPENDS_ON", "RESOURCE"),
    ("LOCATION", "PRODUCES", "RESOURCE"),
]


# =============================================================================
# Schema Registry and Utilities
# =============================================================================

@dataclass
class LiterarySchema:
    """Container for a complete literary work schema."""
    name: str
    entity_types: type
    relation_types: type
    validation_schema: list
    description: str

    # Metadata for analysis
    primary_structure: str  # "hierarchical", "radial", "networked"
    narrative_focus: str    # "external_action", "internal_psychology", "systems"


SCHEMA_REGISTRY = {
    "iliad": LiterarySchema(
        name="The Iliad",
        entity_types=IliadEntityType,
        relation_types=IliadRelationType,
        validation_schema=ILIAD_VALIDATION_SCHEMA,
        description="Ancient Greek epic - honor, fate, divine intervention",
        primary_structure="hierarchical",
        narrative_focus="external_action",
    ),
    "crime": LiterarySchema(
        name="Crime and Punishment",
        entity_types=CrimeEntityType,
        relation_types=CrimeRelationType,
        validation_schema=CRIME_VALIDATION_SCHEMA,
        description="Russian psychological realism - guilt, redemption, moral philosophy",
        primary_structure="radial",
        narrative_focus="internal_psychology",
    ),
    "dune": LiterarySchema(
        name="Dune",
        entity_types=DuneEntityType,
        relation_types=DuneRelationType,
        validation_schema=DUNE_VALIDATION_SCHEMA,
        description="Science fiction worldbuilding - politics, ecology, prescience",
        primary_structure="networked",
        narrative_focus="systems",
    ),
}


def get_schema(work_key: str) -> LiterarySchema:
    """Retrieve schema by work key."""
    if work_key not in SCHEMA_REGISTRY:
        raise ValueError(f"Unknown work: {work_key}. Available: {list(SCHEMA_REGISTRY.keys())}")
    return SCHEMA_REGISTRY[work_key]


def get_entity_type_list(work_key: str) -> list[str]:
    """Get list of entity types for a work."""
    schema = get_schema(work_key)
    # Extract from Literal type
    return list(schema.entity_types.__args__)


def get_relation_type_list(work_key: str) -> list[str]:
    """Get list of relation types for a work."""
    schema = get_schema(work_key)
    return list(schema.relation_types.__args__)


# =============================================================================
# Open-Domain Extraction Hints (Soft Guidance)
# =============================================================================
# These are suggestions for open-domain extraction that don't constrain
# but help guide the LLM toward domain-relevant concepts

OPEN_DOMAIN_HINTS = {
    "iliad": {
        "entity_hints": [
            "Hero", "God", "Goddess", "Warrior", "King", "Army", "City",
            "Ship", "Weapon", "Armor", "Battle", "Prophecy"
        ],
        "relation_hints": [
            "fights", "kills", "commands", "serves", "favors", "opposes",
            "father_of", "mother_of", "married_to", "allies_with", "mourns"
        ],
    },
    "crime": {
        "entity_hints": [
            "Person", "Emotion", "Location", "Idea", "Event", "Object",
            "Institution", "Memory", "Dream", "Confession"
        ],
        "relation_hints": [
            "feels", "fears", "loves", "suspects", "confesses_to", "lives_in",
            "family_of", "friend_of", "investigates", "manipulates", "redeems"
        ],
    },
    "dune": {
        "entity_hints": [
            "Character", "House", "Faction", "Planet", "Resource", "Technology",
            "Creature", "Concept", "Prophecy", "Ritual", "Title"
        ],
        "relation_hints": [
            "leads", "serves", "controls", "depends_on", "betrays", "opposes",
            "parent_of", "prophesies", "possesses_ability", "rules", "inhabits"
        ],
    },
}


def get_open_domain_hints(work_key: str) -> dict:
    """Get soft guidance hints for open-domain extraction."""
    return OPEN_DOMAIN_HINTS.get(work_key, {"entity_hints": [], "relation_hints": []})
