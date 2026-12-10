"""Vocabulary pools for problem generation.

Each family provides type names with consistent morphology. The original
hand-curated 16 types per family are listed first (preserves Paper 4 / Phase 3
training-distribution feel for low-difficulty problems where pool size > demand).
Programmatic expansions follow, appending unique combinations of consonant
prefixes with family-specific rimes — extends pool size to ~60-300+ per family
so high-difficulty problems (e.g., L8 D3 needs 1 + 3*hop + distractor ≈ 70 types)
have headroom without verification failures from forced type-reuse.
"""

import random


# Hand-curated original 16 per family
_ORIGINAL_A = [
    "tumpus", "gorpus", "wumpus", "sterpus", "brimpus", "lempus",
    "numpus", "rompus", "dumpus", "vumpus", "jompus", "shumpus",
    "lorpus", "impus", "grimpus", "yumpus",
]
_ORIGINAL_B = [
    "blork", "snork", "glork", "plork", "trork", "grork",
    "flork", "drork", "skork", "brork", "stork", "frork",
    "klork", "prork", "splork", "crork",
]
_ORIGINAL_C = [
    "krell", "grell", "trell", "drell", "frell", "brell",
    "prell", "srell", "vrell", "wrell", "zrell", "nrell",
    "mrell", "jrell", "hrell", "rrell",
]
_ORIGINAL_D = [
    "driff", "griff", "bliff", "pliff", "triff", "gliff",
    "friff", "briff", "skiff", "priff", "stiff", "criff",
    "sniff", "kliff", "spliff", "wriff",
]
_ORIGINAL_E = [
    "daff", "jome", "ploff", "velm", "tring", "borp",
    "zelm", "moff", "snorf", "glimp", "drant", "quilb",
    "fent", "hask", "norb", "pilk",
]


# Consonant prefix set for programmatic expansion. Restricted to
# single-letter prefixes so that programmatic types (e.g., "humpus",
# "kork", "drell") tokenize similarly to the hand-curated originals
# (~2-3 BPE tokens). Earlier experiments with 2- and 3-letter clusters
# ("splumpus", "scrumpus") tokenized to 4-5 BPE tokens, bloating L8+
# prompts past max_question_len=240 and causing left-truncation that
# stripped chain context — see L8 first-attempt diagnosis (2026-05-06).
_ALL_PREFIXES = ["b", "d", "f", "g", "h", "j", "k", "l", "m",
                 "n", "p", "r", "s", "t", "v", "w", "y", "z"]  # 18


def _expand(originals: list[str], rimes: list[str]) -> list[str]:
    """Return originals + (prefix × rime - originals) — preserves original order
    at the front, appends unique programmatic combinations after.
    """
    seen = set(originals)
    out = list(originals)
    for r in rimes:
        for p in _ALL_PREFIXES:
            w = p + r
            if w and w not in seen:
                seen.add(w)
                out.append(w)
    return out


# Programmatic expansion. Rimes chosen so plurals stay morphologically consistent.
VOCAB_FAMILIES = {
    "A": {
        "types": _expand(_ORIGINAL_A,
                         ["umpus", "orpus", "ompus", "impus", "empus", "erpus"]),
        "plural": lambda w: w + "es",  # tumpus -> tumpuses
    },
    "B": {
        "types": _expand(_ORIGINAL_B, ["ork", "ark", "irk", "urk", "erk"]),
        "plural": lambda w: w + "s",
    },
    "C": {
        "types": _expand(_ORIGINAL_C, ["rell", "rall", "roll", "rull", "rill"]),
        "plural": lambda w: w + "s",
    },
    "D": {
        "types": _expand(_ORIGINAL_D, ["iff", "uff", "off", "aff", "eff"]),
        "plural": lambda w: w + "s",
    },
    "E": {
        "types": _expand(_ORIGINAL_E,
                         ["arf", "elm", "ent", "imp", "orf", "ask",
                          "ome", "ilk", "orb", "alm"]),
        "plural": lambda w: w + "s",
    },
}

# Properties — English adjectives, grouped by ProntoQA families
PROPERTY_FAMILIES = [
    ["blue", "red", "brown", "orange"],
    ["small", "large"],
    ["metallic", "wooden", "luminous", "liquid"],
    ["transparent", "opaque"],
    ["nervous", "happy", "feisty", "shy"],
    ["bright", "dull"],
    ["sweet", "sour", "spicy", "bitter"],
    ["floral", "fruity", "earthy"],
    ["hot", "cold", "temperate"],
    ["kind", "mean", "angry", "aggressive"],
]

ALL_PROPERTIES = [p for family in PROPERTY_FAMILIES for p in family]

# Entity names
ENTITY_NAMES = ["Alex", "Rex", "Fae", "Max", "Polly", "Wren", "Sam", "Pip", "Nox", "Sally"]

# Transitive relations (for C4 tasks)
TRANSITIVE_RELATIONS = ["bigger", "taller", "faster", "older", "heavier"]


def sample_types(rng: random.Random, family: str, n: int) -> list[str]:
    """Sample n unique type names from a vocabulary family."""
    pool = VOCAB_FAMILIES[family]["types"]
    return rng.sample(pool, min(n, len(pool)))


def pluralize(word: str, family: str) -> str:
    """Get plural form of a type name."""
    return VOCAB_FAMILIES[family]["plural"](word)


def sample_properties(rng: random.Random, n: int, exclude: set[str] | None = None) -> list[str]:
    """Sample n unique properties, optionally excluding some."""
    pool = [p for p in ALL_PROPERTIES if not exclude or p not in exclude]
    return rng.sample(pool, min(n, len(pool)))


def sample_entity_name(rng: random.Random) -> str:
    """Sample an entity name."""
    return rng.choice(ENTITY_NAMES)
