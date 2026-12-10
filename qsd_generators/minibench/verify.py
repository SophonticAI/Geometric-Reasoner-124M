"""Symbolic verification — proves each problem has exactly one correct answer."""

import re
from .vocabulary import ALL_PROPERTIES

_PROPERTY_SET = {p.lower() for p in ALL_PROPERTIES}


def parse_premises(prompt: str) -> tuple[dict, dict, dict, dict, list[tuple[str, str]], str, str]:
    """Parse a natural-language prompt into a logical knowledge base.

    Returns:
        is_a: dict mapping type -> set of types it is-a
        has_prop: dict mapping type -> set of (property, positive:bool)
        conditionals: dict mapping (type, property) -> target_type
        prop_inheritance: dict mapping (type, property) -> target_type
        entity_types: list of (entity_name, type) declarations
        question_entity: the entity being asked about
        question_property: the property being asked about (with 'not ' prefix if negated)
        intersection_props: dict mapping (type_a, type_b) -> [(property, positive:bool)]
    """
    is_a: dict[str, set[str]] = {}
    has_prop: dict[str, set[tuple[str, bool]]] = {}
    conditionals: dict[tuple[str, str], str] = {}
    prop_inheritance: dict[tuple[str, str], str] = {}
    entity_types: list[tuple[str, str]] = []
    transitive: dict[str, list[tuple[str, str]]] = {}  # relation -> [(bigger, smaller)]
    intersection_props: dict[tuple[str, str], list[tuple[str, bool]]] = {}

    question_entity = ""
    question_property = ""
    question_relation = ""
    question_entity2 = ""

    sentences = [s.strip() for s in prompt.replace("\n", " ").split(".") if s.strip()]

    for sent in sentences:
        # Intersection property: "Every thing that is both a X and a Y is [not] Z"
        m = re.match(r"Every thing that is both an? (\w+) and an? (\w+) is (not )?(\w+)$", sent)
        if m:
            negated = m.group(3) is not None
            intersection_props.setdefault((m.group(1), m.group(2)), []).append(
                (m.group(4), not negated))
            continue

        # Intersection property (plural): "Things that are both Xs and Ys are [not] Z"
        m = re.match(r"Things that are both (\w+) and (\w+) are (not )?(\w+)$", sent)
        if m:
            type_a = _singularize(m.group(1).lower())
            type_b = _singularize(m.group(2).lower())
            negated = m.group(3) is not None
            intersection_props.setdefault((type_a, type_b), []).append(
                (m.group(4), not negated))
            continue

        # Question
        m = re.match(r"True or false: (\w+) is (not )?(\w+)$", sent)
        if m:
            question_entity = m.group(1)
            neg = "not " if m.group(2) else ""
            question_property = neg + m.group(3)
            continue

        # Transitive question: "True or false: X is bigger than Y"
        m = re.match(r"True or false: (\w+) is (\w+) than (\w+)$", sent)
        if m:
            question_entity = m.group(1)
            question_relation = m.group(2)
            question_entity2 = m.group(3)
            continue

        # Entity declaration: "Alex is a tumpus"
        m = re.match(r"(\w+) is an? (\w+)$", sent)
        if m and m.group(1)[0].isupper() and m.group(1) not in ("Each", "Every", "If"):
            entity_types.append((m.group(1), m.group(2)))
            continue

        # Conditional: "If a tumpus is cold then it is a gorpus"
        m = re.match(r"If an? (\w+) is (\w+) then it is an? (\w+)$", sent)
        if m:
            conditionals[(m.group(1), m.group(2))] = m.group(3)
            continue

        # Property inheritance: "Every cold tumpus is a gorpus"
        m = re.match(r"Every (\w+) (\w+) is an? (\w+)$", sent)
        if m:
            prop_inheritance[(m.group(2), m.group(1))] = m.group(3)
            continue

        # Is-a (plural): "Tumpuses are gorpuses" vs property "Tumpuses are happy"
        m = re.match(r"(\w+) are (\w+)$", sent)
        if m:
            subj = m.group(1).lower()
            obj = m.group(2)
            if obj.lower() in _PROPERTY_SET:
                # It's a property assignment: "Tumpuses are happy"
                has_prop.setdefault(subj, set()).add((obj, True))
            else:
                is_a.setdefault(subj, set()).add(obj.lower())
            continue

        # Is-a (each/every): "Each tumpus is a gorpus" or "Every tumpus is a gorpus"
        m = re.match(r"(?:Each|Every) (\w+) is an? (\w+)$", sent)
        if m:
            is_a.setdefault(m.group(1), set()).add(m.group(2))
            continue

        # Property (plural negated): "Tumpuses are not happy"
        m = re.match(r"(\w+) are not (\w+)$", sent)
        if m:
            subj = m.group(1).lower()
            prop = m.group(2)
            has_prop.setdefault(subj, set()).add((prop, False))
            continue

        # Property (every): "Every tumpus is happy" or "Every tumpus is not happy"
        m = re.match(r"Every (\w+) is (not )?(\w+)$", sent)
        if m:
            negated = m.group(2) is not None
            has_prop.setdefault(m.group(1), set()).add((m.group(3), not negated))
            continue

        # Transitive: "Tumpuses are bigger than gorpuses"
        m = re.match(r"(\w+) are (\w+) than (\w+)$", sent)
        if m:
            subj = m.group(1).lower()
            rel = m.group(2)
            obj = m.group(3).lower()
            transitive.setdefault(rel, []).append((subj, obj))
            continue

    return is_a, has_prop, conditionals, prop_inheritance, entity_types, \
           question_entity, question_property, question_relation, question_entity2, \
           transitive, intersection_props


def verify_problem(prompt: str, expected: str) -> bool:
    """Verify that the expected answer is correct by symbolic derivation.

    Returns True if the symbolically-derived answer matches expected.
    """
    is_a, has_prop, conditionals, prop_inheritance, entity_types, \
        q_entity, q_property, q_relation, q_entity2, \
        transitive, intersection = parse_premises(prompt)

    # Handle transitive relation questions
    if q_relation and q_entity2:
        return _verify_transitive(q_entity, q_entity2, q_relation,
                                  entity_types, transitive, expected)

    # Forward-chain to find all types the entity belongs to
    entity_type_set: set[str] = set()
    entity_props: dict[str, bool] = {}  # property -> positive?

    for name, typ in entity_types:
        if name == q_entity:
            entity_type_set.add(typ)

    # BFS to find all reachable types
    frontier = list(entity_type_set)
    visited = set(entity_type_set)

    while frontier:
        current = frontier.pop(0)

        # Collect properties of current type
        # Check both singular and plural forms
        for type_key in [current, current + "s", current + "es"]:
            if type_key in has_prop:
                for prop, positive in has_prop[type_key]:
                    if prop not in entity_props:
                        entity_props[prop] = positive

        # Follow is-a links
        for type_key in [current, current + "s", current + "es"]:
            if type_key in is_a:
                for target in is_a[type_key]:
                    # target might be plural — normalize
                    target_singular = target.rstrip("s")
                    if target_singular.endswith("e") and target.endswith("es"):
                        target_singular = target[:-2]  # tumpuses -> tumpus
                    for t in [target, target_singular]:
                        if t not in visited:
                            visited.add(t)
                            frontier.append(t)

        # Check conditionals
        for (cond_type, cond_prop), target_type in conditionals.items():
            if current == cond_type and entity_props.get(cond_prop, False):
                if target_type not in visited:
                    visited.add(target_type)
                    frontier.append(target_type)

        # Check property inheritance
        for (pi_type, pi_prop), target_type in prop_inheritance.items():
            if current == pi_type and entity_props.get(pi_prop, False):
                if target_type not in visited:
                    visited.add(target_type)
                    frontier.append(target_type)

    # Apply intersection rules — these OVERRIDE individual property derivations.
    # Used by D2 (competing chains): when entity is both type_a and type_b,
    # the intersection premise resolves conflicting individual chain conclusions.
    def _type_in_visited(t: str) -> bool:
        """Check if a type (any form) is in the visited set."""
        for form in [t, t + "s", t + "es"]:
            if form in visited:
                return True
        # Also check singularized forms of visited members
        for v in visited:
            if _singularize(v) == t:
                return True
        return False

    for (type_a, type_b), props in intersection.items():
        if _type_in_visited(type_a) and _type_in_visited(type_b):
            for prop, positive in props:
                entity_props[prop] = positive  # Override individual derivations

    # Determine answer
    q_negated = q_property.startswith("not ")
    q_prop = q_property[4:] if q_negated else q_property

    if q_prop in entity_props:
        prop_positive = entity_props[q_prop]
        if q_negated:
            derived_answer = "True" if not prop_positive else "False"
        else:
            derived_answer = "True" if prop_positive else "False"
    else:
        # Property not found — under closed-world assumption, it's false
        derived_answer = "True" if q_negated else "False"

    return derived_answer == expected


def _verify_transitive(entity1: str, entity2: str, relation: str,
                       entity_types: list[tuple[str, str]],
                       transitive: dict[str, list[tuple[str, str]]],
                       expected: str) -> bool:
    """Verify a transitive relation question."""
    # Find entity types
    e1_types = {typ for name, typ in entity_types if name == entity1}
    e2_types = {typ for name, typ in entity_types if name == entity2}

    if relation not in transitive:
        return expected == "False"

    # Build transitive closure
    pairs = transitive[relation]
    # Normalize: strip plural suffixes for matching
    greater: dict[str, set[str]] = {}
    for bigger, smaller in pairs:
        bigger_s = _singularize(bigger)
        smaller_s = _singularize(smaller)
        greater.setdefault(bigger_s, set()).add(smaller_s)

    # Transitive closure via Floyd-Warshall on types
    all_types = set()
    for b, s_set in greater.items():
        all_types.add(b)
        all_types.update(s_set)

    # Repeatedly extend until stable
    changed = True
    while changed:
        changed = False
        for a in list(all_types):
            if a not in greater:
                continue
            for b in list(greater.get(a, set())):
                for c in list(greater.get(b, set())):
                    if c not in greater.get(a, set()):
                        greater.setdefault(a, set()).add(c)
                        changed = True

    # Check if any e1_type > any e2_type
    for t1 in e1_types:
        for t2 in e2_types:
            if t2 in greater.get(t1, set()):
                return expected == "True"

    return expected == "False"


def _singularize(word: str) -> str:
    """Simple singularization for type names."""
    if word.endswith("es") and len(word) > 3:
        candidate = word[:-2]
        return candidate
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word
