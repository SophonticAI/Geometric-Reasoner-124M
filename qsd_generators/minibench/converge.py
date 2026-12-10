"""Convergent reasoning task generators (C1–C4)."""

import random
from .types import Problem
from .vocabulary import (
    sample_types, sample_properties, sample_entity_name,
    pluralize, VOCAB_FAMILIES, TRANSITIVE_RELATIONS, ENTITY_NAMES,
)
from .surface import (
    render_isa, render_property, render_property_inheritance,
    render_conditional, render_transitive, render_entity_declaration,
    render_question, render_transitive_question, shuffle_premises,
    render_chain_step, render_conclusion,
)
from .verify import verify_problem


def _build_distractor_premises(
    chain_types: list[str],
    distractor_types: list[str],
    used_props: set[str],
    family: str,
    rng: random.Random,
    distractor_density: int,
) -> tuple[list[str], list[str]]:
    """Build distractor is-a and property premises branching off chain types.

    Returns (distractor_isa_premises, distractor_prop_premises).
    """
    isa_premises: list[str] = []
    prop_premises: list[str] = []

    if not distractor_types or distractor_density == 0:
        return isa_premises, prop_premises

    # Distribute distractor types across chain types (except terminal)
    assignable = chain_types[:-1] if len(chain_types) > 1 else chain_types
    dt_idx = 0

    for chain_t in assignable:
        if dt_idx >= len(distractor_types):
            break
        # Each chain type gets 1-2 distractor branches
        n_branches = min(rng.randint(1, 2), len(distractor_types) - dt_idx)
        for _ in range(n_branches):
            dt = distractor_types[dt_idx]
            dt_idx += 1
            isa_premises.append(render_isa(chain_t, dt, family, rng))

            # Give the distractor type a property
            props = sample_properties(rng, 1, exclude=used_props)
            if props:
                negated = rng.choice([True, False])
                prop_premises.append(render_property(dt, props[0], negated, family, rng))
                used_props.add(props[0])

    # Use remaining distractor types for longer distractor chains
    while dt_idx < len(distractor_types) - 1:
        src = distractor_types[dt_idx]
        tgt = distractor_types[dt_idx + 1]
        isa_premises.append(render_isa(src, tgt, family, rng))
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            negated = rng.choice([True, False])
            prop_premises.append(render_property(tgt, props[0], negated, family, rng))
            used_props.add(props[0])
        dt_idx += 2

    return isa_premises, prop_premises


def generate_c1(
    hop_count: int = 3,
    distractor_density: int = 5,
    vocab_family: str = "A",
    entity_mode: str = "dual",
    premise_order: str = "shuffled",
    negation: bool = False,
    seed: int | None = None,
    problem_id: str = "c1-000",
) -> Problem:
    """Generate a C1 problem: is-a chain (ProntoQA-style).

    The entity is declared as a type at the start of the chain.
    Each hop is a simple type subsumption: "Every X is a Y."
    The terminal type has a property. The question asks about that property.
    """
    rng = random.Random(seed)

    # Sample types: chain + distractors + optional entity distractor type
    n_chain = hop_count + 1
    n_distractor = distractor_density
    extra = 1 if entity_mode == "dual" else 0
    all_types = sample_types(rng, vocab_family, n_chain + n_distractor + extra)

    chain_types = all_types[:n_chain]
    distractor_types = all_types[n_chain:n_chain + n_distractor]
    entity_distractor = all_types[-1] if entity_mode == "dual" else None

    entity_name = sample_entity_name(rng)

    # Terminal property
    terminal_prop = sample_properties(rng, 1)[0]
    used_props = {terminal_prop}

    # Chain premises: each pair linked by is-a
    chain_premises = []
    for i in range(hop_count):
        chain_premises.append(render_isa(chain_types[i], chain_types[i + 1], vocab_family, rng))

    # Terminal property premise
    terminal_premise = render_property(chain_types[-1], terminal_prop, negation, vocab_family, rng)

    # Non-terminal chain type properties (distractors on chain types)
    chain_prop_premises = []
    for i in range(hop_count):
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            neg = rng.choice([True, False])
            chain_prop_premises.append(render_property(chain_types[i], props[0], neg, vocab_family, rng))
            used_props.add(props[0])

    # Distractor premises
    dist_isa, dist_prop = _build_distractor_premises(
        chain_types, distractor_types, used_props, vocab_family, rng, distractor_density
    )

    # Entity distractor branch
    entity_dist_premises = []
    if entity_distractor:
        entity_dist_premises.append(render_isa(entity_distractor, rng.choice(distractor_types) if distractor_types else chain_types[-1], vocab_family, rng))
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            entity_dist_premises.append(render_property(entity_distractor, props[0], rng.choice([True, False]), vocab_family, rng))

    # Assemble all non-entity, non-question premises
    all_premises = chain_premises + [terminal_premise] + chain_prop_premises + dist_isa + dist_prop + entity_dist_premises

    # Entity declarations
    entity_decls = []
    if entity_mode == "dual" and entity_distractor:
        entity_decls.append(render_entity_declaration(entity_name, entity_distractor))
    entity_decls.append(render_entity_declaration(entity_name, chain_types[0]))

    # Question
    negated_question = rng.choice([True, False])
    question = render_question(entity_name, terminal_prop, negated_question)

    # Expected answer
    # Property is negated if `negation` is True (terminal says "not X")
    # Question is negated if negated_question is True
    prop_positive = not negation
    if negated_question:
        expected = "True" if not prop_positive else "False"
    else:
        expected = "True" if prop_positive else "False"

    # Arrange premises
    ordered = shuffle_premises(all_premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    # Proof chain
    proof_chain = []
    proof_chain.append(render_chain_step(entity_name, chain_types[0],
                       f"{pluralize(chain_types[0], vocab_family).capitalize()} are {pluralize(chain_types[1], vocab_family)}."))
    for i in range(1, hop_count):
        proof_chain.append(render_chain_step(entity_name, chain_types[i],
                           f"{pluralize(chain_types[i], vocab_family).capitalize()} are {pluralize(chain_types[i+1], vocab_family)}."))
    # Terminal
    neg_str = "not " if negation else ""
    proof_chain.append(f"{entity_name} is a {chain_types[-1]}. {pluralize(chain_types[-1], vocab_family).capitalize()} are {neg_str}{terminal_prop}.")
    proof_chain.append(render_conclusion(entity_name, terminal_prop, negation))

    problem = Problem(
        id=problem_id,
        prompt=prompt,
        expected=expected,
        proof_chain=proof_chain,
        metadata={
            "task_type": "C1",
            "hop_count": hop_count,
            "distractor_density": distractor_density,
            "vocab_family": vocab_family,
            "entity_mode": entity_mode,
            "premise_order": premise_order,
            "negation": negation,
            "seed": seed,
        },
    )

    # Verify
    if not verify_problem(prompt, expected):
        # This should not happen if generator logic is correct — flag it
        problem.metadata["verification_failed"] = True

    return problem


def generate_c2(
    hop_count: int = 3,
    distractor_density: int = 5,
    vocab_family: str = "A",
    entity_mode: str = "dual",
    premise_order: str = "shuffled",
    negation: bool = False,
    seed: int | None = None,
    problem_id: str = "c2-000",
) -> Problem:
    """Generate a C2 problem: property inheritance.

    One hop in the chain is mediated by a property:
    "Every X is cold. Every cold X is a Y." (equivalently split across two premises)
    """
    rng = random.Random(seed)

    n_chain = hop_count + 1
    n_distractor = distractor_density
    extra = 1 if entity_mode == "dual" else 0
    all_types = sample_types(rng, vocab_family, n_chain + n_distractor + extra)

    chain_types = all_types[:n_chain]
    distractor_types = all_types[n_chain:n_chain + n_distractor]
    entity_distractor = all_types[-1] if entity_mode == "dual" else None
    entity_name = sample_entity_name(rng)

    terminal_prop = sample_properties(rng, 1)[0]
    used_props = {terminal_prop}

    # Pick which hop (0-indexed) to make property-inheritance
    pi_hop = rng.randint(0, hop_count - 1)
    pi_prop = sample_properties(rng, 1, exclude=used_props)[0]
    used_props.add(pi_prop)

    # Build chain premises
    # C2 now subsumes old C3: randomly choose between property_inheritance
    # syntax ("Every cold tumpus is a gorpus") and conditional syntax
    # ("If a tumpus is cold then it is a gorpus"). Same reasoning operation,
    # different surface form — tests format generalization.
    use_conditional_syntax = rng.choice([True, False])

    chain_premises = []
    for i in range(hop_count):
        if i == pi_hop:
            # Property assignment: "Every <chain_types[i]> is <pi_prop>"
            chain_premises.append(render_property(chain_types[i], pi_prop, False, vocab_family, rng))
            # Property-mediated hop (random syntax)
            if use_conditional_syntax:
                chain_premises.append(render_conditional(chain_types[i], pi_prop, chain_types[i + 1], vocab_family, rng))
            else:
                chain_premises.append(render_property_inheritance(chain_types[i], pi_prop, chain_types[i + 1], vocab_family, rng))
        else:
            chain_premises.append(render_isa(chain_types[i], chain_types[i + 1], vocab_family, rng))

    # Terminal property
    terminal_premise = render_property(chain_types[-1], terminal_prop, negation, vocab_family, rng)

    # Chain type properties (non-terminal, non-pi)
    chain_prop_premises = []
    for i in range(hop_count):
        if i == pi_hop:
            continue
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            chain_prop_premises.append(render_property(chain_types[i], props[0], rng.choice([True, False]), vocab_family, rng))
            used_props.add(props[0])

    # Distractors
    dist_isa, dist_prop = _build_distractor_premises(
        chain_types, distractor_types, used_props, vocab_family, rng, distractor_density
    )

    entity_dist_premises = []
    if entity_distractor:
        target = rng.choice(distractor_types) if distractor_types else chain_types[-1]
        entity_dist_premises.append(render_isa(entity_distractor, target, vocab_family, rng))
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            entity_dist_premises.append(render_property(entity_distractor, props[0], rng.choice([True, False]), vocab_family, rng))

    all_premises = chain_premises + [terminal_premise] + chain_prop_premises + dist_isa + dist_prop + entity_dist_premises

    entity_decls = []
    if entity_mode == "dual" and entity_distractor:
        entity_decls.append(render_entity_declaration(entity_name, entity_distractor))
    entity_decls.append(render_entity_declaration(entity_name, chain_types[0]))

    negated_question = rng.choice([True, False])
    question = render_question(entity_name, terminal_prop, negated_question)

    prop_positive = not negation
    if negated_question:
        expected = "True" if not prop_positive else "False"
    else:
        expected = "True" if prop_positive else "False"

    ordered = shuffle_premises(all_premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    # Proof chain
    proof_chain = []
    for i in range(hop_count):
        if i == pi_hop:
            proof_chain.append(f"{entity_name} is a {chain_types[i]}. Every {chain_types[i]} is {pi_prop}.")
            if use_conditional_syntax:
                proof_chain.append(f"{entity_name} is {pi_prop}. If a {chain_types[i]} is {pi_prop} then it is a {chain_types[i+1]}.")
            else:
                proof_chain.append(f"{entity_name} is {pi_prop}. Every {pi_prop} {chain_types[i]} is a {chain_types[i+1]}.")
        else:
            proof_chain.append(render_chain_step(entity_name, chain_types[i],
                               f"{pluralize(chain_types[i], vocab_family).capitalize()} are {pluralize(chain_types[i+1], vocab_family)}."))
    neg_str = "not " if negation else ""
    proof_chain.append(f"{entity_name} is a {chain_types[-1]}. {pluralize(chain_types[-1], vocab_family).capitalize()} are {neg_str}{terminal_prop}.")
    proof_chain.append(render_conclusion(entity_name, terminal_prop, negation))

    problem = Problem(
        id=problem_id, prompt=prompt, expected=expected, proof_chain=proof_chain,
        metadata={
            "task_type": "C2", "hop_count": hop_count,
            "distractor_density": distractor_density, "vocab_family": vocab_family,
            "entity_mode": entity_mode, "premise_order": premise_order,
            "negation": negation, "seed": seed, "pi_hop": pi_hop,
            "conditional_syntax": use_conditional_syntax,
        },
    )
    if not verify_problem(prompt, expected):
        problem.metadata["verification_failed"] = True
    return problem


def generate_c3(
    hop_count: int = 3,
    distractor_density: int = 5,
    vocab_family: str = "A",
    entity_mode: str = "dual",
    premise_order: str = "shuffled",
    negation: bool = False,
    seed: int | None = None,
    problem_id: str = "c3-000",
) -> Problem:
    """Generate a C3 problem: conditional chain.

    One hop uses "If a X is <prop> then it is a Y." syntax.
    """
    rng = random.Random(seed)

    n_chain = hop_count + 1
    n_distractor = distractor_density
    extra = 1 if entity_mode == "dual" else 0
    all_types = sample_types(rng, vocab_family, n_chain + n_distractor + extra)

    chain_types = all_types[:n_chain]
    distractor_types = all_types[n_chain:n_chain + n_distractor]
    entity_distractor = all_types[-1] if entity_mode == "dual" else None
    entity_name = sample_entity_name(rng)

    terminal_prop = sample_properties(rng, 1)[0]
    used_props = {terminal_prop}

    # Pick which hop to make conditional
    cond_hop = rng.randint(0, hop_count - 1)
    cond_prop = sample_properties(rng, 1, exclude=used_props)[0]
    used_props.add(cond_prop)

    chain_premises = []
    for i in range(hop_count):
        if i == cond_hop:
            # Property assignment + conditional
            chain_premises.append(render_property(chain_types[i], cond_prop, False, vocab_family, rng))
            chain_premises.append(render_conditional(chain_types[i], cond_prop, chain_types[i + 1], vocab_family, rng))
        else:
            chain_premises.append(render_isa(chain_types[i], chain_types[i + 1], vocab_family, rng))

    terminal_premise = render_property(chain_types[-1], terminal_prop, negation, vocab_family, rng)

    chain_prop_premises = []
    for i in range(hop_count):
        if i == cond_hop:
            continue
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            chain_prop_premises.append(render_property(chain_types[i], props[0], rng.choice([True, False]), vocab_family, rng))
            used_props.add(props[0])

    dist_isa, dist_prop = _build_distractor_premises(
        chain_types, distractor_types, used_props, vocab_family, rng, distractor_density
    )

    entity_dist_premises = []
    if entity_distractor:
        target = rng.choice(distractor_types) if distractor_types else chain_types[-1]
        entity_dist_premises.append(render_isa(entity_distractor, target, vocab_family, rng))
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            entity_dist_premises.append(render_property(entity_distractor, props[0], rng.choice([True, False]), vocab_family, rng))

    all_premises = chain_premises + [terminal_premise] + chain_prop_premises + dist_isa + dist_prop + entity_dist_premises

    entity_decls = []
    if entity_mode == "dual" and entity_distractor:
        entity_decls.append(render_entity_declaration(entity_name, entity_distractor))
    entity_decls.append(render_entity_declaration(entity_name, chain_types[0]))

    negated_question = rng.choice([True, False])
    question = render_question(entity_name, terminal_prop, negated_question)

    prop_positive = not negation
    expected = ("True" if not prop_positive else "False") if negated_question else ("True" if prop_positive else "False")

    ordered = shuffle_premises(all_premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    proof_chain = []
    for i in range(hop_count):
        if i == cond_hop:
            proof_chain.append(f"{entity_name} is a {chain_types[i]}. Every {chain_types[i]} is {cond_prop}.")
            proof_chain.append(f"{entity_name} is {cond_prop}. If a {chain_types[i]} is {cond_prop} then it is a {chain_types[i+1]}.")
        else:
            proof_chain.append(render_chain_step(entity_name, chain_types[i],
                               f"{pluralize(chain_types[i], vocab_family).capitalize()} are {pluralize(chain_types[i+1], vocab_family)}."))
    neg_str = "not " if negation else ""
    proof_chain.append(f"{entity_name} is a {chain_types[-1]}. {pluralize(chain_types[-1], vocab_family).capitalize()} are {neg_str}{terminal_prop}.")
    proof_chain.append(render_conclusion(entity_name, terminal_prop, negation))

    problem = Problem(
        id=problem_id, prompt=prompt, expected=expected, proof_chain=proof_chain,
        metadata={
            "task_type": "C3", "hop_count": hop_count,
            "distractor_density": distractor_density, "vocab_family": vocab_family,
            "entity_mode": entity_mode, "premise_order": premise_order,
            "negation": negation, "seed": seed, "cond_hop": cond_hop,
        },
    )
    if not verify_problem(prompt, expected):
        problem.metadata["verification_failed"] = True
    return problem


def generate_c4(
    hop_count: int = 3,
    distractor_density: int = 3,
    vocab_family: str = "A",
    premise_order: str = "shuffled",
    seed: int | None = None,
    problem_id: str = "c4-000",
) -> Problem:
    """Generate a C4 problem: transitive relation.

    A chain of comparative relations: A > B > C > ...
    Question: "True or false: entity1 is bigger than entity2."
    """
    rng = random.Random(seed)

    n_chain = hop_count + 1
    n_distractor = distractor_density
    all_types = sample_types(rng, vocab_family, n_chain + n_distractor)

    chain_types = all_types[:n_chain]
    distractor_types = all_types[n_chain:]

    # Two entity names
    names = rng.sample(ENTITY_NAMES, 2)
    entity1, entity2 = names[0], names[1]

    relation = rng.choice(TRANSITIVE_RELATIONS)

    # Chain: chain_types[0] > chain_types[1] > ... > chain_types[-1]
    chain_premises = []
    for i in range(hop_count):
        chain_premises.append(render_transitive(chain_types[i], chain_types[i + 1], relation, vocab_family, rng))

    # Distractor transitive premises
    dist_premises = []
    used_props = set()
    for dt in distractor_types:
        # Add a distractor property
        props = sample_properties(rng, 1, exclude=used_props)
        if props:
            dist_premises.append(render_property(dt, props[0], rng.choice([True, False]), vocab_family, rng))
            used_props.add(props[0])

    # Decide answer: True or False (50/50)
    answer_true = rng.choice([True, False])
    if answer_true:
        # entity1's type > entity2's type in the chain
        e1_type = chain_types[0]
        e2_type = chain_types[-1]
    else:
        # Reverse: entity2's type > entity1's type
        e1_type = chain_types[-1]
        e2_type = chain_types[0]

    entity_decls = [
        render_entity_declaration(entity1, e1_type),
        render_entity_declaration(entity2, e2_type),
    ]

    question = render_transitive_question(entity1, entity2, relation)
    expected = "True" if answer_true else "False"

    all_premises = chain_premises + dist_premises
    ordered = shuffle_premises(all_premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    # Proof chain
    proof_chain = []
    if answer_true:
        for i in range(hop_count):
            proof_chain.append(f"{pluralize(chain_types[i], vocab_family).capitalize()} are {relation} than {pluralize(chain_types[i+1], vocab_family)}.")
        proof_chain.append(f"{entity1} is a {e1_type}. {entity2} is a {e2_type}. {entity1} is {relation} than {entity2}.")
    else:
        proof_chain.append(f"{entity1} is a {e1_type}. {entity2} is a {e2_type}. {e2_type} is {relation} than {e1_type} (reversed). {entity1} is not {relation} than {entity2}.")

    problem = Problem(
        id=problem_id, prompt=prompt, expected=expected, proof_chain=proof_chain,
        metadata={
            "task_type": "C4", "hop_count": hop_count,
            "distractor_density": distractor_density, "vocab_family": vocab_family,
            "premise_order": premise_order, "relation": relation,
            "seed": seed,
        },
    )
    if not verify_problem(prompt, expected):
        problem.metadata["verification_failed"] = True
    return problem
