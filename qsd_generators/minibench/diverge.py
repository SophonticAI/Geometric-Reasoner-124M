"""Divergent reasoning task generators (D1–D3).

Theoretical basis (MINI_BENCH_RATIONALE §5):
  "a pure chain-following strategy must be insufficient for correct answers"
  "the model must evaluate competing paths, weigh alternatives, or determine
   which of several available chains is relevant to the query"

Each divergent task requires the model to process MULTIPLE chains and make
a determination that cannot be made from any single chain alone.

D1: Query-dependent selection — two branches, question determines which matters.
D2: Competing chains — both chains fire, reach same property with opposite
    polarity. An intersection premise resolves the conflict.
D3: Exhaustive search — 3+ branches, answer requires checking all branches
    to verify presence (True) or absence (False) of the queried property.
"""

import random
from .types import Problem
from .vocabulary import (
    sample_types, sample_properties, sample_entity_name,
    pluralize, VOCAB_FAMILIES,
)
from .surface import (
    render_isa, render_property, render_intersection_property,
    render_entity_declaration, render_question, shuffle_premises,
    render_conclusion,
)
from .verify import verify_problem


def generate_d1(
    hop_count: int = 2,
    distractor_density: int = 3,
    vocab_family: str = "A",
    entity_mode: str = "single",
    premise_order: str = "shuffled",
    seed: int | None = None,
    problem_id: str = "d1-000",
) -> list[Problem]:
    """D1: Query-dependent branching.

    Entity at root of a branching graph. Two branches, both fully reachable
    (unconditional is-a chains). Branch A reaches prop_a (positive), Branch B
    reaches prop_b (negated). Two questions generate a pair:
      - "Is entity prop_a?" → True  (must identify branch A leads to prop_a)
      - "Is entity prop_b?" → False (must identify branch B has prop_b negated)

    The divergent operation: the model must determine WHICH branch leads to
    the queried property. Both branches are valid — the question selects.

    Rationale §5: "minimal branching graphs where the query determines which
    branch matters"
    """
    rng = random.Random(seed)

    n_per_branch = hop_count
    n_distractor = distractor_density
    total_types = 1 + n_per_branch + n_per_branch + n_distractor
    all_types = sample_types(rng, vocab_family, total_types)

    branch_root = all_types[0]
    branch_a_types = all_types[1:1 + n_per_branch]
    branch_b_types = all_types[1 + n_per_branch:1 + 2 * n_per_branch]
    distractor_types = all_types[1 + 2 * n_per_branch:]

    entity_name = sample_entity_name(rng)

    # Branch A: positive property. Branch B: negated property.
    props = sample_properties(rng, 2)
    prop_a, prop_b = props[0], props[1]
    used_props = {prop_a, prop_b}

    # Build branches — both unconditional is-a chains from root
    premises = []
    # Branch A: root -> a[0] -> ... -> a[-1] has prop_a (positive)
    premises.append(render_isa(branch_root, branch_a_types[0], vocab_family, rng))
    for i in range(len(branch_a_types) - 1):
        premises.append(render_isa(branch_a_types[i], branch_a_types[i + 1], vocab_family, rng))
    premises.append(render_property(branch_a_types[-1], prop_a, False, vocab_family, rng))

    # Branch B: root -> b[0] -> ... -> b[-1] has prop_b (negated)
    premises.append(render_isa(branch_root, branch_b_types[0], vocab_family, rng))
    for i in range(len(branch_b_types) - 1):
        premises.append(render_isa(branch_b_types[i], branch_b_types[i + 1], vocab_family, rng))
    premises.append(render_property(branch_b_types[-1], prop_b, True, vocab_family, rng))

    # Distractor properties on non-terminal branch types
    for bt in branch_a_types[:-1] + branch_b_types[:-1]:
        p = sample_properties(rng, 1, exclude=used_props)
        if p:
            premises.append(render_property(bt, p[0], rng.choice([True, False]), vocab_family, rng))
            used_props.add(p[0])

    # Distractor types
    for dt in distractor_types:
        link_to = rng.choice(branch_a_types + branch_b_types)
        premises.append(render_isa(link_to, dt, vocab_family, rng))
        p = sample_properties(rng, 1, exclude=used_props)
        if p:
            premises.append(render_property(dt, p[0], rng.choice([True, False]), vocab_family, rng))
            used_props.add(p[0])

    entity_decls = [render_entity_declaration(entity_name, branch_root)]

    # Generate pair: ask about prop_a (True) and prop_b (False)
    problems = []
    for idx, (prop, expected, branch_types, other_branch_types, other_prop) in enumerate([
        (prop_a, "True", branch_a_types, branch_b_types, prop_b),
        (prop_b, "False", branch_b_types, branch_a_types, prop_a),
    ]):
        question = render_question(entity_name, prop, False)

        ordered = shuffle_premises(list(premises), list(entity_decls),
                                   random.Random(seed), premise_order)
        prompt = " ".join(ordered) + " " + question

        # Proof chain WITH selection reasoning
        proof = []
        # Step 1: Identify the branch structure
        proof.append(
            f"{entity_name} is a {branch_root}. "
            f"{pluralize(branch_root, vocab_family).capitalize()} are "
            f"{pluralize(branch_a_types[0], vocab_family)} and "
            f"{pluralize(branch_root, vocab_family)} are "
            f"{pluralize(branch_b_types[0], vocab_family)}. Two branches."
        )
        # Step 2: Explicit routing — name the queried property and select the branch
        proof.append(
            f"The question asks whether {entity_name} is {prop}. "
            f"Branch A ({pluralize(branch_a_types[0], vocab_family)}) leads to {prop_a}. "
            f"Branch B ({pluralize(branch_b_types[0], vocab_family)}) leads to {prop_b}. "
            f"Only the {pluralize(branch_types[0], vocab_family)} branch is relevant to {prop}. "
            f"Routing: follow {pluralize(branch_types[0], vocab_family)}."
        )
        # Step 3: Trace the relevant chain
        for i in range(len(branch_types) - 1):
            proof.append(
                f"{entity_name} is a {branch_types[i]}. "
                f"{pluralize(branch_types[i], vocab_family).capitalize()} are "
                f"{pluralize(branch_types[i+1], vocab_family)}."
            )
        # Step 4: Terminal property
        is_negated = (idx == 1)  # prop_b is negated
        neg_str = "not " if is_negated else ""
        proof.append(
            f"{entity_name} is a {branch_types[-1]}. "
            f"{pluralize(branch_types[-1], vocab_family).capitalize()} are {neg_str}{prop}."
        )
        proof.append(render_conclusion(entity_name, prop, is_negated))

        pid = f"{problem_id}-{'a' if idx == 0 else 'b'}"
        p = Problem(
            id=pid, prompt=prompt, expected=expected, proof_chain=proof,
            metadata={
                "task_type": "D1", "hop_count": hop_count,
                "distractor_density": distractor_density,
                "vocab_family": vocab_family,
                "entity_mode": entity_mode, "premise_order": premise_order,
                "branch": "a" if idx == 0 else "b",
                "queried_property": prop,
                "property_negated": is_negated,
                "seed": seed,
            },
        )
        if not verify_problem(prompt, expected):
            p.metadata["verification_failed"] = True
        problems.append(p)

    return problems


def generate_d2(
    hop_count: int = 2,
    distractor_density: int = 3,
    vocab_family: str = "A",
    premise_order: str = "shuffled",
    seed: int | None = None,
    problem_id: str = "d2-000",
) -> Problem:
    """D2: Competing chains with intersection resolution.

    Entity has TWO declared types. Both chains are UNCONDITIONAL is-a chains
    (both fully reachable). Chain A reaches terminal_a → target_prop (positive).
    Chain B reaches terminal_b → target_prop (negative). The entity derives
    BOTH conclusions — a genuine conflict.

    An intersection premise resolves: "Things that are both terminal_a and
    terminal_b are [not] target_prop." This OVERRIDES the individual chain
    conclusions.

    The divergent operation: the model must trace BOTH chains, notice they
    conflict, find the intersection premise, and apply it. No single chain
    gives the correct answer because the intersection rule overrides both.

    50/50 answer balance — resolution randomly positive or negative.

    Rationale §5: "scenarios with competing chains that lead to different
    conclusions"
    """
    rng = random.Random(seed)

    n_per_chain = hop_count + 1
    n_distractor = distractor_density
    total_types = n_per_chain + n_per_chain + n_distractor
    all_types = sample_types(rng, vocab_family, total_types)

    chain_a_types = all_types[:n_per_chain]
    chain_b_types = all_types[n_per_chain:2 * n_per_chain]
    distractor_types = all_types[2 * n_per_chain:]

    entity_name = sample_entity_name(rng)

    target_prop = sample_properties(rng, 1)[0]
    used_props = {target_prop}

    premises = []

    # Chain A: unconditional is-a chain → terminal has target_prop (positive)
    for i in range(hop_count):
        premises.append(render_isa(chain_a_types[i], chain_a_types[i + 1], vocab_family, rng))
    premises.append(render_property(chain_a_types[-1], target_prop, False, vocab_family, rng))

    # Chain B: unconditional is-a chain → terminal has target_prop (negative)
    for i in range(hop_count):
        premises.append(render_isa(chain_b_types[i], chain_b_types[i + 1], vocab_family, rng))
    premises.append(render_property(chain_b_types[-1], target_prop, True, vocab_family, rng))

    # Intersection resolution — determines the actual answer (50/50)
    resolution_positive = rng.choice([True, False])
    premises.append(render_intersection_property(
        chain_a_types[-1], chain_b_types[-1], target_prop,
        not resolution_positive, vocab_family, rng))

    # Entity is both chain starts
    entity_decls = [
        render_entity_declaration(entity_name, chain_a_types[0]),
        render_entity_declaration(entity_name, chain_b_types[0]),
    ]

    # Additional properties on chain types (distractors)
    for types_list in [chain_a_types[:-1], chain_b_types[:-1]]:
        for t in types_list:
            p = sample_properties(rng, 1, exclude=used_props)
            if p:
                premises.append(render_property(t, p[0], rng.choice([True, False]),
                                                vocab_family, rng))
                used_props.add(p[0])

    # Distractor types
    for dt in distractor_types:
        targets = chain_a_types[1:] + chain_b_types[1:]
        if targets:
            link_to = rng.choice(targets)
            premises.append(render_isa(link_to, dt, vocab_family, rng))

    question = render_question(entity_name, target_prop, False)
    expected = "True" if resolution_positive else "False"

    ordered = shuffle_premises(premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    # Proof chain — explicitly traces BOTH chains and applies resolution
    proof = []

    # Trace chain A
    proof.append(f"{entity_name} is a {chain_a_types[0]}.")
    chain_a_steps = []
    for i in range(hop_count):
        chain_a_steps.append(
            f"{pluralize(chain_a_types[i], vocab_family).capitalize()} are "
            f"{pluralize(chain_a_types[i+1], vocab_family)}."
        )
    proof.append(" ".join(chain_a_steps) + f" {entity_name} is a {chain_a_types[-1]}.")
    proof.append(
        f"{pluralize(chain_a_types[-1], vocab_family).capitalize()} are {target_prop}. "
        f"Chain A says {entity_name} is {target_prop}."
    )

    # Trace chain B
    proof.append(f"{entity_name} is also a {chain_b_types[0]}.")
    chain_b_steps = []
    for i in range(hop_count):
        chain_b_steps.append(
            f"{pluralize(chain_b_types[i], vocab_family).capitalize()} are "
            f"{pluralize(chain_b_types[i+1], vocab_family)}."
        )
    proof.append(" ".join(chain_b_steps) + f" {entity_name} is a {chain_b_types[-1]}.")
    proof.append(
        f"{pluralize(chain_b_types[-1], vocab_family).capitalize()} are not {target_prop}. "
        f"Chain B says {entity_name} is not {target_prop}."
    )

    # Resolution — explicit conflict detection and intersection identification
    neg_str = "not " if not resolution_positive else ""
    proof.append(
        f"Conflict: Chain A says {entity_name} is {target_prop}, "
        f"Chain B says {entity_name} is not {target_prop}. "
        f"These chains contradict on {target_prop}."
    )
    proof.append(
        f"Intersection rule: {entity_name} is both a {chain_a_types[-1]} and "
        f"a {chain_b_types[-1]}. Things that are both are {neg_str}{target_prop}. "
        f"The intersection premise resolves the conflict."
    )
    proof.append(render_conclusion(entity_name, target_prop, not resolution_positive))

    problem = Problem(
        id=problem_id, prompt=prompt, expected=expected, proof_chain=proof,
        metadata={
            "task_type": "D2", "hop_count": hop_count,
            "distractor_density": distractor_density,
            "vocab_family": vocab_family,
            "premise_order": premise_order,
            "resolution_positive": resolution_positive,
            "target_prop": target_prop,
            "seed": seed,
        },
    )
    if not verify_problem(prompt, expected):
        problem.metadata["verification_failed"] = True
    return problem


def generate_d3(
    hop_count: int = 2,
    distractor_density: int = 3,
    vocab_family: str = "A",
    premise_order: str = "shuffled",
    seed: int | None = None,
    problem_id: str = "d3-000",
) -> Problem:
    """D3: Exhaustive search.

    Entity at root of a 3-branch graph. Each branch is an unconditional
    is-a chain ending in a distinct property. ALL branches are reachable.

    Two question types (50/50):
    - True: asks about a property that IS on one branch. Model must identify
      which of 3 branches has it.
    - False: asks about a property on NO branch. Model must check all 3
      branches and verify none leads to the queried property.

    The divergent operation: for True, the model must search across branches
    (harder than D1's 2-branch case). For False, the model must perform
    EXHAUSTIVE verification — confirming absence across all branches. This
    cannot be solved by following any single chain.

    Rationale §5: "recognise that not all available structure is relevant
    to the query"
    """
    rng = random.Random(seed)

    n_branches = 3
    n_per_branch = hop_count
    total_types = 1 + n_branches * n_per_branch + distractor_density
    all_types = sample_types(rng, vocab_family, total_types)

    root_type = all_types[0]
    branches = []
    idx = 1
    for _ in range(n_branches):
        branch = all_types[idx:idx + n_per_branch]
        branches.append(branch)
        idx += n_per_branch
    distractor_types = all_types[idx:]

    entity_name = sample_entity_name(rng)

    # Each branch gets a distinct property at its terminal
    branch_props = sample_properties(rng, n_branches)
    used_props = set(branch_props)

    premises = []

    # Build branches — all unconditional from root
    for b, branch in enumerate(branches):
        # Root → branch[0]
        premises.append(render_isa(root_type, branch[0], vocab_family, rng))
        # Chain within branch
        for i in range(len(branch) - 1):
            premises.append(render_isa(branch[i], branch[i + 1], vocab_family, rng))
        # Terminal property (positive — no negation, keeps things clean)
        premises.append(render_property(branch[-1], branch_props[b], False, vocab_family, rng))

    # Decide answer type: True (ask about a branch property) or False (absent property)
    answer_true = rng.choice([True, False])

    if answer_true:
        target_branch_idx = rng.randint(0, n_branches - 1)
        target_prop = branch_props[target_branch_idx]
        expected = "True"
    else:
        target_prop = sample_properties(rng, 1, exclude=used_props)[0]
        used_props.add(target_prop)
        expected = "False"

    # Entity at root
    entity_decls = [render_entity_declaration(entity_name, root_type)]

    # Distractor properties on non-terminal branch types
    for branch in branches:
        for t in branch[:-1]:
            p = sample_properties(rng, 1, exclude=used_props)
            if p:
                premises.append(render_property(t, p[0], rng.choice([True, False]),
                                                vocab_family, rng))
                used_props.add(p[0])

    # Distractor types
    for dt in distractor_types:
        all_branch_types = [t for branch in branches for t in branch]
        if all_branch_types:
            link_to = rng.choice(all_branch_types)
            premises.append(render_isa(link_to, dt, vocab_family, rng))

    question = render_question(entity_name, target_prop, False)

    ordered = shuffle_premises(premises, entity_decls, rng, premise_order)
    prompt = " ".join(ordered) + " " + question

    # Proof chain — explicitly enumerates ALL branches
    proof = []
    branch_labels = []
    for b, branch in enumerate(branches):
        chain_str = " → ".join([root_type] + branch)
        branch_labels.append(f"{chain_str} → {branch_props[b]}")
    proof.append(
        f"{entity_name} is a {root_type}. Three branches from {root_type}."
    )

    if answer_true:
        # Enumerate branches, identify the one with target_prop
        for b, branch in enumerate(branches):
            if b == target_branch_idx:
                # Trace this branch in detail
                proof.append(
                    f"Branch {b+1}: "
                    f"{pluralize(root_type, vocab_family).capitalize()} are "
                    f"{pluralize(branch[0], vocab_family)}."
                )
                for i in range(len(branch) - 1):
                    proof.append(
                        f"{pluralize(branch[i], vocab_family).capitalize()} are "
                        f"{pluralize(branch[i+1], vocab_family)}."
                    )
                proof.append(
                    f"{pluralize(branch[-1], vocab_family).capitalize()} are "
                    f"{target_prop}. Found {target_prop} on branch {b+1}."
                )
            else:
                proof.append(
                    f"Branch {b+1}: ends at {branch[-1]}. "
                    f"{pluralize(branch[-1], vocab_family).capitalize()} are "
                    f"{branch_props[b]}, not {target_prop}."
                )
        proof.append(render_conclusion(entity_name, target_prop, False))
    else:
        # Enumerate ALL branches, show none has target_prop
        for b, branch in enumerate(branches):
            proof.append(
                f"Branch {b+1}: ends at {branch[-1]}. "
                f"{pluralize(branch[-1], vocab_family).capitalize()} are "
                f"{branch_props[b]}, not {target_prop}."
            )
        proof.append(
            f"No branch leads to {target_prop}. {entity_name} is not {target_prop}."
        )
        proof.append(render_conclusion(entity_name, target_prop, True))

    problem = Problem(
        id=problem_id, prompt=prompt, expected=expected, proof_chain=proof,
        metadata={
            "task_type": "D3", "hop_count": hop_count,
            "distractor_density": distractor_density,
            "vocab_family": vocab_family,
            "premise_order": premise_order,
            "answer_type": "present" if answer_true else "absent",
            "target_prop": target_prop,
            "n_branches": n_branches,
            "seed": seed,
        },
    )
    if not verify_problem(prompt, expected):
        problem.metadata["verification_failed"] = True
    return problem
