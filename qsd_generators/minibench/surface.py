"""Surface rendering — converts logical structures to natural language premises."""

import random
from .vocabulary import pluralize


def render_isa(subject_type: str, object_type: str, family: str, rng: random.Random) -> str:
    """Render an is-a premise in a randomly chosen template."""
    template = rng.choice(["plural", "each", "every"])
    subj_plural = pluralize(subject_type, family)
    if template == "plural":
        return f"{subj_plural.capitalize()} are {pluralize(object_type, family)}."
    elif template == "each":
        return f"Each {subject_type} is a {object_type}."
    else:
        return f"Every {subject_type} is a {object_type}."


def render_property(subject_type: str, prop: str, negated: bool, family: str, rng: random.Random) -> str:
    """Render a property premise."""
    neg = "not " if negated else ""
    template = rng.choice(["plural", "every"])
    if template == "plural":
        return f"{pluralize(subject_type, family).capitalize()} are {neg}{prop}."
    else:
        return f"Every {subject_type} is {neg}{prop}."


def render_property_inheritance(subject_type: str, prop: str, object_type: str, family: str, rng: random.Random) -> str:
    """Render a property-inheritance premise: 'Every cold tumpus is a gorpus.'"""
    return f"Every {prop} {subject_type} is a {object_type}."


def render_conditional(subject_type: str, condition_prop: str, object_type: str, family: str, rng: random.Random) -> str:
    """Render a conditional premise: 'If a tumpus is cold then it is a gorpus.'"""
    return f"If a {subject_type} is {condition_prop} then it is a {object_type}."


def render_transitive(subject_type: str, object_type: str, relation: str, family: str, rng: random.Random) -> str:
    """Render a transitive relation: 'Tumpuses are bigger than gorpuses.'"""
    return f"{pluralize(subject_type, family).capitalize()} are {relation} than {pluralize(object_type, family)}."


def render_entity_declaration(entity_name: str, type_name: str) -> str:
    """Render an entity declaration: 'Alex is a tumpus.'"""
    article = "an" if type_name[0] in "aeiou" else "a"
    return f"{entity_name} is {article} {type_name}."


def render_question(entity_name: str, prop: str, negated_question: bool) -> str:
    """Render the question: 'True or false: Alex is happy.'"""
    neg = "not " if negated_question else ""
    return f"True or false: {entity_name} is {neg}{prop}."


def render_transitive_question(entity1: str, entity2: str, relation: str) -> str:
    """Render a transitive question: 'True or false: Alex is bigger than Polly.'"""
    return f"True or false: {entity1} is {relation} than {entity2}."


def render_chain_step(entity_name: str, current_type: str, premise: str) -> str:
    """Render one reasoning step: 'Alex is a tumpus. Tumpuses are gorpuses.'"""
    article = "an" if current_type[0] in "aeiou" else "a"
    return f"{entity_name} is {article} {current_type}. {premise}"


def render_conclusion(entity_name: str, prop: str, negated: bool) -> str:
    """Render the conclusion step: 'Alex is happy.' or 'Alex is not happy.'"""
    neg = "not " if negated else ""
    return f"{entity_name} is {neg}{prop}."


def render_intersection_property(type_a: str, type_b: str, prop: str, negated: bool,
                                 family: str, rng: random.Random) -> str:
    """Render an intersection property premise.

    Used by D2 (competing chains): 'Things that are both tumpuses and gorpuses are happy.'
    This is the resolution premise when two chains derive conflicting conclusions.
    """
    neg = "not " if negated else ""
    template = rng.choice(["every_thing", "plural_both"])
    if template == "every_thing":
        a_article = "an" if type_a[0] in "aeiou" else "a"
        b_article = "an" if type_b[0] in "aeiou" else "a"
        return f"Every thing that is both {a_article} {type_a} and {b_article} {type_b} is {neg}{prop}."
    else:
        return f"Things that are both {pluralize(type_a, family)} and {pluralize(type_b, family)} are {neg}{prop}."


def shuffle_premises(premises: list[str], entity_decls: list[str], rng: random.Random,
                     order: str = "shuffled") -> list[str]:
    """Arrange premises in the specified order.

    Entity declarations always come last (before the question), matching ProntoQA convention.
    """
    if order == "shuffled":
        rng.shuffle(premises)
    elif order == "chain_last":
        # Reverse so chain premises are at the end (harder)
        premises = list(reversed(premises))
    # chain_first keeps original order

    return premises + entity_decls
