"""MCQ convergent task generator for Extension 3 crossover test.

Generates is-a chain reasoning problems in multiple-choice format
(2, 3, or 4 options) instead of True/False.  Reuses the existing
vocabulary but produces problems in the same JSONL format as
SocialBench Mini so the same training + eval pipeline works.

The hypothesis: if the CoT->latent crossover at 3 options (found in
SocialBench L1a) also appears on non-social convergent tasks, the
finding is about discrimination geometry, not social intelligence.
"""

import random
from datetime import datetime, timezone
from dataclasses import dataclass, field

from .vocabulary import (
    VOCAB_FAMILIES,
    ALL_PROPERTIES,
    ENTITY_NAMES,
    pluralize,
    sample_properties,
    sample_types,
    sample_entity_name,
)
from .surface import render_isa, render_property, render_entity_declaration


# ---------------------------------------------------------------------------
# MCQ problem dataclass
# ---------------------------------------------------------------------------

@dataclass
class MCQConvergentProblem:
    id: str
    prompt: str
    expected: str          # "A", "B", "C", or "D"
    ranking: list[int]     # [0] for correct, [1,2,...] for distractors
    option_tags: list[str] # property name per option
    reasoning: list[str]   # chain-of-thought steps
    metadata: dict = field(default_factory=dict)

    def to_eval_record(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "ranking": self.ranking,
            "option_tags": self.option_tags,
            "reasoning": self.reasoning,
            "sub_metric": "C1_MCQ",
            "metadata": self.metadata,
        }

    def to_train_record(self) -> dict:
        return {
            "example_id": self.id,
            "split": self.metadata.get("split", "train"),
            "task": "C1_MCQ",
            "question": self.prompt,
            "steps": self.reasoning,
            "answer": self.expected,
            "curriculum": {
                "max_latent_stage": len(self.reasoning),
                "pad_latent_to_max": True,
                "recommended_c_thought": 1,
                "stage_hint": "converge_mcq",
            },
            "provenance": {
                "source_type": "synthetic",
                "source_name": "converge_mcq_generator",
                "source_split": self.metadata.get("split", "train"),
                "source_record_id": self.id,
                "license": "internal",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "created_by": "converge_mcq_generator",
                "annotator": "symbolic_verifier",
                "confidence": 1.0,
                "notes": f"n_options={self.metadata.get('n_options', '')}, "
                         f"hop_count={self.metadata.get('hop_count', '')}, "
                         f"seed={self.metadata.get('seed', 0)}",
            },
        }


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_mcq_convergent(
    n_options: int = 3,
    hop_count: int = 2,
    seed: int = 0,
    problem_id: str = "cmcq-000",
    distractor_density: int = 2,
) -> MCQConvergentProblem:
    """Generate one MCQ convergent reasoning problem.

    Creates an is-a chain where the entity derives a property via
    hop_count transitive steps.  The correct property plus (n_options-1)
    distractor properties form the MCQ options.

    The distractors are properties of OTHER types that appear in the
    premises but are NOT reachable from the entity.  This means all
    option properties are mentioned in the text -- the model must
    determine which is derivable for the entity.
    """
    rng = random.Random(seed)

    # Pick vocabulary family
    family_key = rng.choice(list(VOCAB_FAMILIES.keys()))

    # Sample types: chain needs hop_count+1, distractors need more
    total_types_needed = hop_count + 1 + n_options - 1 + distractor_density
    all_types = sample_types(rng, family_key, total_types_needed)

    # Split into chain types and distractor types
    chain_types = all_types[:hop_count + 1]
    distractor_types = all_types[hop_count + 1:]

    # Pick entity
    entity = sample_entity_name(rng)

    # Pick properties: 1 correct + (n_options-1) option distractors + extra distractors
    total_props_needed = n_options + distractor_density
    selected_props = sample_properties(rng, total_props_needed)

    correct_prop = selected_props[0]
    option_props = selected_props[:n_options]  # correct + option distractors

    # Build premises
    premises = []

    # Is-a chain rules
    for i in range(hop_count):
        premises.append(render_isa(chain_types[i], chain_types[i + 1], family_key, rng))

    # Terminal property (correct answer)
    premises.append(render_property(chain_types[-1], correct_prop, negated=False,
                                    family=family_key, rng=rng))

    # Distractor type properties (for wrong options + extra premise richness)
    distractor_types_used = []
    for i in range(1, len(selected_props)):
        if i - 1 < len(distractor_types):
            dtype = distractor_types[i - 1]
            distractor_types_used.append(dtype)
            premises.append(render_property(dtype, selected_props[i], negated=False,
                                            family=family_key, rng=rng))

    # Additional distractor is-a links (premise richness)
    for i in range(min(distractor_density, len(distractor_types_used) - 1)):
        if i + 1 < len(distractor_types_used):
            premises.append(render_isa(distractor_types_used[i],
                                       distractor_types_used[i + 1],
                                       family_key, rng))

    # Entity declaration (always last among premises)
    entity_decl = render_entity_declaration(entity, chain_types[0])

    # Shuffle premises (entity declaration stays last)
    rng.shuffle(premises)
    premises.append(entity_decl)

    premises_text = " ".join(premises)

    # Build MCQ options
    # option_props[0] = correct, option_props[1:] = distractors
    options_with_indices = list(enumerate(option_props))
    rng.shuffle(options_with_indices)

    option_letters = [chr(65 + i) for i in range(n_options)]
    option_lines = []
    ranking = []
    option_tags = []
    correct_letter = None

    for pos, (orig_idx, prop) in enumerate(options_with_indices):
        letter = option_letters[pos]
        option_lines.append(f"{letter}) {entity} is {prop}.")
        option_tags.append(prop)
        if orig_idx == 0:
            ranking.append(0)  # correct
            correct_letter = letter
        else:
            ranking.append(orig_idx)  # rank by distance from correct

    question = f"Which of the following is true about {entity}?"
    prompt = f"{premises_text}\n\n{question}\n" + "\n".join(option_lines)

    # Build reasoning chain
    plur = lambda t: pluralize(t, family_key)
    reasoning = []
    for i in range(hop_count):
        article = "an" if chain_types[i + 1][0] in "aeiou" else "a"
        reasoning.append(
            f"{entity} is {article} {chain_types[i]}. "
            f"{plur(chain_types[i]).capitalize()} are {plur(chain_types[i + 1])}."
        )
    reasoning.append(
        f"{entity} is a {chain_types[-1]}. "
        f"{plur(chain_types[-1]).capitalize()} are {correct_prop}."
    )
    reasoning.append(f"{entity} is {correct_prop}.")
    reasoning.append(f"The answer is {correct_letter}.")

    return MCQConvergentProblem(
        id=problem_id,
        prompt=prompt,
        expected=correct_letter,
        ranking=ranking,
        option_tags=option_tags,
        reasoning=reasoning,
        metadata={
            "task_type": "C1_MCQ",
            "n_options": n_options,
            "hop_count": hop_count,
            "distractor_density": distractor_density,
            "vocab_family": family_key,
            "entity": entity,
            "correct_property": correct_prop,
            "seed": seed,
            "bench": "convergemini_mcq",
        },
    )


def generate_mcq_convergent_dataset(
    n: int,
    n_options: int = 3,
    hop_count_range: tuple[int, int] = (2, 3),
    distractor_density_range: tuple[int, int] = (2, 4),
    split: str = "train",
    base_seed: int = 42,
) -> list[MCQConvergentProblem]:
    """Generate a dataset of MCQ convergent problems."""
    rng = random.Random(base_seed)
    problems = []

    for i in range(n):
        hops = rng.randint(*hop_count_range)
        distractors = rng.randint(*distractor_density_range)
        seed = base_seed + i * 7
        pid = f"cmcq-{split}-{i:04d}"

        problem = generate_mcq_convergent(
            n_options=n_options,
            hop_count=hops,
            distractor_density=distractors,
            seed=seed,
            problem_id=pid,
        )
        problem.metadata["split"] = split
        problems.append(problem)

    return problems
