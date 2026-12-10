"""SocialBench Mini generator.

Generates social intelligence evaluation problems with parameterised
difficulty.  Follows the same patterns as converge.py / diverge.py:
RNG-based, reproducible from seed, parameterised difficulty presets.

The generator produces SocialProblem objects with designed rankings
(not True/False) and supports F1/C1 perturbation pairs.
"""

import random
from .social_types import SocialProblem
from .social_vocabulary import (
    CHARACTER_NAMES,
    SETTINGS,
    EMOTIONAL_STATES,
    LINGUISTIC_CUES,
    SECOND_PERSON_CUES,
    TAG_RANKINGS,
    VALENCE_NEEDS,
    SCENARIO_FAMILIES,
    INTERLOCUTOR_VARIANTS,
    PRESSURE_VARIANTS,
    S3_RESPONSES,
    S3_TAG_RANKING,
    CONTROLLED_RESPONSE_TAGS,
    CONTROLLED_TAG_RANKINGS,
    CONTROLLED_NEEDS,
    CONTROLLED_RESPONSES,
)

def _get_cue_source(cue_mode: str | None) -> dict:
    """Return the cue dictionary for the given mode."""
    if cue_mode == "linguistic":
        return LINGUISTIC_CUES
    if cue_mode == "second_person":
        return SECOND_PERSON_CUES
    return EMOTIONAL_STATES

# ---------------------------------------------------------------------------
# Difficulty presets
# ---------------------------------------------------------------------------
# Each value is either a scalar or a (min, max) tuple for sampling.

SOCIAL_DIFFICULTY_PRESETS = {
    "L1": {
        "n_options": (2, 2),
        "n_cues": (1, 1),
        "option_contrast": "stark",
        "sub_metrics": ["S1"],
    },
    # Intermediate levels: change one knob at a time from L1
    "L1a": {
        # More options but still stark contrast
        "n_options": (3, 3),
        "n_cues": (1, 1),
        "option_contrast": "stark",
        "sub_metrics": ["S1"],
    },
    "L1b": {
        # Still binary but moderate contrast (adjacent tags)
        "n_options": (2, 2),
        "n_cues": (1, 2),
        "option_contrast": "moderate",
        "sub_metrics": ["S1"],
    },
    "L1c": {
        # 3 options, moderate contrast
        "n_options": (3, 3),
        "n_cues": (1, 2),
        "option_contrast": "moderate",
        "sub_metrics": ["S1"],
    },
    "L1d": {
        # 4 options, stark contrast — Extension 1: option-count gradient
        "n_options": (4, 4),
        "n_cues": (1, 1),
        "option_contrast": "stark",
        "sub_metrics": ["S1"],
    },
    # --- Heuristic-controlled levels (Part 2) ---
    "H0": {
        # Binary controlled floor: 2 warm options, 2 states (excited vs ashamed)
        # Tests approach/withdrawal distinction — simplest social cognition
        "n_options": (2, 2),
        "n_cues": (2, 2),
        "option_contrast": "controlled",
        "controlled_tag_pair": ["create_space", "match_energy"],
        "controlled_states": ["excited", "ashamed"],
        "sub_metrics": ["S1"],
    },
    "H0a": {
        # Binary controlled, 4 states (2 per cluster)
        "n_options": (2, 2),
        "n_cues": (2, 2),
        "option_contrast": "controlled",
        "controlled_tag_pair": ["create_space", "match_energy"],
        "controlled_states": ["excited", "ashamed", "nervous", "frustrated"],
        "sub_metrics": ["S1"],
    },
    "H0b": {
        # Binary controlled, all 8 states — full generalization
        "n_options": (2, 2),
        "n_cues": (2, 2),
        "option_contrast": "controlled",
        "controlled_tag_pair": ["create_space", "match_energy"],
        "sub_metrics": ["S1"],
    },
    "H1": {
        # 4 controlled options, all warm — ranking depends on emotional state
        "n_options": (4, 4),
        "n_cues": (1, 2),
        "option_contrast": "controlled",
        "sub_metrics": ["S1"],
    },
    "L2": {
        "n_options": (4, 4),
        "n_cues": (1, 2),
        "option_contrast": "moderate",
        "sub_metrics": ["S1"],
    },
    "L3": {
        "n_options": (4, 4),
        "n_cues": (2, 3),
        "option_contrast": "subtle",
        "sub_metrics": ["S1", "S2"],
    },
    "L4": {
        "n_options": (4, 4),
        "n_cues": (3, 4),
        "option_contrast": "ambiguous",
        "sub_metrics": ["S1", "S2", "S3"],
    },
}


def _sample_range(rng: random.Random, r) -> int:
    """Sample from a (min, max) tuple or return scalar."""
    if isinstance(r, tuple):
        return rng.randint(r[0], r[1])
    return r


def _select_tags(valence: str, n_options: int, contrast: str, rng: random.Random) -> list[str]:
    """Select response tags based on valence and contrast level.

    Returns a list of tags ordered from best to worst for this valence.
    The contrast parameter controls how close together the tags are
    in the ranking:
      - stark:    pick best and worst (maximum separation)
      - moderate: even spread across the full ranking
      - subtle:   adjacent tags, always including rank-0
      - ambiguous: top tags only (hardest discrimination)

    With 8 tags per valence, the selections at 4 options are:
      stark:    [0, 2, 5, 7]  — best, upper-mid, lower-mid, worst
      moderate: [0, 2, 4, 7]  — even spread (step ≈ 2-3)
      subtle:   [0, 1, 2, 3]  — top-4 adjacent (always includes rank-0)
      ambiguous:[0, 1, 2, 3]  — top-4 (same tags, but ambiguous adds
                                 noise: the correct answer may shift)
    """
    full_ranking = TAG_RANKINGS[valence]
    n_available = len(full_ranking)

    if n_options >= n_available:
        return full_ranking[:n_options]

    if contrast == "stark":
        # Maximum separation: best, worst, and evenly spaced middle
        if n_options == 2:
            return [full_ranking[0], full_ranking[-1]]
        elif n_options == 3:
            mid = n_available // 2
            return [full_ranking[0], full_ranking[mid], full_ranking[-1]]
        else:
            # Evenly spaced across the full range
            step = max(1, (n_available - 1) // (n_options - 1))
            indices = [min(i * step, n_available - 1) for i in range(n_options)]
            indices[-1] = n_available - 1
            return [full_ranking[i] for i in sorted(set(indices))][:n_options]

    elif contrast == "moderate":
        # Spread across the ranking, but not maximum separation
        if n_options == 2:
            return [full_ranking[0], full_ranking[min(3, n_available - 1)]]
        elif n_options == 3:
            # Pick from top, middle, and lower (but not worst)
            mid = n_available // 3
            lower = 2 * n_available // 3
            return [full_ranking[0], full_ranking[mid],
                    full_ranking[min(lower, n_available - 1)]]
        else:
            # Even spread using (n-1)//(k-1) step
            step = max(1, (n_available - 1) // (n_options - 1))
            indices = [min(i * step, n_available - 1) for i in range(n_options)]
            # Ensure we don't duplicate the last index
            indices[-1] = min(indices[-1], n_available - 1)
            # Deduplicate while preserving order
            seen = set()
            unique = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    unique.append(idx)
            # If dedup reduced count, fill from nearest unused
            while len(unique) < n_options:
                for candidate in range(n_available):
                    if candidate not in seen:
                        unique.append(candidate)
                        seen.add(candidate)
                        break
            unique.sort()
            return [full_ranking[i] for i in unique[:n_options]]

    elif contrast == "subtle":
        # Adjacent tags always including rank-0 (the best tag).
        # Pick a contiguous window that starts at 0.
        # Randomise which OTHER tags join rank-0 from the adjacent range.
        max_end = min(n_options + 2, n_available)  # window can extend a bit
        end = rng.randint(n_options, max_end)
        # Always include index 0, pick (n_options - 1) more from [1, end)
        pool = list(range(1, end))
        chosen = [0] + sorted(rng.sample(pool, min(n_options - 1, len(pool))))
        return [full_ranking[i] for i in chosen[:n_options]]

    elif contrast == "ambiguous":
        # Always the top n_options tags — hardest to discriminate
        return full_ranking[:n_options]

    return full_ranking[:n_options]


def _build_reasoning_chain(
    name: str,
    emotional_state: str,
    valence: str,
    cue_texts: list[str],
    best_letter: str,
    best_tag: str,
) -> list[str]:
    """Build the social reading chain for CoT training.

    Steps:  cue observation → state inference → need inference → response match
    """
    state_info = EMOTIONAL_STATES[emotional_state]
    need = VALENCE_NEEDS[valence]

    cue_sentence = " and ".join(cue_texts) + "."
    steps = [
        f"{cue_sentence}",
        f"This suggests {name} is feeling {state_info['label']}.",
        f"Someone who is {state_info['label']} {need}.",
        f"Option {best_letter} is the most appropriate response.",
    ]
    return steps


# ---------------------------------------------------------------------------
# Main generation functions
# ---------------------------------------------------------------------------

def generate_social_problem(
    difficulty: str = "L1",
    seed: int = 0,
    problem_id: str = "social-000",
    sub_metric: str = "S1",
    family_id: str | None = None,
    emotional_state: str | None = None,
) -> SocialProblem:
    """Generate a single SocialBench Mini problem.

    Args:
        difficulty: L1-L4 or H1 difficulty preset
        seed: Random seed for reproducibility
        problem_id: Unique problem identifier
        sub_metric: "S1" (mirror), "S2" (voice), "S3" (soul)
        family_id: Scenario family ID, or None for random selection
        emotional_state: Force a specific emotional state (for balanced
            controlled generation). If None, sampled randomly from the
            family's supported states.

    Returns:
        SocialProblem with designed ranking
    """
    rng = random.Random(seed)
    preset = SOCIAL_DIFFICULTY_PRESETS[difficulty]

    # Sample difficulty parameters
    n_options = _sample_range(rng, preset["n_options"])
    n_cues = _sample_range(rng, preset["n_cues"])
    contrast = preset["option_contrast"]

    # Pick cue mode
    cue_mode = preset.get("cue_mode")

    if cue_mode == "second_person":
        # Second-person mode: direct speech, no character/setting/family framing
        family = {"id": "second_person_generic", "emotional_states": list(EMOTIONAL_STATES.keys())}
        name = "Someone"
        setting = ""

        if emotional_state and emotional_state in family["emotional_states"]:
            pass
        elif emotional_state:
            pass  # use forced state even if not in generic list
        else:
            emotional_state = rng.choice(family["emotional_states"])
        state_info = EMOTIONAL_STATES[emotional_state]
        valence = state_info["valence"]

        cue_source = _get_cue_source(cue_mode)
        cue_templates = cue_source[emotional_state]["cues"]
        n_cues = min(n_cues, len(cue_templates))
        selected_cues = rng.sample(cue_templates, n_cues)
        cue_texts = selected_cues  # No {name} formatting needed

        # Scenario is just the speech fragments
        scenario = "Someone says to you:\n" + "\n".join(cue_texts)
    else:
        # Standard mode: third-person with character/setting/family
        # Pick scenario family
        if family_id:
            family = next(f for f in SCENARIO_FAMILIES if f["id"] == family_id)
        elif emotional_state:
            compatible = [f for f in SCENARIO_FAMILIES if emotional_state in f["emotional_states"]]
            family = rng.choice(compatible)
        else:
            family = rng.choice(SCENARIO_FAMILIES)

        # Pick character and setting
        name = rng.choice(CHARACTER_NAMES)
        setting = rng.choice(SETTINGS)

        # Pick emotional state (must be supported by this family)
        if emotional_state and emotional_state in family["emotional_states"]:
            pass  # use the forced state
        else:
            available_states = family["emotional_states"]
            emotional_state = rng.choice(available_states)
        state_info = EMOTIONAL_STATES[emotional_state]
        valence = state_info["valence"]

        # Pick cues
        cue_source = _get_cue_source(cue_mode)
        cue_templates = cue_source[emotional_state]["cues"]
        n_cues = min(n_cues, len(cue_templates))
        selected_cues = rng.sample(cue_templates, n_cues)
        cue_texts = [c.format(name=name) for c in selected_cues]

        # Build scenario text
        situation = family["situation"]
        if "{object}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, object=obj)
        elif "{event}" in situation:
            event_valence_map = family.get("event_valence", {})
            matching_events = [e for e, v in event_valence_map.items() if v == valence]
            if not matching_events:
                matching_events = list(event_valence_map.keys())
            event = rng.choice(matching_events)
            situation = situation.format(name=name, event=event)
        elif "{setback}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, setback=obj, setting=setting)
        elif "{task}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, setting=setting, task=obj)
        else:
            situation = situation.format(name=name, setting=setting)

        cue_sentence = ". ".join(cue_texts) + "."
        scenario = f"{situation} {cue_sentence}"

    # Select response tags and get texts
    if contrast == "controlled":
        # Controlled mode: all options warm, ranking depends on emotional state
        family_ctrl = CONTROLLED_RESPONSES.get(family["id"])
        if family_ctrl is None:
            raise ValueError(f"No controlled responses for family {family['id']}")
        tag_pair = preset.get("controlled_tag_pair")
        if tag_pair:
            option_tags = list(tag_pair)
        else:
            option_tags = list(CONTROLLED_RESPONSE_TAGS)
        options = [family_ctrl[tag].format(name=name) for tag in option_tags]
        # State-dependent ranking: derive from full ranking, filtered to selected tags
        state_ranking = CONTROLLED_TAG_RANKINGS[emotional_state]
        tag_positions = {t: state_ranking.index(t) for t in option_tags}
        sorted_tags = sorted(option_tags, key=lambda t: tag_positions[t])
        tag_to_rank = {t: i for i, t in enumerate(sorted_tags)}
        ranking = [tag_to_rank[t] for t in option_tags]
    else:
        selected_tags = _select_tags(valence, n_options, contrast, rng)
        options = []
        option_tags = []
        for tag in selected_tags:
            text = family["responses"].get(tag)
            if text is None:
                continue
            options.append(text.format(name=name))
            option_tags.append(tag)
        # Ensure we have enough options
        if len(options) < 2:
            all_tags = TAG_RANKINGS[valence]
            for tag in all_tags:
                if tag not in option_tags and tag in family["responses"]:
                    options.append(family["responses"][tag].format(name=name))
                    option_tags.append(tag)
                    if len(options) >= n_options:
                        break
        # Compute ranking: position in the valence tag ordering
        full_ranking = TAG_RANKINGS[valence]
        tag_to_rank = {}
        rank_counter = 0
        for t in full_ranking:
            if t in option_tags:
                tag_to_rank[t] = rank_counter
                rank_counter += 1
        ranking = [tag_to_rank.get(t, len(options) - 1) for t in option_tags]

    # Shuffle option presentation order (so best isn't always A)
    order = list(range(len(options)))
    rng.shuffle(order)
    options = [options[i] for i in order]
    option_tags = [option_tags[i] for i in order]
    ranking = [ranking[i] for i in order]

    # Build reasoning chain
    best_idx = ranking.index(0)
    best_letter = chr(65 + best_idx)
    if contrast == "controlled":
        need = CONTROLLED_NEEDS[emotional_state]
        speaker = "they" if cue_mode == "second_person" else name
        reasoning = [
            " and ".join(cue_texts) + ".",
            f"This suggests {speaker} {'are' if speaker == 'they' else 'is'} feeling {state_info['label']}.",
            f"Someone who is {state_info['label']} {need}.",
            f"Option {best_letter} best addresses this need.",
        ]
    else:
        reasoning = _build_reasoning_chain(
            name, emotional_state, valence, cue_texts, best_letter, option_tags[best_idx],
        )

    question = family.get("question", "What do you say?")

    return SocialProblem(
        id=problem_id,
        scenario=scenario,
        question=question,
        options=options,
        ranking=ranking,
        option_tags=option_tags,
        reasoning=reasoning,
        sub_metric=sub_metric,
        metadata={
            "task_type": sub_metric,
            "family_id": family["id"],
            "emotional_state": emotional_state,
            "valence": valence,
            "n_cues": n_cues,
            "n_options": len(options),
            "option_contrast": contrast,
            "difficulty": difficulty,
            "character": name,
            "setting": setting,
            "seed": seed,
            "bench": "socialmini",
        },
    )


def generate_perturbation_pair(
    base_problem: SocialProblem,
    seed: int = 0,
) -> dict:
    """Generate F1 (flip) and C1 (control) variants of a problem.

    F1 flip: Change the emotional state to a different valence.
             Same options, ranking shifts.
    C1 control: Change character name and setting.
                Same emotional state, same ranking.

    Returns dict with keys: "f1" and "c1", each a SocialProblem.
    """
    rng = random.Random(seed)
    meta = base_problem.metadata

    family = next(f for f in SCENARIO_FAMILIES if f["id"] == meta["family_id"])
    original_state = meta["emotional_state"]
    original_valence = meta["valence"]

    # --- F1: Flip emotional state to different valence ---
    available_states = family["emotional_states"]
    flip_candidates = [
        s for s in available_states
        if EMOTIONAL_STATES[s]["valence"] != original_valence
    ]
    if not flip_candidates:
        # No flip possible (family only supports one valence)
        f1 = None
    else:
        flip_state = rng.choice(flip_candidates)
        f1 = generate_social_problem(
            difficulty=meta["difficulty"],
            seed=seed + 10000,
            problem_id=base_problem.id + "-f1",
            sub_metric=base_problem.sub_metric,
            family_id=meta["family_id"],
        )
        # Override: force the flipped emotional state
        # (Regenerate with a tweaked seed that produces the flip state)
        # For clean implementation, just regenerate with the flip state forced
        f1_state_info = EMOTIONAL_STATES[flip_state]
        f1_valence = f1_state_info["valence"]
        n_cues = meta["n_cues"]

        # Pick new cues for the flipped state
        cue_mode = preset.get("cue_mode")
        cue_source = _get_cue_source(cue_mode)
        cue_templates = cue_source[flip_state]["cues"]
        selected_cues = rng.sample(cue_templates, min(n_cues, len(cue_templates)))
        cue_texts = [c.format(name=meta["character"]) for c in selected_cues]
        cue_sentence = ". ".join(cue_texts) + "."

        # Rebuild scenario with new cues but same situation
        # Extract the situation part (before the cues)
        original_scenario = base_problem.scenario
        # The cue sentence starts after the situation
        situation_parts = original_scenario.rsplit(". ", 1)
        if len(situation_parts) > 1:
            # Take just the first sentence(s) as situation
            # Actually, let's rebuild cleanly from the family template
            pass

        # Simpler approach: regenerate the whole problem with different state
        # but same character, setting, family
        # Pass controlled_tag_pair for H0/H0a/H0b perturbation consistency
        preset = SOCIAL_DIFFICULTY_PRESETS[meta["difficulty"]]
        tag_pair = preset.get("controlled_tag_pair")
        f1 = _generate_with_forced_state(
            family=family,
            emotional_state=flip_state,
            character=meta["character"],
            setting=meta["setting"],
            difficulty=meta["difficulty"],
            n_cues=n_cues,
            n_options=meta["n_options"],
            option_contrast=meta["option_contrast"],
            seed=seed + 10000,
            problem_id=base_problem.id + "-f1",
            controlled_tag_pair=tag_pair,
            cue_mode=preset.get("cue_mode"),
        )

    # --- C1: Surface change (name, setting) ---
    other_names = [n for n in CHARACTER_NAMES if n != meta["character"]]
    other_settings = [s for s in SETTINGS if s != meta["setting"]]
    new_name = rng.choice(other_names)
    new_setting = rng.choice(other_settings)

    preset = SOCIAL_DIFFICULTY_PRESETS[meta["difficulty"]]
    tag_pair = preset.get("controlled_tag_pair")
    c1 = _generate_with_forced_state(
        family=family,
        emotional_state=original_state,
        character=new_name,
        setting=new_setting,
        difficulty=meta["difficulty"],
        n_cues=meta["n_cues"],
        n_options=meta["n_options"],
        option_contrast=meta["option_contrast"],
        seed=seed + 20000,
        problem_id=base_problem.id + "-c1",
        controlled_tag_pair=tag_pair,
        cue_mode=preset.get("cue_mode"),
    )

    return {"f1": f1, "c1": c1}


def _generate_with_forced_state(
    family: dict,
    emotional_state: str,
    character: str,
    setting: str,
    difficulty: str,
    n_cues: int,
    n_options: int,
    option_contrast: str,
    seed: int,
    problem_id: str,
    controlled_tag_pair: list[str] | None = None,
    cue_mode: str | None = None,
) -> SocialProblem:
    """Generate a problem with specific forced parameters (for perturbations)."""
    rng = random.Random(seed)

    name = character
    state_info = EMOTIONAL_STATES[emotional_state]
    valence = state_info["valence"]

    # Pick cues
    cue_source = _get_cue_source(cue_mode)
    cue_templates = cue_source[emotional_state]["cues"]
    n_cues_actual = min(n_cues, len(cue_templates))
    selected_cues = rng.sample(cue_templates, n_cues_actual)

    if cue_mode == "second_person":
        cue_texts = selected_cues  # No {name} formatting
        scenario = "Someone says to you:\n" + "\n".join(cue_texts)
    else:
        cue_texts = [c.format(name=name) for c in selected_cues]
        # Build scenario
        situation = family["situation"]
        if "{object}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, object=obj)
        elif "{event}" in situation:
            event_valence_map = family.get("event_valence", {})
            matching = [e for e, v in event_valence_map.items() if v == valence]
            if not matching:
                matching = list(event_valence_map.keys())
            event = rng.choice(matching)
            situation = situation.format(name=name, event=event)
        elif "{setback}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, setback=obj, setting=setting)
        elif "{task}" in situation:
            obj = rng.choice(family["object_pool"])
            situation = situation.format(name=name, setting=setting, task=obj)
        else:
            situation = situation.format(name=name, setting=setting)
        cue_sentence = ". ".join(cue_texts) + "."
        scenario = f"{situation} {cue_sentence}"

    # Select tags and responses
    if option_contrast == "controlled":
        family_ctrl = CONTROLLED_RESPONSES.get(family["id"])
        if family_ctrl is None:
            raise ValueError(f"No controlled responses for family {family['id']}")
        if controlled_tag_pair:
            option_tags = list(controlled_tag_pair)
        else:
            option_tags = list(CONTROLLED_RESPONSE_TAGS)
        options = [family_ctrl[tag].format(name=name) for tag in option_tags]
        state_ranking = CONTROLLED_TAG_RANKINGS[emotional_state]
        tag_positions = {t: state_ranking.index(t) for t in option_tags}
        sorted_tags = sorted(option_tags, key=lambda t: tag_positions[t])
        tag_to_rank = {t: i for i, t in enumerate(sorted_tags)}
        ranking = [tag_to_rank[t] for t in option_tags]
    else:
        selected_tags = _select_tags(valence, n_options, option_contrast, rng)
        options = []
        option_tags = []
        for tag in selected_tags:
            text = family["responses"].get(tag)
            if text is None:
                continue
            options.append(text.format(name=name))
            option_tags.append(tag)
        # Fallback if not enough options
        if len(options) < 2:
            for tag in TAG_RANKINGS[valence]:
                if tag not in option_tags and tag in family["responses"]:
                    options.append(family["responses"][tag].format(name=name))
                    option_tags.append(tag)
                    if len(options) >= n_options:
                        break
        # Ranking
        full_ranking = TAG_RANKINGS[valence]
        tag_to_rank = {}
        rc = 0
        for t in full_ranking:
            if t in option_tags:
                tag_to_rank[t] = rc
                rc += 1
        ranking = [tag_to_rank.get(t, len(options) - 1) for t in option_tags]

    # Shuffle
    order = list(range(len(options)))
    rng.shuffle(order)
    options = [options[i] for i in order]
    option_tags = [option_tags[i] for i in order]
    ranking = [ranking[i] for i in order]

    best_idx = ranking.index(0)
    best_letter = chr(65 + best_idx)
    if option_contrast == "controlled":
        need = CONTROLLED_NEEDS[emotional_state]
        reasoning = [
            " and ".join(cue_texts) + ".",
            f"This suggests {name} is feeling {state_info['label']}.",
            f"Someone who is {state_info['label']} {need}.",
            f"Option {best_letter} best addresses this need.",
        ]
    else:
        reasoning = _build_reasoning_chain(
            name, emotional_state, valence, cue_texts, best_letter, option_tags[best_idx],
        )

    return SocialProblem(
        id=problem_id,
        scenario=scenario,
        question=family.get("question", "What do you say?"),
        options=options,
        ranking=ranking,
        option_tags=option_tags,
        reasoning=reasoning,
        sub_metric="S1",
        metadata={
            "task_type": "S1",
            "family_id": family["id"],
            "emotional_state": emotional_state,
            "valence": valence,
            "n_cues": n_cues_actual,
            "n_options": len(options),
            "option_contrast": option_contrast,
            "difficulty": difficulty,
            "character": name,
            "setting": setting,
            "seed": seed,
            "bench": "socialmini",
        },
    )


_ALL_STATES = list(EMOTIONAL_STATES.keys())


def generate_social_dataset(
    n: int,
    difficulties: list[str],
    split: str = "train",
    base_seed: int = 42,
    sub_metric: str = "S1",
) -> list[SocialProblem]:
    """Generate a dataset of social problems.

    For controlled difficulties (H1), emotional states are cycled equally
    to ensure the heuristic ceiling stays at chance.  For uncontrolled
    difficulties, states are sampled randomly as before.

    Args:
        n: Number of problems to generate
        difficulties: List of difficulty levels to sample from
        split: "train", "val", or "test"
        base_seed: Base random seed
        sub_metric: Which sub-metric to generate for

    Returns:
        List of SocialProblem objects
    """
    rng = random.Random(base_seed)
    problems = []

    # Detect if all difficulties are controlled (for balanced cycling)
    all_controlled = all(
        SOCIAL_DIFFICULTY_PRESETS[d]["option_contrast"] == "controlled"
        for d in difficulties
    )

    for i in range(n):
        difficulty = rng.choice(difficulties)
        seed = base_seed + i * 7  # Spread seeds
        pid = f"social-{split}-{i:04d}"

        # For controlled difficulties, cycle through emotional states
        forced_state = None
        if all_controlled:
            preset = SOCIAL_DIFFICULTY_PRESETS[difficulty]
            controlled_states = preset.get("controlled_states")
            if controlled_states:
                forced_state = controlled_states[i % len(controlled_states)]
            else:
                forced_state = _ALL_STATES[i % len(_ALL_STATES)]

        problem = generate_social_problem(
            difficulty=difficulty,
            seed=seed,
            problem_id=pid,
            sub_metric=sub_metric,
            emotional_state=forced_state,
        )
        problem.metadata["split"] = split
        problems.append(problem)

    return problems


# ---------------------------------------------------------------------------
# Heuristic control validation
# ---------------------------------------------------------------------------

def validate_heuristic_control(
    problems: list[SocialProblem],
    verbose: bool = True,
) -> dict:
    """Verify that a response-quality heuristic is controlled in the dataset.

    Computes the *heuristic ceiling*: best accuracy achievable by a model
    that looks at option texts but ignores the scenario / cues.

    For perfectly balanced controlled data, heuristic_ceiling == chance.

    Works on both controlled and uncontrolled datasets — on uncontrolled data
    the ceiling will be high, quantifying the confound.

    Args:
        problems: Generated SocialProblem instances.
        verbose: If True, print human-readable report.

    Returns:
        dict with heuristic_ceiling, chance, is_controlled, per-tag and
        per-state breakdowns.
    """
    from collections import Counter

    n = len(problems)
    if n == 0:
        return {"error": "empty problem list"}

    n_options = problems[0].n_options
    chance = 1.0 / n_options

    # Count how often each tag is the correct answer
    correct_tags: Counter[str] = Counter()
    state_counts: Counter[str] = Counter()
    state_best_tag: dict[str, str] = {}

    for p in problems:
        best_idx = p.best_option_index
        best_tag = p.option_tags[best_idx]
        correct_tags[best_tag] += 1

        state = p.metadata.get("emotional_state", "unknown")
        state_counts[state] += 1
        state_best_tag[state] = best_tag  # last seen — stable for controlled

    # Heuristic ceiling: always pick the most-frequently-correct tag
    most_common_tag, most_common_count = correct_tags.most_common(1)[0]
    heuristic_ceiling = most_common_count / n

    per_tag = {tag: count / n for tag, count in sorted(correct_tags.items())}

    is_controlled = heuristic_ceiling <= chance + 0.15

    result = {
        "n_problems": n,
        "n_options": n_options,
        "chance": chance,
        "heuristic_ceiling": heuristic_ceiling,
        "best_heuristic_tag": most_common_tag,
        "is_controlled": is_controlled,
        "per_tag_correct_rate": per_tag,
        "state_distribution": dict(state_counts),
        "state_best_tag": state_best_tag,
    }

    if verbose:
        print(f"\nHeuristic Control Validation")
        print(f"{'=' * 45}")
        print(f"  Problems: {n}, options: {n_options}, chance: {chance:.0%}")
        print(f"  Heuristic ceiling: {heuristic_ceiling:.1%}")
        print(f"  Best single-tag strategy: always pick '{most_common_tag}'")
        print(f"\n  Per-tag correct rate:")
        for tag, rate in sorted(per_tag.items()):
            marker = " <-- heuristic" if tag == most_common_tag else ""
            print(f"    {tag:<25} {rate:.1%}{marker}")
        print(f"\n  Per-state distribution:")
        for state in sorted(state_counts):
            best = state_best_tag.get(state, "?")
            print(f"    {state:<15} {state_counts[state]:>5} problems -> best = {best}")
        status = "PASS" if is_controlled else "FAIL"
        gap = heuristic_ceiling - chance
        print(f"\n  SANITY CHECK: {status}  (ceiling - chance = {gap:+.1%})")

    return result
