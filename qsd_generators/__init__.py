# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../LICENSE.

"""Public QSD-backed heuristic-null & counterfactual synthetic curriculum generators."""

from .minibench import (
    DIFFICULTY_PRESETS,
    Problem,
    SocialProblem,
    generate_dataset,
    generate_minibench_pairs,
    generate_problem,
    verify_problem,
)
from .staged import (
    ANSWER_RELATIONS,
    EDGE_RELATIONS,
    KINSHIP_RELATIONAL_SYSTEM,
    SYNTHETIC_PASSAGE_TEMPLATES,
    ConditionalMCQRow,
    DerangedCodebook,
    HornCurriculumRow,
    KinshipCurriculumRow,
    PassageAuditVerdict,
    PassageSupportCandidate,
    audit_passage_counterfactual,
    build_deranged_codebook,
    generate_boolq_counterfactual_pairs,
    generate_conditional_mcq_pairs,
    generate_horn_curriculum_and_pairs,
    generate_kinship_chains_and_pairs,
)

__all__ = [
    "ANSWER_RELATIONS",
    "ConditionalMCQRow",
    "DIFFICULTY_PRESETS",
    "DerangedCodebook",
    "EDGE_RELATIONS",
    "HornCurriculumRow",
    "KINSHIP_RELATIONAL_SYSTEM",
    "KinshipCurriculumRow",
    "PassageAuditVerdict",
    "PassageSupportCandidate",
    "Problem",
    "SYNTHETIC_PASSAGE_TEMPLATES",
    "SocialProblem",
    "audit_passage_counterfactual",
    "build_deranged_codebook",
    "generate_boolq_counterfactual_pairs",
    "generate_conditional_mcq_pairs",
    "generate_dataset",
    "generate_horn_curriculum_and_pairs",
    "generate_kinship_chains_and_pairs",
    "generate_minibench_pairs",
    "generate_problem",
    "verify_problem",
]
