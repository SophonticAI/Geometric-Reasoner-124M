# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""QSD-backed staged-learning & heuristic-null generators across the five public reasoning families."""

from .conditional_argument import ConditionalMCQRow, generate_conditional_mcq_pairs
from .horn_cwa_owa import HornCurriculumRow, generate_horn_curriculum_and_pairs
from .passage_counterfactual import (
    SYNTHETIC_PASSAGE_TEMPLATES,
    PassageAuditVerdict,
    PassageSupportCandidate,
    audit_passage_counterfactual,
    generate_boolq_counterfactual_pairs,
)
from .relational_kinship import (
    ANSWER_RELATIONS,
    EDGE_RELATIONS,
    KINSHIP_RELATIONAL_SYSTEM,
    DerangedCodebook,
    KinshipCurriculumRow,
    build_deranged_codebook,
    generate_kinship_chains_and_pairs,
)

__all__ = [
    "ANSWER_RELATIONS",
    "ConditionalMCQRow",
    "DerangedCodebook",
    "EDGE_RELATIONS",
    "HornCurriculumRow",
    "KINSHIP_RELATIONAL_SYSTEM",
    "KinshipCurriculumRow",
    "PassageAuditVerdict",
    "PassageSupportCandidate",
    "SYNTHETIC_PASSAGE_TEMPLATES",
    "audit_passage_counterfactual",
    "build_deranged_codebook",
    "generate_boolq_counterfactual_pairs",
    "generate_conditional_mcq_pairs",
    "generate_horn_curriculum_and_pairs",
    "generate_kinship_chains_and_pairs",
]
