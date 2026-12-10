# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""MiniBench (`ConvergeMini`, `DivergeMini`, & `SocialBenchMini`) generators, verifiers, and pair builders."""

from .converge import generate_c1, generate_c2, generate_c4
from .diverge import generate_d1, generate_d2, generate_d3
from .generate import DIFFICULTY_PRESETS, generate_dataset, generate_problem
from .pairs import generate_minibench_pairs
from .social_types import SocialProblem
from .types import Problem
from .verify import parse_premises, verify_problem

__all__ = [
    "DIFFICULTY_PRESETS",
    "Problem",
    "SocialProblem",
    "generate_c1",
    "generate_c2",
    "generate_c4",
    "generate_d1",
    "generate_d2",
    "generate_d3",
    "generate_dataset",
    "generate_minibench_pairs",
    "generate_problem",
    "parse_premises",
    "verify_problem",
]
