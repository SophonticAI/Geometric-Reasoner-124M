# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""BoolQ Part B passage-support counterfactual validator & deterministic PairRecord/v1 builder.

Implements the deterministic pass/reject gates from Paper 13 (`13. BOOLQ_COUNTERFACTUAL_PROTOCOL.md`):
  1. Exact unique load-bearing support-span replacement inside the passage;
  2. Bounded token-edit ratio (`<= max_edit_ratio`, default `0.35`) so the passage context holds;
  3. Question-to-passage lexical Jaccard neutrality (`|J_orig - J_pert| <= max_jaccard_drift`) so
     word-overlap heuristics cannot solve the counterfactual flip;
  4. Zero literal answer-word (`yes` / `no`) injection into the edited span.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from perturbation_paradigm.records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    sha256_prefixed_json,
)


@dataclass(frozen=True)
class PassageSupportCandidate:
    """Candidate passage-support counterfactual pair for deterministic Part B auditing."""

    item_id: str
    question: str
    original_passage: str
    support_span: str
    replacement_span: str
    original_answer: str
    perturbed_answer: str


@dataclass(frozen=True)
class PassageAuditVerdict:
    """Deterministic validation result for a passage-support counterfactual candidate."""

    accepted: bool
    reason: str
    edit_ratio: float
    jaccard_drift: float


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def audit_passage_counterfactual(
    candidate: PassageSupportCandidate,
    *,
    max_edit_ratio: float = 0.35,
    max_jaccard_drift: float = 0.08,
) -> PassageAuditVerdict:
    """Validate a BoolQ-style passage counterfactual candidate against Part B structural gates."""
    if candidate.original_answer not in ("yes", "no") or candidate.perturbed_answer not in ("yes", "no"):
        return PassageAuditVerdict(False, "answers must be in {'yes', 'no'}", 1.0, 1.0)
    if candidate.original_answer == candidate.perturbed_answer:
        return PassageAuditVerdict(False, "counterfactual must flip answer polarity", 0.0, 0.0)
    occurrences = candidate.original_passage.count(candidate.support_span)
    if occurrences != 1:
        return PassageAuditVerdict(
            False, f"support_span must occur exactly once (found {occurrences})", 1.0, 1.0
        )

    rep_tokens = set(_tokens(candidate.replacement_span)) - set(_tokens(candidate.support_span))
    if {"yes", "no"} & rep_tokens:
        return PassageAuditVerdict(False, "replacement_span injects literal yes/no token", 1.0, 1.0)

    perturbed_passage = candidate.original_passage.replace(
        candidate.support_span, candidate.replacement_span, 1
    )
    orig_toks = _tokens(candidate.original_passage)
    span_toks = _tokens(candidate.support_span)
    rep_toks = _tokens(candidate.replacement_span)
    edit_ratio = max(len(span_toks), len(rep_toks)) / max(len(orig_toks), 1)
    if edit_ratio > max_edit_ratio:
        return PassageAuditVerdict(
            False, f"span edit ratio {edit_ratio:.3f} exceeds {max_edit_ratio:.3f}", edit_ratio, 0.0
        )

    q_toks = _tokens(candidate.question)
    j_orig = _jaccard(q_toks, orig_toks)
    j_pert = _jaccard(q_toks, _tokens(perturbed_passage))
    j_drift = abs(j_orig - j_pert)
    if j_drift > max_jaccard_drift:
        return PassageAuditVerdict(
            False,
            f"question-passage Jaccard drift {j_drift:.3f} exceeds {max_jaccard_drift:.3f}",
            edit_ratio,
            j_drift,
        )

    return PassageAuditVerdict(True, "ok", edit_ratio, j_drift)


SYNTHETIC_PASSAGE_TEMPLATES: tuple[PassageSupportCandidate, ...] = (
    PassageSupportCandidate(
        item_id="boolq-qsd-0001",
        question="does the regional rail line operate overnight on weekdays",
        original_passage=(
            "The Northern Regional Rail Corridor connects seven commuter stations between the harbor "
            "and the university district. Trains depart every twenty minutes from early morning until "
            "midnight, and weekday service continues hourly throughout the overnight hours for shift workers."
        ),
        support_span="weekday service continues hourly throughout the overnight hours",
        replacement_span="weekday service suspends completely during the overnight hours",
        original_answer="yes",
        perturbed_answer="no",
    ),
    PassageSupportCandidate(
        item_id="boolq-qsd-0002",
        question="is a separate permit required to camp in the alpine basin",
        original_passage=(
            "Visitors entering Cedar Peak Reserve pay a standard trailhead conservation fee at the "
            "ranger kiosk. Day hikers may access all marked ridge trails with that receipt, while "
            "overnight visitors do not need a separate backcountry permit to camp in the alpine basin."
        ),
        support_span="do not need a separate backcountry permit",
        replacement_span="must obtain a separate backcountry permit",
        original_answer="no",
        perturbed_answer="yes",
    ),
    PassageSupportCandidate(
        item_id="boolq-qsd-0003",
        question="can glass containers be recycled in the municipal blue bins",
        original_passage=(
            "Under the updated municipal waste ordinance, households sort paperboard, aluminum cans, "
            "and rinsed plastic bottles into curbside blue bins collected every Tuesday. Clean glass "
            "containers are accepted directly inside the municipal blue bins alongside metal cans."
        ),
        support_span="are accepted directly inside",
        replacement_span="are excluded completely from",
        original_answer="yes",
        perturbed_answer="no",
    ),
    PassageSupportCandidate(
        item_id="boolq-qsd-0004",
        question="does the botanical conservatory charge admission on Sundays",
        original_passage=(
            "The civic botanical conservatory houses three climate-controlled pavilions displaying "
            "cloud-forest orchids, arid succulents, and coastal ferns. Standard adult tickets fund "
            "horticultural maintenance Tuesday through Saturday, whereas admission is waived for all visitors on Sundays."
        ),
        support_span="admission is waived for all visitors",
        replacement_span="standard admission is charged to all visitors",
        original_answer="no",
        perturbed_answer="yes",
    ),
)


def generate_boolq_counterfactual_pairs(
    candidates: Sequence[PassageSupportCandidate] = SYNTHETIC_PASSAGE_TEMPLATES,
) -> list[PairRecord]:
    """Audit and emit verified BoolQ-style passage-support counterfactual `PairRecord/v1` pairs."""
    contract = AnswerContract(kind="choice_2", labels=("yes", "no"))
    pairs: list[PairRecord] = []
    for cand in candidates:
        verdict = audit_passage_counterfactual(cand)
        if not verdict.accepted:
            raise ValueError(f"Candidate {cand.item_id} failed Part B gate: {verdict.reason}")
        pert_passage = cand.original_passage.replace(cand.support_span, cand.replacement_span, 1)
        orig_prompt = f"Passage: {cand.original_passage}\nQuestion: {cand.question}?\nAnswer yes or no:"
        pert_prompt = f"Passage: {pert_passage}\nQuestion: {cand.question}?\nAnswer yes or no:"
        orig_sha = sha256_prefixed_json(
            {
                "item_id": cand.item_id,
                "question": cand.question,
                "passage": cand.original_passage,
                "answer": cand.original_answer,
            }
        )
        pert_sha = sha256_prefixed_json(
            {
                "perturbed_passage": pert_passage,
                "perturbed_answer": cand.perturbed_answer,
                "edit_ratio": round(verdict.edit_ratio, 6),
                "jaccard_drift": round(verdict.jaccard_drift, 6),
            }
        )
        pairs.append(
            PairRecord(
                pair_id=f"{cand.item_id}-pair",
                family="boolq_qsd",
                expected_behavior="flip",
                answer_contract=contract,
                original=PairSide(prompt=orig_prompt, answer=cand.original_answer),
                perturbed=PairSide(prompt=pert_prompt, answer=cand.perturbed_answer),
                source=SourceRef(
                    benchmark="boolq_qsd_synthetic",
                    source_item_id=cand.item_id,
                    license="CC-BY-4.0",
                    citation="Michels (2026), Sophontic's Geometric Reasoner (Paper 13 Protocol)",
                    source_artifact_sha256=orig_sha,
                ),
                validation=ValidationRef(
                    original_record_sha256=orig_sha,
                    perturbed_construction_sha256=pert_sha,
                ),
                ext={
                    "x-boolq-edit-ratio": round(verdict.edit_ratio, 4),
                    "x-boolq-jaccard-drift": round(verdict.jaccard_drift, 4),
                    "x-boolq-changed-before": cand.support_span,
                    "x-boolq-changed-after": cand.replacement_span,
                },
            )
        )
    return pairs
