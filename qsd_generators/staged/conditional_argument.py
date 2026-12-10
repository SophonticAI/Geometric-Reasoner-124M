# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""QSD-backed 4-way conditional, contrapositive, disjunctive case-split, and specificity MCQ generator.

Covers the LogiQA Part B coverage-gated conditional sub-operations using exclusively
`qsd.classical_clause_consequence` and `qsd.specificity_override_query`. Every generated
item has 4 fixed options (`A`, `B`, `C`, `D`) where:
  - Exactly 1 option evaluates to `True` under the QSD oracle on the original premises;
  - All 3 distractors are oracle-verified non-derivable (`Unknown` or `False`);
  - A minimal load-bearing premise edit flips the unique `True` option to a different
    letter while leaving all 4 option strings unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Mapping, Sequence

from perturbation_paradigm.records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    sha256_prefixed_json,
)
from qsd import Atom, Rule, classical_clause_consequence, specificity_override_query

OPTION_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")
PROPOSITIONS: tuple[tuple[str, str, str], ...] = (
    ("audit", "the audit passes", "the audit does not pass"),
    ("backup", "the backup runs", "the backup does not run"),
    ("cache", "the cache warms", "the cache does not warm"),
    ("deploy", "the deployment proceeds", "the deployment does not proceed"),
    ("escrow", "the escrow clears", "the escrow does not clear"),
    ("filter", "the filter engages", "the filter does not engage"),
    ("gateway", "the gateway opens", "the gateway does not open"),
    ("harbor", "the harbor opens", "the harbor does not open"),
)


@dataclass(frozen=True)
class ConditionalMCQRow:
    """Oracle-verified 4-way conditional reasoning curriculum item."""

    example_id: str
    sub_operation: str
    question: str
    options: Mapping[str, str]
    steps: tuple[str, ...]
    answer: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "family_id": "logiqa_qsd",
            "sub_operation": self.sub_operation,
            "question": self.question,
            "options": dict(self.options),
            "steps": list(self.steps),
            "answer": self.answer,
        }


def _lit_text(prop_map: Mapping[str, tuple[str, str]], lit: tuple[str, bool]) -> str:
    pos_txt, neg_txt = prop_map[lit[0]]
    return pos_txt if lit[1] else neg_txt


def _format_mcq_prompt(passage: str, options: Mapping[str, str]) -> str:
    opt_block = " ".join(f"({k}) {options[k]}." for k in OPTION_LETTERS)
    return f"{passage} Question: Which statement must be true based strictly on the conditions above? {opt_block} Answer with A, B, C, or D."


def generate_conditional_mcq_pairs(
    *,
    n_items: int = 12,
    seed: int = 19,
) -> tuple[list[ConditionalMCQRow], list[PairRecord]]:
    """Synthesize de-novo QSD-verified 4-way conditional MCQs and option-preserving flip pairs."""
    rng = random.Random(seed)
    sub_ops = ("modus_ponens", "modus_tollens", "disjunctive_case_split", "specificity_override")
    contract = AnswerContract(kind="choice_k", labels=OPTION_LETTERS)

    rows: list[ConditionalMCQRow] = []
    pairs: list[PairRecord] = []

    for idx in range(n_items):
        sub_op = sub_ops[idx % len(sub_ops)]
        chosen_props = rng.sample(PROPOSITIONS, 6)
        prop_map = {key: (pos, neg) for key, pos, neg in chosen_props}
        keys = [k for k, _, _ in chosen_props]
        p0, p1, p2, p3, p4, p5 = keys

        letters = list(OPTION_LETTERS)
        rng.shuffle(letters)
        orig_win_letter, pert_win_letter, dist1_letter, dist2_letter = letters

        if sub_op == "modus_ponens":
            imps = [((p0, True), (p1, True)), ((p1, True), (p2, True)), ((p3, True), (p4, True))]
            disjs: list[tuple[tuple[str, bool], tuple[str, bool]]] = []
            orig_facts = [(p0, True)]
            pert_facts = [(p3, True)]
            option_lits = {
                orig_win_letter: (p2, True),
                pert_win_letter: (p4, True),
                dist1_letter: (p5, True),      # Unmentioned proposition
                dist2_letter: (p0, False),     # Polarity error
            }
            orig_passage = (
                f"If {_lit_text(prop_map, (p0, True))}, then {_lit_text(prop_map, (p1, True))}. "
                f"If {_lit_text(prop_map, (p1, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"If {_lit_text(prop_map, (p3, True))}, then {_lit_text(prop_map, (p4, True))}. "
                f"Suppose {_lit_text(prop_map, (p0, True))}."
            )
            pert_passage = (
                f"If {_lit_text(prop_map, (p0, True))}, then {_lit_text(prop_map, (p1, True))}. "
                f"If {_lit_text(prop_map, (p1, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"If {_lit_text(prop_map, (p3, True))}, then {_lit_text(prop_map, (p4, True))}. "
                f"Suppose {_lit_text(prop_map, (p3, True))}."
            )
        elif sub_op == "modus_tollens":
            imps = [((p0, True), (p1, True)), ((p1, True), (p2, True)), ((p2, True), (p3, True))]
            disjs = []
            orig_facts = [(p2, False)]
            pert_facts = [(p2, True)]
            option_lits = {
                orig_win_letter: (p0, False),  # Derived by 2-hop Modus Tollens from ~p2!
                pert_win_letter: (p3, True),   # Derived by Modus Ponens when p2 holds!
                dist1_letter: (p1, True),      # Affirming-consequent / false branch
                dist2_letter: (p4, False),     # Unrelated literal
            }
            base_rules_txt = (
                f"If {_lit_text(prop_map, (p0, True))}, then {_lit_text(prop_map, (p1, True))}. "
                f"If {_lit_text(prop_map, (p1, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"If {_lit_text(prop_map, (p2, True))}, then {_lit_text(prop_map, (p3, True))}."
            )
            orig_passage = f"{base_rules_txt} Observe that {_lit_text(prop_map, (p2, False))}."
            pert_passage = f"{base_rules_txt} Observe that {_lit_text(prop_map, (p2, True))}."
        elif sub_op == "disjunctive_case_split":
            imps = [
                ((p0, True), (p2, True)),
                ((p1, True), (p2, True)),
                ((p3, True), (p4, True)),
                ((p5, True), (p4, True)),
            ]
            orig_disjs = [((p0, True), (p1, True))]
            pert_disjs = [((p3, True), (p5, True))]
            orig_facts = []
            pert_facts = []
            option_lits = {
                orig_win_letter: (p2, True),
                pert_win_letter: (p4, True),
                dist1_letter: (p0, True),      # Single disjunct is not forced!
                dist2_letter: (p3, True),      # Single disjunct is not forced!
            }
            rules_txt = (
                f"If {_lit_text(prop_map, (p0, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"If {_lit_text(prop_map, (p1, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"If {_lit_text(prop_map, (p3, True))}, then {_lit_text(prop_map, (p4, True))}. "
                f"If {_lit_text(prop_map, (p5, True))}, then {_lit_text(prop_map, (p4, True))}."
            )
            orig_passage = f"{rules_txt} Either {_lit_text(prop_map, (p0, True))} or {_lit_text(prop_map, (p1, True))}."
            pert_passage = f"{rules_txt} Either {_lit_text(prop_map, (p3, True))} or {_lit_text(prop_map, (p5, True))}."
        else:
            # specificity_override: strict antecedent-footprint override S_1 > S_2
            spec_rules = (
                Rule(premises=(Atom(p0, ("sys",)),), conclusion=Atom(p2, ("sys",), negated=False)),
                Rule(
                    premises=(Atom(p0, ("sys",)), Atom(p1, ("sys",))),
                    conclusion=Atom(p2, ("sys",), negated=True),
                ),
            )
            orig_spec_facts = (Atom(p0, ("sys",)), Atom(p1, ("sys",)))
            pert_spec_facts = (Atom(p0, ("sys",)), Atom(p3, ("sys",)))
            option_atoms = {
                orig_win_letter: Atom(p2, ("sys",), negated=True),
                pert_win_letter: Atom(p2, ("sys",), negated=False),
                dist1_letter: Atom(p4, ("sys",), negated=False),
                dist2_letter: Atom(p5, ("sys",), negated=False),
            }
            options_txt = {
                orig_win_letter: _lit_text(prop_map, (p2, False)),
                pert_win_letter: _lit_text(prop_map, (p2, True)),
                dist1_letter: _lit_text(prop_map, (p4, True)),
                dist2_letter: _lit_text(prop_map, (p5, True)),
            }
            orig_verdicts = {
                k: specificity_override_query(orig_spec_facts, spec_rules, atom, mode="open_ternary")[0]
                for k, atom in option_atoms.items()
            }
            pert_verdicts = {
                k: specificity_override_query(pert_spec_facts, spec_rules, atom, mode="open_ternary")[0]
                for k, atom in option_atoms.items()
            }
            assert [k for k, v in orig_verdicts.items() if v == "True"] == [orig_win_letter]
            assert [k for k, v in pert_verdicts.items() if v == "True"] == [pert_win_letter]

            rules_txt = (
                f"Normally, if {_lit_text(prop_map, (p0, True))}, then {_lit_text(prop_map, (p2, True))}. "
                f"However, if both {_lit_text(prop_map, (p0, True))} and {_lit_text(prop_map, (p1, True))}, "
                f"then {_lit_text(prop_map, (p2, False))}."
            )
            orig_passage = f"{rules_txt} Both {_lit_text(prop_map, (p0, True))} and {_lit_text(prop_map, (p1, True))}."
            pert_passage = f"{rules_txt} Both {_lit_text(prop_map, (p0, True))} and {_lit_text(prop_map, (p3, True))}."
            steps = (
                f"Base rule derives {_lit_text(prop_map, (p2, True))} from {{{p0}}}.",
                f"Specific rule derives {_lit_text(prop_map, (p2, False))} from strict superset {{{p0}, {p1}}}, overriding the default.",
                f"Unique valid option is {orig_win_letter}.",
            )
            item_id = f"logiqa-qsd-{sub_op}-{seed}-{idx:04d}"
            orig_prompt = _format_mcq_prompt(orig_passage, options_txt)
            pert_prompt = _format_mcq_prompt(pert_passage, options_txt)
            row = ConditionalMCQRow(
                example_id=item_id,
                sub_operation=sub_op,
                question=orig_prompt,
                options={k: options_txt[k] for k in OPTION_LETTERS},
                steps=steps,
                answer=orig_win_letter,
            )
            rows.append(row)
            orig_sha = sha256_prefixed_json(row.to_dict())
            pert_sha = sha256_prefixed_json({"perturbed_prompt": pert_prompt, "perturbed_answer": pert_win_letter})
            pairs.append(
                PairRecord(
                    pair_id=f"{item_id}-pair",
                    family="logiqa_qsd",
                    expected_behavior="flip",
                    answer_contract=contract,
                    original=PairSide(prompt=orig_prompt, answer=orig_win_letter),
                    perturbed=PairSide(prompt=pert_prompt, answer=pert_win_letter),
                    source=SourceRef(
                        benchmark="logiqa_qsd",
                        source_item_id=item_id,
                        license="CC-BY-4.0",
                        citation="Michels (2026), Sophontic's Geometric Reasoner & Quantitative Symbolic Dynamics",
                        source_artifact_sha256=orig_sha,
                    ),
                    validation=ValidationRef(
                        original_record_sha256=orig_sha,
                        perturbed_construction_sha256=pert_sha,
                    ),
                    ext={
                        "x-qsd-operators": "sup,Cl,neg,pol",
                        "x-qsd-sub-operation": sub_op,
                    },
                )
            )
            continue

        # Evaluate classical_clause_consequence across all 4 options on both sides:
        options_txt = {k: _lit_text(prop_map, lit) for k, lit in option_lits.items()}
        cur_orig_disjs = orig_disjs if sub_op == "disjunctive_case_split" else disjs
        cur_pert_disjs = pert_disjs if sub_op == "disjunctive_case_split" else disjs

        orig_eval = {
            k: classical_clause_consequence(orig_facts, imps, cur_orig_disjs, lit, mode="open_ternary")
            for k, lit in option_lits.items()
        }
        pert_eval = {
            k: classical_clause_consequence(pert_facts, imps, cur_pert_disjs, lit, mode="open_ternary")
            for k, lit in option_lits.items()
        }
        assert [k for k, (lbl, _) in orig_eval.items() if lbl == "True"] == [orig_win_letter]
        assert [k for k, (lbl, _) in pert_eval.items() if lbl == "True"] == [pert_win_letter]

        trace = orig_eval[orig_win_letter][1]
        steps = tuple(list(trace) + [f"Unique entailed option is {orig_win_letter}."])
        item_id = f"logiqa-qsd-{sub_op}-{seed}-{idx:04d}"
        orig_prompt = _format_mcq_prompt(orig_passage, options_txt)
        pert_prompt = _format_mcq_prompt(pert_passage, options_txt)

        row = ConditionalMCQRow(
            example_id=item_id,
            sub_operation=sub_op,
            question=orig_prompt,
            options={k: options_txt[k] for k in OPTION_LETTERS},
            steps=steps,
            answer=orig_win_letter,
        )
        rows.append(row)

        orig_sha = sha256_prefixed_json(row.to_dict())
        pert_sha = sha256_prefixed_json({"perturbed_prompt": pert_prompt, "perturbed_answer": pert_win_letter})
        pairs.append(
            PairRecord(
                pair_id=f"{item_id}-pair",
                family="logiqa_qsd",
                expected_behavior="flip",
                answer_contract=contract,
                original=PairSide(prompt=orig_prompt, answer=orig_win_letter),
                perturbed=PairSide(prompt=pert_prompt, answer=pert_win_letter),
                source=SourceRef(
                    benchmark="logiqa_qsd",
                    source_item_id=item_id,
                    license="CC-BY-4.0",
                    citation="Michels (2026), Sophontic's Geometric Reasoner & Quantitative Symbolic Dynamics",
                    source_artifact_sha256=orig_sha,
                ),
                validation=ValidationRef(
                    original_record_sha256=orig_sha,
                    perturbed_construction_sha256=pert_sha,
                ),
                ext={
                    "x-qsd-operators": "Cl,neg,disj,pol",
                    "x-qsd-sub-operation": sub_op,
                },
            )
        )

    return rows, pairs
