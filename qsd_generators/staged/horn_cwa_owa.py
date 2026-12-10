# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""QSD-backed Horn CWA & Stratified-NAF / OWA Unknown staged curriculum & counterfactual pair generator.

Covers the RuleTaker (closed-world binary) and ProofWriter (locally stratified NAF &
open-world ternary `True` / `False` / `Unknown`) operation families using exclusively
the public `qsd` Epoch-I reference kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Sequence

from perturbation_paradigm.records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    sha256_prefixed_json,
)
from qsd import (
    Atom,
    Rule,
    apply_policy,
    closure_with_provenance,
    closure_with_provenance_stratified,
    derive_grid,
    minimal_support_dag,
    negate,
)

ENTITIES: tuple[str, ...] = ("Alex", "Blair", "Casey", "Devon", "Ellis", "Finley")
PREDICATES: tuple[str, ...] = (
    "amber",
    "brisk",
    "calm",
    "candid",
    "daring",
    "eager",
    "earnest",
    "fluent",
    "gentle",
    "hardy",
    "keen",
    "loyal",
    "lucid",
    "nimble",
    "poised",
    "serene",
    "steady",
    "subtle",
    "uplifted",
    "vivid",
)


@dataclass(frozen=True)
class HornCurriculumRow:
    """Oracle-verified staged Horn / Stratified-NAF curriculum item."""

    example_id: str
    family_id: str
    policy_mode: str
    question: str
    steps: tuple[str, ...]
    answer: str
    depth: int
    naf_used: bool
    marginal_signature: tuple[int, int, int, bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "family_id": self.family_id,
            "policy_mode": self.policy_mode,
            "question": self.question,
            "steps": list(self.steps),
            "answer": self.answer,
            "meta": {
                "depth": self.depth,
                "n_steps": len(self.steps),
                "naf_used": self.naf_used,
                "marginal_signature": list(self.marginal_signature),
            },
        }


def render_atom(atom: Atom) -> str:
    subj = atom.args[0] if atom.args else "someone"
    if subj.startswith("?"):
        return f"they are {'not ' if atom.negated else ''}{atom.predicate}"
    return f"{subj} is {'not ' if atom.negated else ''}{atom.predicate}."


def render_rule(rule: Rule, *, naf_rule: bool = False) -> str:
    clauses: list[str] = []
    for idx, prem in enumerate(rule.premises):
        subj_word = "someone" if idx == 0 else "they"
        if naf_rule and prem.negated:
            clauses.append(f"it is not provable that {subj_word} {'is' if subj_word == 'someone' else 'are'} {prem.predicate}")
        else:
            copula = "is" if subj_word == "someone" else "are"
            neg_str = "not " if prem.negated else ""
            clauses.append(f"{subj_word} {copula} {neg_str}{prem.predicate}")
    conc = rule.conclusion
    conc_neg = "not " if conc.negated else ""
    return f"If {' and '.join(clauses)} then they are {conc_neg}{conc.predicate}."


def _evaluate_theory(
    facts: Sequence[Atom],
    rules: Sequence[Rule],
    query: Atom,
    *,
    policy_mode: str,
    use_naf: bool,
) -> tuple[str, tuple[str, ...]]:
    entities = sorted({a for f in facts for a in f.args} | set(query.args))
    if use_naf:
        closed, prov = closure_with_provenance_stratified(facts, rules, entities=entities)
    else:
        closed, prov = closure_with_provenance(facts, rules)
    label = apply_policy(closed, query, mode=policy_mode)

    target_atom: Atom | None = None
    if query in closed:
        target_atom = query
    elif negate(query) in closed:
        target_atom = negate(query)

    steps: list[str] = []
    if target_atom is not None:
        dag = minimal_support_dag(facts, prov, target_atom)
        fact_set = set(facts)
        for node in dag:
            if node in fact_set:
                steps.append(f"Given: {render_atom(node)}")
            elif node in prov:
                rule_used, ground_prems = prov[node]
                prem_txt = " ".join(render_atom(p) for p in ground_prems)
                steps.append(f"From {prem_txt} apply rule to derive: {render_atom(node)}")
        steps.append(f"Query '{render_atom(query)}' resolves to {label}.")
    else:
        for f in facts[:2]:
            steps.append(f"Given: {render_atom(f)}")
        steps.append(
            f"Closure completes without deriving '{render_atom(query)}' or its negation; under {policy_mode}, the answer is {label}."
        )
    return label, tuple(steps)


def _format_prompt(
    facts: Sequence[Atom],
    rules: Sequence[Rule],
    naf_flags: Sequence[bool],
    query: Atom,
    policy_mode: str,
) -> str:
    fact_sents = [render_atom(f) for f in facts]
    rule_sents = [render_rule(r, naf_rule=is_naf) for r, is_naf in zip(rules, naf_flags)]
    instruction = (
        "Answer True or False under the closed-world assumption."
        if policy_mode == "closed_binary"
        else "Answer True, False, or Unknown based strictly on what follows from the premises."
    )
    return " ".join(fact_sents + rule_sents) + f" Question: {render_atom(query)} {instruction}"


def generate_horn_curriculum_and_pairs(
    *,
    policy_mode: str = "closed_binary",
    include_naf: bool = False,
    n_theories: int = 12,
    min_depth: int = 1,
    max_depth: int = 3,
    seed: int = 7,
) -> tuple[list[HornCurriculumRow], list[PairRecord]]:
    """Synthesize balanced QSD-verified Horn / Stratified-NAF curricula and marginal-matched flip pairs."""
    if policy_mode not in ("closed_binary", "open_ternary"):
        raise ValueError(f"policy_mode must be 'closed_binary' or 'open_ternary', got {policy_mode!r}")

    # Verify QSD obligation grid coverage for (Cl, neg, pol)
    _ = derive_grid(("Cl", "neg", "pol"), depth_min=0, depth_max=max_depth)

    rng = random.Random(seed)
    target_labels = ("True", "False") if policy_mode == "closed_binary" else ("True", "False", "Unknown")
    family_id = "ruletaker_qsd" if policy_mode == "closed_binary" and not include_naf else "proofwriter_qsd"
    contract = (
        AnswerContract(kind="boolean", labels=("True", "False"))
        if policy_mode == "closed_binary"
        else AnswerContract(kind="choice_k", labels=("True", "False", "Unknown"))
    )

    curriculum: list[HornCurriculumRow] = []
    pairs: list[PairRecord] = []

    for idx in range(n_theories):
        desired_label = target_labels[idx % len(target_labels)]
        depth = rng.randint(min_depth, max_depth)
        if 2 * (depth + 1) + 4 > len(PREDICATES):
            raise ValueError(f"max_depth={max_depth} exceeds available predicate pool")
        hero, foil = rng.sample(ENTITIES, 2)
        preds = rng.sample(PREDICATES, 2 * (depth + 1) + 4)
        chain_preds = preds[: depth + 1]
        twin_preds = preds[depth + 1 : 2 * (depth + 1)]
        blocker_a, blocker_b, foil_pred_1, foil_pred_2 = preds[2 * (depth + 1) :]
        use_naf_here = bool(
            include_naf
            and (((idx // 2 + idx) % 2 == 1) if len(target_labels) == 2 else (idx % 2 == 1))
        )

        if policy_mode == "open_ternary":
            if desired_label == "False":
                chain_terminal_neg = True
            elif desired_label == "True":
                chain_terminal_neg = False
            else:
                chain_terminal_neg = bool(rng.choice((False, True)))
            twin_terminal_neg = not chain_terminal_neg
        else:
            chain_terminal_neg = False
            twin_terminal_neg = False

        raw_rules: list[tuple[Rule, bool]] = []
        for seq_preds, seq_blocker, seq_term_neg in (
            (chain_preds, blocker_a, chain_terminal_neg),
            (twin_preds, blocker_b, twin_terminal_neg),
        ):
            for hop in range(depth):
                is_terminal = hop == depth - 1
                neg_head = bool(is_terminal and seq_term_neg)
                if use_naf_here and is_terminal:
                    raw_rules.append(
                        (
                            Rule(
                                premises=(
                                    Atom(seq_preds[hop], ("?x",)),
                                    Atom(seq_blocker, ("?x",), negated=True),
                                ),
                                conclusion=Atom(seq_preds[hop + 1], ("?x",), negated=neg_head),
                            ),
                            True,
                        )
                    )
                else:
                    raw_rules.append(
                        (
                            Rule(
                                premises=(Atom(seq_preds[hop], ("?x",)),),
                                conclusion=Atom(seq_preds[hop + 1], ("?x",), negated=neg_head),
                            ),
                            False,
                        )
                    )

        rule_order = list(range(len(raw_rules)))
        rng.shuffle(rule_order)
        rules = [raw_rules[i][0] for i in rule_order]
        naf_flags = [raw_rules[i][1] for i in rule_order]

        query = Atom(chain_preds[-1], (hero,))
        if desired_label in ("True", "False") and (policy_mode == "open_ternary" or desired_label == "True"):
            base_orig_facts = (
                Atom(chain_preds[0], (hero,)),
                Atom(foil_pred_1, (foil,)),
                Atom(foil_pred_2, (foil,)),
            )
            base_pert_facts = (
                Atom(twin_preds[0], (hero,)),
                Atom(foil_pred_1, (foil,)),
                Atom(foil_pred_2, (foil,)),
            )
        else:
            base_orig_facts = (
                Atom(twin_preds[0], (hero,)),
                Atom(foil_pred_1, (foil,)),
                Atom(foil_pred_2, (foil,)),
            )
            base_pert_facts = (
                Atom(chain_preds[0], (hero,)),
                Atom(foil_pred_1, (foil,)),
                Atom(foil_pred_2, (foil,)),
            )

        fact_order = [0, 1, 2]
        rng.shuffle(fact_order)
        orig_facts = tuple(base_orig_facts[i] for i in fact_order)
        pert_facts = tuple(base_pert_facts[i] for i in fact_order)

        orig_ans, orig_steps = _evaluate_theory(
            orig_facts, rules, query, policy_mode=policy_mode, use_naf=use_naf_here
        )
        pert_ans, _ = _evaluate_theory(
            pert_facts, rules, query, policy_mode=policy_mode, use_naf=use_naf_here
        )
        assert orig_ans == desired_label and orig_ans != pert_ans

        marginal_sig = (
            len(orig_facts),
            sum(1 for f in orig_facts if f.negated),
            len(rules),
            query.negated,
        )
        pert_sig = (
            len(pert_facts),
            sum(1 for f in pert_facts if f.negated),
            len(rules),
            query.negated,
        )
        assert marginal_sig == pert_sig, "Counterfactual pair must preserve surface marginal counts"

        orig_prompt = _format_prompt(orig_facts, rules, naf_flags, query, policy_mode)
        pert_prompt = _format_prompt(pert_facts, rules, naf_flags, query, policy_mode)

        row = HornCurriculumRow(
            example_id=f"{family_id}-{seed}-{idx:04d}",
            family_id=family_id,
            policy_mode=policy_mode,
            question=orig_prompt,
            steps=orig_steps,
            answer=orig_ans,
            depth=depth,
            naf_used=use_naf_here,
            marginal_signature=marginal_sig,
        )
        curriculum.append(row)

        orig_sha = sha256_prefixed_json(row.to_dict())
        pert_sha = sha256_prefixed_json({"perturbed_prompt": pert_prompt, "perturbed_answer": pert_ans})
        pairs.append(
            PairRecord(
                pair_id=f"{family_id}-pair-{seed}-{idx:04d}",
                family=family_id,
                expected_behavior="flip",
                answer_contract=contract,
                original=PairSide(prompt=orig_prompt, answer=orig_ans),
                perturbed=PairSide(prompt=pert_prompt, answer=pert_ans),
                source=SourceRef(
                    benchmark=family_id,
                    source_item_id=row.example_id,
                    license="CC-BY-4.0",
                    citation="Michels (2026), Sophontic's Geometric Reasoner & Quantitative Symbolic Dynamics",
                    source_artifact_sha256=orig_sha,
                ),
                validation=ValidationRef(
                    original_record_sha256=orig_sha,
                    perturbed_construction_sha256=pert_sha,
                ),
                ext={
                    "x-qsd-operators": "Cl,neg,pol",
                    "x-qsd-policy-mode": policy_mode,
                    "x-qsd-depth": depth,
                    "x-qsd-naf-used": use_naf_here,
                    "x-qsd-marginal-matched": True,
                },
            )
        )

    return curriculum, pairs
