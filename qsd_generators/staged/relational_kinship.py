# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../../LICENSE.

"""QSD-backed relational kinship generator with strict-uniqueness gating and deranged codebooks.

Demonstrates how `qsd.RelationalSystem` + `qsd.validate_relation_graph(...).is_strictly_unique()`
and SHA-pinned fixed-point-free (`e_NN != p_NN != a_NN`) codebooks eliminate both parallel-path
label ambiguity and parallel-index shortcut leakage on 18-way kinship chains (CLUTRR family).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Iterable, Sequence

from perturbation_paradigm.records import (
    AnswerContract,
    PairRecord,
    PairSide,
    SourceRef,
    ValidationRef,
    sha256_prefixed_json,
)
from qsd import (
    RelationalSystem,
    check_partial_magma_associativity,
    project_relation,
    validate_relation_graph,
)

ANSWER_RELATIONS: tuple[str, ...] = (
    "aunt",
    "brother",
    "daughter",
    "daughter-in-law",
    "father",
    "father-in-law",
    "granddaughter",
    "grandfather",
    "grandmother",
    "grandson",
    "mother",
    "mother-in-law",
    "nephew",
    "niece",
    "sister",
    "son",
    "son-in-law",
    "uncle",
)

EDGE_RELATIONS: tuple[str, ...] = ANSWER_RELATIONS + ("husband", "wife")

KINSHIP_RELATIONAL_SYSTEM = RelationalSystem(
    surface_to_meta={
        "son": "child",
        "daughter": "child",
        "father": "inv-child",
        "mother": "inv-child",
        "grandson": "grand",
        "granddaughter": "grand",
        "grandfather": "inv-grand",
        "grandmother": "inv-grand",
        "brother": "sibling",
        "sister": "sibling",
        "husband": "partner",
        "wife": "partner",
        "nephew": "collateral",
        "niece": "collateral",
        "uncle": "inv-collateral",
        "aunt": "inv-collateral",
        "son-in-law": "affinal",
        "daughter-in-law": "affinal",
        "father-in-law": "inv-affinal",
        "mother-in-law": "inv-affinal",
    },
    meta_to_surface={
        "child": {"male": "son", "female": "daughter"},
        "inv-child": {"male": "father", "female": "mother"},
        "grand": {"male": "grandson", "female": "granddaughter"},
        "inv-grand": {"male": "grandfather", "female": "grandmother"},
        "sibling": {"male": "brother", "female": "sister"},
        "collateral": {"male": "nephew", "female": "niece"},
        "inv-collateral": {"male": "uncle", "female": "aunt"},
        "affinal": {"male": "son-in-law", "female": "daughter-in-law"},
        "inv-affinal": {"male": "father-in-law", "female": "mother-in-law"},
    },
    composition_rules={
        "child": {
            "child": "grand",
            "partner": "affinal",
            "sibling": "child",
            "inv-collateral": "sibling",
            "inv-grand": "inv-child",
        },
        "inv-child": {
            "child": "sibling",
            "inv-child": "inv-grand",
            "sibling": "inv-collateral",
        },
        "partner": {
            "inv-child": "inv-affinal",
            "grand": "grand",
            "child": "child",
        },
        "sibling": {
            "sibling": "sibling",
            "inv-grand": "inv-grand",
            "child": "collateral",
            "inv-child": "inv-child",
        },
        "grand": {
            "sibling": "grand",
        },
    },
    inverse_rules={
        "child": "inv-child",
        "inv-child": "child",
        "grand": "inv-grand",
        "inv-grand": "grand",
        "collateral": "inv-collateral",
        "inv-collateral": "collateral",
        "affinal": "inv-affinal",
        "inv-affinal": "affinal",
    },
    symmetric_relations=frozenset({"sibling", "partner"}),
)

NAMES_BY_GENDER: dict[str, tuple[str, ...]] = {
    "male": ("Arthur", "Benjamin", "Charles", "Daniel", "Edward", "Frederick", "George"),
    "female": ("Alice", "Beatrice", "Clara", "Diana", "Eleanor", "Florence", "Grace"),
}


@dataclass(frozen=True)
class DerangedCodebook:
    """Fixed-point-free decorrelated codebook (`e_NN`, `p_NN`, `a_NN`)."""

    seed: str
    e_perm: tuple[int, ...]
    p_perm: tuple[int, ...]
    a_perm: tuple[int, ...]
    attempts: int

    def edge_code(self, relation: str) -> str:
        idx = EDGE_RELATIONS.index(relation)
        return f"e_{self.e_perm[idx]:02d}"

    def primitive_code(self, relation: str) -> str:
        idx = EDGE_RELATIONS.index(relation)
        return f"p_{self.p_perm[idx]:02d}"

    def answer_code(self, relation: str) -> str:
        idx = ANSWER_RELATIONS.index(relation)
        return f"a_{self.a_perm[idx]:02d}"

    def sha256(self) -> str:
        payload = f"{self.seed}|{self.e_perm}|{self.p_perm}|{self.a_perm}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def build_deranged_codebook(seed: str = "clutrr_v2_codebook_seed_001") -> DerangedCodebook:
    """Draw deterministic permutations with zero pairwise fixed points on all shared indices."""
    rng = random.Random(seed)
    n_edge = len(EDGE_RELATIONS)
    n_ans = len(ANSWER_RELATIONS)
    attempts = 0
    while True:
        attempts += 1
        e_perm = tuple(rng.sample(range(n_edge), n_edge))
        p_perm = tuple(rng.sample(range(n_edge), n_edge))
        a_perm = tuple(rng.sample(range(n_ans), n_ans))
        if any(e_perm[i] == p_perm[i] for i in range(n_edge)):
            continue
        if any(e_perm[i] == a_perm[i] or p_perm[i] == a_perm[i] for i in range(n_ans)):
            continue
        return DerangedCodebook(
            seed=seed,
            e_perm=e_perm,
            p_perm=p_perm,
            a_perm=a_perm,
            attempts=attempts,
        )


@dataclass(frozen=True)
class KinshipCurriculumRow:
    """QSD-verified strict-unique relational composition row."""

    example_id: str
    depth: int
    style: str
    question: str
    steps: tuple[str, ...]
    answer: str
    surface_relation: str
    codebook_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "family_id": "clutrr_qsd",
            "depth": self.depth,
            "style": self.style,
            "question": self.question,
            "steps": list(self.steps),
            "answer": self.answer,
            "surface_relation": self.surface_relation,
            "codebook_sha256": self.codebook_sha256,
        }


def _endpoint_gender_for_edge(edge_label: str) -> str:
    if edge_label == "husband":
        return "male"
    if edge_label == "wife":
        return "female"
    meta = KINSHIP_RELATIONAL_SYSTEM.surface_to_meta[edge_label]
    for gender in ("male", "female"):
        if project_relation(meta, gender, KINSHIP_RELATIONAL_SYSTEM) == edge_label:
            return gender
    raise ValueError(f"Unresolvable endpoint gender for {edge_label!r}")


def _compose_stepwise_chain(
    nodes: Sequence[str],
    edge_labels: Sequence[str],
    genders: dict[str, str],
    *,
    style: str,
    codebook: DerangedCodebook,
) -> tuple[str, tuple[str, ...]]:
    cur_meta = KINSHIP_RELATIONAL_SYSTEM.surface_to_meta[edge_labels[0]]
    cur_surf = edge_labels[0]
    steps: list[str] = []
    if style == "coded":
        steps.append(f"Given edge ({nodes[0]}, {nodes[1]}): {codebook.edge_code(cur_surf)}.")
    else:
        steps.append(f"Given: {nodes[1]} is {nodes[0]}'s {cur_surf}.")

    for idx in range(1, len(edge_labels)):
        nxt_surf = edge_labels[idx]
        nxt_meta = KINSHIP_RELATIONAL_SYSTEM.surface_to_meta[nxt_surf]
        composed_meta = KINSHIP_RELATIONAL_SYSTEM.composition_rules.get(cur_meta, {}).get(nxt_meta)
        if composed_meta is None:
            raise ValueError("Undefined stepwise composition")
        target_node = nodes[idx + 1]
        composed_surf = project_relation(composed_meta, genders[target_node], KINSHIP_RELATIONAL_SYSTEM)
        if composed_surf is None:
            raise ValueError("Unprojectable composed relation")
        if style == "coded":
            rule_id = f"R_{codebook.primitive_code(cur_surf)}_{codebook.primitive_code(nxt_surf)}"
            steps.append(
                f"Compose ({nodes[0]}, {nodes[idx]})={codebook.edge_code(cur_surf)} with "
                f"({nodes[idx]}, {target_node})={codebook.edge_code(nxt_surf)} via {rule_id} -> "
                f"({nodes[0]}, {target_node})={codebook.edge_code(composed_surf)}."
            )
        else:
            steps.append(
                f"Compose {nodes[0]}->{nodes[idx]} ({cur_surf}) with {nodes[idx]}->{target_node} ({nxt_surf}) "
                f"=> {target_node} is {nodes[0]}'s {composed_surf}."
            )
        cur_meta = composed_meta
        cur_surf = composed_surf

    final_ans = codebook.answer_code(cur_surf) if style == "coded" else cur_surf
    steps.append(f"Final answer for ({nodes[0]}, {nodes[-1]}): {final_ans}.")
    return cur_surf, tuple(steps)


def _render_chain_prompt(
    nodes: Sequence[str],
    edge_labels: Sequence[str],
    *,
    style: str,
    codebook: DerangedCodebook,
) -> str:
    if style == "coded":
        facts = [
            f"({nodes[i]}, {nodes[i + 1]}): {codebook.edge_code(edge_labels[i])}."
            for i in range(len(edge_labels))
        ]
        return " ".join(facts) + f" Query relation ({nodes[0]}, {nodes[-1]}):"
    facts = [
        f"[{nodes[i + 1]}] is [{nodes[i]}]'s {edge_labels[i]}."
        for i in range(len(edge_labels))
    ]
    return " ".join(facts) + f" Question: How is [{nodes[-1]}] related to [{nodes[0]}]?"


def generate_kinship_chains_and_pairs(
    *,
    depths: Iterable[int] = (2, 3, 4),
    per_depth: int = 4,
    style: str = "coded",
    codebook: DerangedCodebook | None = None,
    seed: int = 11,
) -> tuple[list[KinshipCurriculumRow], list[PairRecord]]:
    """Generate strict-uniqueness-gated kinship chains and counterfactual edge-flip pairs."""
    if style not in ("coded", "natural"):
        raise ValueError(f"style must be 'coded' or 'natural', got {style!r}")

    magma_verdict = check_partial_magma_associativity(KINSHIP_RELATIONAL_SYSTEM.flat_composition_table)
    assert not magma_verdict.is_associative, "Kinship composition magma is non-associative; strict uniqueness required"

    cb = codebook or build_deranged_codebook()
    labels = (
        tuple(cb.answer_code(r) for r in ANSWER_RELATIONS)
        if style == "coded"
        else ANSWER_RELATIONS
    )
    contract = AnswerContract(kind="choice_k", labels=labels)
    rng = random.Random(seed)

    curriculum: list[KinshipCurriculumRow] = []
    pairs: list[PairRecord] = []

    for depth in depths:
        if depth < 2:
            raise ValueError("Kinship chain depth must be >= 2")
        emitted = 0
        attempts = 0
        while emitted < per_depth:
            attempts += 1
            if attempts > 5000:
                raise RuntimeError(f"Could not synthesize {per_depth} strict-unique chains at depth={depth}")

            p0_gender = rng.choice(("male", "female"))
            edge_seq = tuple(rng.choice(EDGE_RELATIONS) for _ in range(depth))
            used_males = list(NAMES_BY_GENDER["male"])
            used_females = list(NAMES_BY_GENDER["female"])
            rng.shuffle(used_males)
            rng.shuffle(used_females)

            nodes: list[str] = [used_males.pop() if p0_gender == "male" else used_females.pop()]
            genders: dict[str, str] = {nodes[0]: p0_gender}
            for lbl in edge_seq:
                g = _endpoint_gender_for_edge(lbl)
                nm = used_males.pop() if g == "male" else used_females.pop()
                nodes.append(nm)
                genders[nm] = g

            try:
                orig_surf, steps = _compose_stepwise_chain(
                    nodes, edge_seq, genders, style=style, codebook=cb
                )
            except ValueError:
                continue

            edges = tuple((nodes[i], nodes[i + 1]) for i in range(depth))
            query_edge = (nodes[0], nodes[-1])
            target_gender = genders[nodes[-1]]
            val_orig = validate_relation_graph(
                edges=edges,
                edge_labels=edge_seq,
                query_edge=query_edge,
                target_label=orig_surf,
                projection_key=target_gender,
                system=KINSHIP_RELATIONAL_SYSTEM,
            )
            if not val_orig.is_strictly_unique(orig_surf):
                continue

            # Find a gender-preserving load-bearing single-edge flip that flips the unique answer:
            pert_edge_seq: tuple[str, ...] | None = None
            pert_surf: str | None = None
            hop_indices = list(range(depth))
            rng.shuffle(hop_indices)
            alt_relations = list(EDGE_RELATIONS)
            rng.shuffle(alt_relations)

            for hop_idx in hop_indices:
                orig_lbl = edge_seq[hop_idx]
                req_gender = _endpoint_gender_for_edge(orig_lbl)
                for cand_lbl in alt_relations:
                    if cand_lbl == orig_lbl or _endpoint_gender_for_edge(cand_lbl) != req_gender:
                        continue
                    cand_seq = edge_seq[:hop_idx] + (cand_lbl,) + edge_seq[hop_idx + 1 :]
                    try:
                        cand_surf, _ = _compose_stepwise_chain(
                            nodes, cand_seq, genders, style=style, codebook=cb
                        )
                    except ValueError:
                        continue
                    if cand_surf == orig_surf:
                        continue
                    val_pert = validate_relation_graph(
                        edges=edges,
                        edge_labels=cand_seq,
                        query_edge=query_edge,
                        target_label=cand_surf,
                        projection_key=target_gender,
                        system=KINSHIP_RELATIONAL_SYSTEM,
                    )
                    if val_pert.is_strictly_unique(cand_surf):
                        pert_edge_seq = cand_seq
                        pert_surf = cand_surf
                        break
                if pert_edge_seq is not None:
                    break

            if pert_edge_seq is None or pert_surf is None:
                continue

            orig_ans = cb.answer_code(orig_surf) if style == "coded" else orig_surf
            pert_ans = cb.answer_code(pert_surf) if style == "coded" else pert_surf
            orig_prompt = _render_chain_prompt(nodes, edge_seq, style=style, codebook=cb)
            pert_prompt = _render_chain_prompt(nodes, pert_edge_seq, style=style, codebook=cb)

            item_id = f"clutrr-qsd-d{depth}-{style}-{seed}-{emitted:04d}"
            row = KinshipCurriculumRow(
                example_id=item_id,
                depth=depth,
                style=style,
                question=orig_prompt,
                steps=steps,
                answer=orig_ans,
                surface_relation=orig_surf,
                codebook_sha256=cb.sha256(),
            )
            curriculum.append(row)

            orig_sha = sha256_prefixed_json(row.to_dict())
            pert_sha = sha256_prefixed_json({"perturbed_prompt": pert_prompt, "perturbed_answer": pert_ans})
            pairs.append(
                PairRecord(
                    pair_id=f"{item_id}-pair",
                    family=f"clutrr_qsd_{style}",
                    expected_behavior="flip",
                    answer_contract=contract,
                    original=PairSide(prompt=orig_prompt, answer=orig_ans),
                    perturbed=PairSide(prompt=pert_prompt, answer=pert_ans),
                    source=SourceRef(
                        benchmark="clutrr_qsd",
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
                        "x-qsd-operators": "nf,inv,Cl,pi,rho",
                        "x-qsd-depth": depth,
                        "x-qsd-style": style,
                        "x-qsd-strict-unique": True,
                        "x-qsd-codebook-sha256": cb.sha256(),
                    },
                )
            )
            emitted += 1

    return curriculum, pairs
