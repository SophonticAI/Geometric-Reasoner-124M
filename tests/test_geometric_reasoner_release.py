# Copyright (c) 2025-2026 Sophontic Inc. (Julian D. Michels).
# Licensed under the BSD 3-Clause License with Explicit Patent Reservation (no patent license granted); see ../LICENSE.

"""End-to-end verification, heuristic-null, link, DigiCert continuity, and firewall suite."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import re
from urllib.parse import unquote

from perturbation_paradigm.io import load_pairs
from perturbation_paradigm.records import PairRecord
from qsd_generators import (
    ANSWER_RELATIONS,
    EDGE_RELATIONS,
    PassageSupportCandidate,
    audit_passage_counterfactual,
    build_deranged_codebook,
    generate_boolq_counterfactual_pairs,
    generate_conditional_mcq_pairs,
    generate_dataset,
    generate_horn_curriculum_and_pairs,
    generate_kinship_chains_and_pairs,
    generate_minibench_pairs,
    verify_problem,
)
from qsd_generators.cli import main as qsd_gen_main
from qsd_generators.minibench.social import generate_social_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_readme_quickstart_executes_cleanly() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    assert len(blocks) >= 1
    ns: dict[str, object] = {}
    exec(compile(blocks[0], str(REPO_ROOT / "README.md"), "exec"), ns)
    assert len(ns["mb_pairs"]) == 12  # type: ignore[arg-type]
    assert len(ns["kin_pairs"]) == 12  # type: ignore[arg-type]
    assert len(ns["mcq_pairs"]) == 8  # type: ignore[arg-type]


def test_published_3000_pair_demo_verification() -> None:
    verify_path = REPO_ROOT / "demo" / "evaluation" / "verify.py"
    spec = importlib.util.spec_from_file_location("demo_verify", verify_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.verify()
    assert report["curriculum_pairs"] == 3000
    assert report["pair_results"] == 15000
    assert report["answer_events"] == 30000
    assert report["models"]["gpt2-vanilla-124m"]["strict_flips"] == 31
    assert report["models"]["gpt2-cot-124m"]["strict_flips"] == 739
    assert report["models"]["gpt2-coconut-expanded-124m"]["strict_flips"] == 1814
    assert report["models"]["sophontic-geometric-reasoning-124m"]["strict_flips"] == 3000


def test_minibench_all_tasks_socialbench_and_pair_builder() -> None:
    problems = generate_dataset(
        n=24,
        tasks=["C1", "C2", "C4", "D1", "D2", "D3"],
        difficulties=["L1", "L2", "L3"],
        base_seed=101,
    )
    assert len(problems) >= 24
    for prob in problems:
        assert verify_problem(prob.prompt, prob.expected) is True
        assert prob.to_train_record()["provenance"]["license"] == "CC-BY-4.0"

    social_probs = generate_social_dataset(n=6, difficulties=["L1", "L2"], base_seed=55)
    assert len(social_probs) == 6

    pairs = generate_minibench_pairs(
        tasks=("C1", "C2", "C4", "D1", "D2", "D3"),
        difficulty="L2",
        per_task=2,
        include_holds=True,
        seed=42,
    )
    assert len(pairs) == 24
    flips = [p for p in pairs if p.expected_behavior == "flip"]
    holds = [p for p in pairs if p.expected_behavior == "hold"]
    assert len(flips) == 12 and len(holds) == 12
    for p in pairs:
        roundtrip = PairRecord.from_dict(p.to_dict())
        assert roundtrip == p
        assert verify_problem(p.original.prompt, p.original.answer) is True
        assert verify_problem(p.perturbed.prompt, p.perturbed.answer) is True


def test_qsd_staged_horn_kinship_conditional_and_boolq_invariants(tmp_path: Path) -> None:
    # 1. Horn CWA & OWA + Stratified NAF: balanced labels & 0% strict-flip on marginal heuristics
    cwa_rows, cwa_pairs = generate_horn_curriculum_and_pairs(
        policy_mode="closed_binary", include_naf=False, n_theories=10, seed=7
    )
    assert {r.answer for r in cwa_rows} == {"True", "False"}
    assert all(p.original.answer != p.perturbed.answer for p in cwa_pairs)

    owa_rows, owa_pairs = generate_horn_curriculum_and_pairs(
        policy_mode="open_ternary", include_naf=True, n_theories=12, seed=13
    )
    assert {r.answer for r in owa_rows} == {"True", "False", "Unknown"}
    assert any(r.naf_used for r in owa_rows)
    assert all(p.original.answer != p.perturbed.answer for p in owa_pairs)

    # 1b. Horn 960-pair single-prompt surface-rule & twin-chain symmetry audit (20 seeds x 24 pairs x 2 modes):
    def _single_prompt_surface_rule(prompt: str) -> str:
        fact_text, rules_and_query = prompt.split(" If someone", 1)
        preds = [fact.split(" is ")[1] for fact in fact_text.rstrip(".").split(". ")]
        if preds[0] in preds[1:]:
            closed = "(closed_binary)" in prompt or "closed-world assumption" in prompt
            return "False" if closed else "Unknown"
        return "False" if "then they are not " in rules_and_query else "True"

    for mode in ("closed_binary", "open_ternary"):
        strict_surface_hits = 0
        total_checked = 0
        for s in range(20):
            _, s_pairs = generate_horn_curriculum_and_pairs(
                policy_mode=mode,
                include_naf=(mode == "open_ternary"),
                n_theories=24,
                seed=s,
            )
            for pr in s_pairs:
                total_checked += 1
                o_p, p_p = pr.original.prompt, pr.perturbed.prompt
                # Exact 1-word single-fact predicate edit across aligned prompt structure
                o_words, p_words = o_p.split(), p_p.split()
                assert len(o_words) == len(p_words)
                assert sum(w1 != w2 for w1, w2 in zip(o_words, p_words)) == 1
                # 1-per-fact distinct predicate multiplicity & active rule-root degree on queried entity
                q_hero = o_p.split(" Question: ", 1)[1].split(" is ", 1)[0]
                for side_prompt in (o_p, p_p):
                    f_txt, rq_txt = side_prompt.split(" If someone", 1)
                    facts_parsed = [fc.split(" is ") for fc in f_txt.rstrip(".").split(". ")]
                    assert len({fp[1] for fp in facts_parsed}) == 3
                    hero_preds = [fp[1] for fp in facts_parsed if fp[0] == q_hero]
                    assert len(hero_preds) == 1
                    assert f"someone is {hero_preds[0]} " in ("If someone" + rq_txt)
                    if mode == "open_ternary":
                        assert rq_txt.count("then they are not ") == 1
                if (
                    _single_prompt_surface_rule(o_p) == pr.original.answer
                    and _single_prompt_surface_rule(p_p) == pr.perturbed.answer
                ):
                    strict_surface_hits += 1
        assert total_checked == 480 and strict_surface_hits == 0

    # 2. Relational Kinship: fixed-point-free codebook & strict-uniqueness gating
    cb = build_deranged_codebook("clutrr_v2_codebook_seed_001")
    for idx in range(len(EDGE_RELATIONS)):
        assert cb.e_perm[idx] != cb.p_perm[idx]
    for idx in range(len(ANSWER_RELATIONS)):
        assert cb.e_perm[idx] != cb.a_perm[idx]
        assert cb.p_perm[idx] != cb.a_perm[idx]

    kin_rows, kin_pairs = generate_kinship_chains_and_pairs(
        depths=(2, 3, 4), per_depth=3, style="coded", codebook=cb, seed=21
    )
    assert len(kin_rows) == len(kin_pairs) == 9
    # Parallel-index heuristic (predicting a_NN from the last e_NN in the prompt) fails structurally:
    for row in kin_rows:
        edge_codes = re.findall(r"\be_(\d{2})\b", row.question)
        assert len(edge_codes) == row.depth
        naive_parallel_guess = f"a_{edge_codes[-1]}"
        # Even if a random edge happens to share a number with an unrelated relation's answer code,
        # the relation identity itself never maps e_perm[r] -> a_perm[r]:
        rel_idx = ANSWER_RELATIONS.index(row.surface_relation)
        assert cb.e_perm[rel_idx] != cb.a_perm[rel_idx]
        assert naive_parallel_guess != f"a_{cb.e_perm[rel_idx]:02d}" or row.answer != naive_parallel_guess

    nat_rows, nat_pairs = generate_kinship_chains_and_pairs(
        depths=(2, 3), per_depth=2, style="natural", codebook=cb, seed=21
    )
    assert len(nat_rows) == len(nat_pairs) == 4

    # 3. Conditional / Modus Tollens / Case-Split / Specificity 4-way MCQs & CLI
    cond_rows, cond_pairs = generate_conditional_mcq_pairs(n_items=12, seed=19)
    assert {r.sub_operation for r in cond_rows} == {
        "modus_ponens",
        "modus_tollens",
        "disjunctive_case_split",
        "specificity_override",
    }
    assert all(p.original.answer != p.perturbed.answer for p in cond_pairs)

    # 4. BoolQ Part B passage counterfactual audit & negative-case rejection
    boolq_pairs = generate_boolq_counterfactual_pairs()
    assert len(boolq_pairs) == 4
    bad_yes_leak = PassageSupportCandidate(
        item_id="bad-1",
        question="is service open",
        original_passage="The station is open daily for commuters across the valley.",
        support_span="is open daily",
        replacement_span="no it is closed",
        original_answer="yes",
        perturbed_answer="no",
    )
    assert audit_passage_counterfactual(bad_yes_leak).accepted is False

    # 5. CLI smoke test
    mb_out = tmp_path / "mb_pairs.jsonl"
    assert qsd_gen_main(["minibench", "--difficulty", "L2", "--per-task", "1", "--output", str(mb_out)]) == 0
    loaded = load_pairs(mb_out)
    assert len(loaded) == 6


def test_digicert_edition_v1_continuity_links_and_d16_firewall_gate() -> None:
    # 1. Check signed edition bytes for the papers, raw data, schemas and frozen summaries.
    v1_manifest = REPO_ROOT / "provenance" / "SHA256SUMS.edition_v1"
    assert v1_manifest.is_file() and (REPO_ROOT / "provenance" / "SHA256SUMS.edition_v1.tsr").is_file()
    preserved_prefixes = ("bookends/", "manuscripts/", "supplements/", "edition/")
    frozen_suffixes = (".jsonl", ".schema.json", "test-curriculum.manifest.json",
                       "result-summary.json", "results-summary.json", "instance-separation-audit.json")
    frozen_raw = set()
    frozen_publication = set()
    assert hashlib.sha256(v1_manifest.read_bytes()).hexdigest() == (
        "6469dd8d600f9a0a8c86d2fa45728c74657c700ec5f80a12965c60b8e81348d7"
    )
    for line in v1_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, rel_path = line.split("  ", 1)
        is_frozen = rel_path.startswith("demo/data/") and rel_path.endswith(frozen_suffixes)
        if rel_path.startswith(preserved_prefixes) or is_frozen:
            current_path = rel_path.replace("demo/data/packets/kacper-", "demo/data/packets/")
            if current_path.endswith(".jsonl"):
                frozen_raw.add(current_path)
            fpath = REPO_ROOT / current_path
            assert fpath.is_file(), f"Missing preserved edition file {rel_path}"
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"Edition hash drift on {rel_path}"
            if rel_path.startswith(preserved_prefixes):
                frozen_publication.add(current_path)
    assert frozen_publication == {
        path.relative_to(REPO_ROOT).as_posix()
        for directory in preserved_prefixes
        for path in (REPO_ROOT / directory).rglob("*") if path.is_file()
    }
    assert frozen_raw == {
        path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "demo/data").rglob("*.jsonl")
    }

    # 2. Local Markdown links resolve cleanly across root, docs/, generators/, demo/, provenance/
    md_dirs = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "ATTRIBUTION.md",
        REPO_ROOT / "provenance" / "README.md",
        REPO_ROOT / "demo" / "README.md",
        REPO_ROOT / "demo" / "arena" / "README.md",
        REPO_ROOT / "demo" / "models" / "README.md",
        REPO_ROOT / "demo" / "models" / "mlx" / "README.md",
        *sorted((REPO_ROOT / "generators").glob("*.md")),
        *sorted((REPO_ROOT / "docs").glob("*.md")),
    ]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for md_file in md_dirs:
        if not md_file.is_file():
            continue
        text = md_file.read_text(encoding="utf-8")
        # Strip fenced code blocks before link-checking
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in link_re.findall(stripped):
            target = raw_target.split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / unquote(target)).resolve()
            assert resolved.exists(), f"Broken link {raw_target!r} in {md_file.relative_to(REPO_ROOT)}"

    # Verify full repository SHA256SUMS manifest covers 100% of release files (excluding itself):
    full_manifest = REPO_ROOT / "provenance" / "SHA256SUMS"
    assert full_manifest.is_file()
    manifest_map: dict[str, str] = {}
    for line in full_manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha_val, rel_p = line.split("  ", 1)
            manifest_map[rel_p] = sha_val
    release_files = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in REPO_ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(REPO_ROOT).parts
    }
    assert set(manifest_map) == release_files - {"provenance/SHA256SUMS", "provenance/SHA256SUMS.tsr"}
    for rel_p, sha_val in manifest_map.items():
        fp = REPO_ROOT / rel_p
        assert fp.is_file(), f"SHA256SUMS entry missing on disk: {rel_p}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == sha_val, f"SHA256SUMS mismatch on {rel_p}"

    # 3. D16 Zero-Leak Core-Mind, Path, Pickle, Cache, & Patent-License Gate
    for lic_rel in (
        "LICENSE",
        "demo/evaluation/LICENSE",
        "demo/models/LICENSE",
        "demo/models/mlx/LICENSE-BSD-PATENT-RESERVATION",
    ):
        lic_txt = (REPO_ROOT / lic_rel).read_text(encoding="utf-8")
        assert "EXPLICIT PATENT RESERVATION" in lic_txt
        assert "Apache License" not in lic_txt

    arena_license = (REPO_ROOT / "demo/arena/LICENSE").read_bytes()
    assert hashlib.sha256(arena_license).hexdigest() == (
        "911a6457b9abbae095b1762c3195bf028d14ac7ef9e3493c0d68c868f1fda2e6"
    )

    forbidden_parts = (
        ("Cavity", "VM"),
        ("Z", "symp"),
        ("0x", "7B"),
        ("Quire", "640"),
        ("Dot", "2"),
        ("SW", "F1"),
        ("CAT", "9"),
        ("614", "4D"),
        ("Losch", "midt"),
        ("Stie", "fel"),
        ("Cay", "ley"),
        ("CL", "WE"),
        ("Five-", "Dial"),
        ("dial_", "engine"),
        ("qsd_", "bridge"),
        ("poly", "semous"),
        ("Koop", "man"),
        ("Bra", "gg"),
        ("Pan", "theon"),
        ("Self", "let"),
        ("TZ", "K1"),
        ("Stage ", "S6"),
        ("Corpus", "Realization"),
        ("gr-", "room-"),
        ("/Us", "ers/"),
        ("/Volumes/", "Omega"),
        ("/Volumes/My ", "Passport"),
        ("POD_OPERATOR_", "RUNBOOK"),
        ("BUILD_AND_REDTEAM_", "RUNBOOK"),
    )
    forbidden_substrings = tuple(a + b for a, b in forbidden_parts)
    forbidden_word_re = re.compile(
        r"\b(?:" + "N_" + "GR|" + "D_" + "GR|v_" + "lang|LN" + r"I)\b"
    )
    binary_forbidden_suffixes = {".pt", ".bin", ".pkl", ".pickle", ".pyc", ".pyo"}

    scanned_files = 0
    for fpath in REPO_ROOT.rglob("*"):
        rel_parts = fpath.relative_to(REPO_ROOT).parts
        if ".git" in rel_parts:
            continue
        if any(p in {".pytest_cache", "__pycache__"} or p.endswith(".egg-info") for p in rel_parts):
            raise AssertionError(f"Build/cache residue present in release tree: {fpath.relative_to(REPO_ROOT)}")
        if not fpath.is_file():
            continue
        assert fpath.name != ".DS_Store", f".DS_Store present at {fpath.relative_to(REPO_ROOT)}"
        assert fpath.suffix.lower() not in binary_forbidden_suffixes, (
            f"Forbidden binary/bytecode artifact: {fpath.relative_to(REPO_ROOT)}"
        )
        if fpath.suffix.lower() in {
            ".pdf", ".docx", ".png", ".jpg", ".jpeg", ".icns", ".wav", ".tsr", ".safetensors"
        }:
            continue
        if fpath.stat().st_size > 10_000_000:
            continue
        txt = fpath.read_text(encoding="utf-8")
        scanned_files += 1
        for tok in forbidden_substrings:
            assert tok.lower() not in txt.lower(), (
                f"Forbidden token {tok!r} leaked in {fpath.relative_to(REPO_ROOT)}"
            )
        assert forbidden_word_re.search(txt) is None, (
            f"Forbidden identifier leaked in {fpath.relative_to(REPO_ROOT)}"
        )
    assert scanned_files >= 120
