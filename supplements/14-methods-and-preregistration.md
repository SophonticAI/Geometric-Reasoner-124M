# Paper 14 supplementary material

[Return to Paper 14](../manuscripts/14.%20Oracle-Driven%20Progressive%20Latent%20Internalisation.md).

The supplement retains the section numbers used in the manuscript. Run and file identifiers refer to the research archive.

## 8. Reproducibility and Audit Appendix

This appendix keeps the implementation readiness, artifact provenance, and
audit corrections out of the main result path while preserving the details
needed to reproduce the runs. Experiments are tagged **spec-ready**
(assemblable from existing parts), **gated** (one cheap verification stands
between it and spec-ready), or **research-grade** (contains an open ML
problem, not an engineering task).

### 8.1 Verification outcomes (run 2026-05-17, no training, no GPU)

- **V1 — Can Phase-4b emit textual reasoning chains?** *Resolved: yes at the
  form level; no at the faithfulness level.* Phase-4b (`v5_phase4b_open_gen_1024`)
  is, by construction (Paper 9), an open-generation model saturating at ~97%
  chain-parsed flip on its own distribution. The sharpened §5.0 probe
  (n=8 RuleTaker standard-rail items spanning proof depths 0–3, greedy,
  `v5_chain_forward` via the public-bench inference layout, Phase-4b step_1000
  loaded locally) was run 2026-05-17. Findings: Phase-4b **does** generate
  multi-clause chain-structured text on OOD RuleTaker (rule-application syntax,
  "Therefore the answer is X" closers) — it is not limited to answer
  restatement. **But the chains are confabulated**: it invents entities absent
  from the premise ("Sally", "Sam"), nonsense predicates ("furk", "nerk"),
  and rules not present, importing its ConvergeMini/DivergeMini generative
  *style* without grounding in RuleTaker content; the trivial depth-0 lookup
  degenerated entirely. Crucially, several chains reach the *correct answer via
  fabricated reasoning*, so an answer-only self-training filter would accept
  confabulations — the §3.3 behavioural-faithfulness pathology, realised. On the sample,
  ~zero chains survive the joint *answer-correct AND atoms-in-closure* filter.

- **V2 — Can the Horn engine audit decomposition soundness *and* serve as the
  flagship teacher?** *Resolved: yes — built and verified 2026-05-17.* An
  additive provenance layer was appended to `proofwriter/horn_engine.py`
  (`forward_chain_with_provenance`, `prove`, `atom_to_text`) — the proven
  `forward_chain`/`query_label` are untouched. Verified on a depth-stratified
  RuleTaker sample: closure-faithfulness 16/16 (provenance closure ≡
  `forward_chain`), `prove().label` ≡ `query_label` 16/16, 100% parse coverage,
  15/16 vs dataset gold (the one miss is an engine-vs-dataset disagreement the
  audit is designed to discard, not a layer defect). `prove()` emits ordered,
  sound multi-hop rule-application chains (base fact → rule application →
  derived fact → conclusion), faithful by construction. This single artifact is
  therefore **both** the §6.1 flagship symbolic teacher (it generates the
  faithful RuleTaker curriculum corpus) **and** the V2 audit. Known minor
  polish: for CWA negated-query answers the final "Therefore" line states the
  label but does not yet narrate the negation-as-failure tie to the query —
  a curriculum-clarity refinement, not a soundness issue.

- **V3 — Is the audit input recoverable from the standard rails?** *Resolved:
  yes.* RuleTaker standard-rail rows carry facts and rules as templated NL in
  `premise`, exactly the format `horn_engine.parse_*` already consumes; the
  `source: wentingzhao/proofwriter` + `record_id`/`depth` metadata also makes a
  gold-proof join feasible for the full-audit path.

### 8.2 Per-experiment readiness

- **§5.0 sharpened pre-probe (Phase-4b OOD self-decomposition):** **done
  (2026-05-17).** Outcome above: self-seed quality is too low/unfaithful; the
  124M self-teacher route is not viable.
- **§6.1 symbolic-curriculum rescue, fixed Hao ladder:** **done.**
  `coconut-official` (Hao reference) + the V2 symbolic Horn teacher generated
  the faithful RuleTaker chains. Matches the bounded §7 claim.
- **Self-generated curriculum variant:** **future-facing only.** Ruled out for
  Phase-4b/124M as its own teacher by §5.0; revisit only with a substantially
  stronger latent base, a stronger external teacher, or a different
  credit-assignment mechanism.
- **§6.6 attribution:** **spec-ready to gated** — standard training/eval loops
  once the verified chain corpus exists; no open problems.
- **Full ordered-proof audit + symbolic teacher:** **done** — `horn_engine.prove`
  (V2). Resolves both the flagship teacher choice and the audit in one verified
  artifact; no LLM teacher needed for the RuleTaker flagship.
- **Latent-native credit assignment:** **research-grade / future horizon.**
  Trajectory stochasticity source, continuous credit assignment from sparse
  terminal reward, and the EM/policy-gradient objective are unspecified ML
  research, not implementation. Must be carried as a subproject, not a task.
- **§6.3 competence-gated granularity / online consolidation detector:**
  **research-grade.** Paper 1 analysed phase transitions post hoc; an online
  gating detector is a new artifact and is underspecified here.
- **§6.4 in-context latent adaptation:** **spec-ready** (cheapest; existing
  inference harness, no weight updates) — though a positive result would be
  surprising and would itself open theory questions.

### 8.3 Critical path

§5.0 probe **done** (124M self-teacher route ruled out); flagship teacher
**resolved** to the symbolic `horn_engine.prove` and **built/verified** (V2).
Critical path: (i) **done (2026-05-17)** — RuleTaker symbolic curriculum
corpus generated at `ruletaker/curriculum/ruletaker_symbolic_curriculum_v1.jsonl`:
24,000 rail rows → 21,570 kept (89.9%; 100% parse coverage; 10.1% discarded by
the engine-vs-gold faithfulness filter), depth-balanced (6000/5391/5162/5017
over depths 0–3), every chain a sound symbolic derivation of the gold answer.
The `prove` negated-query and CWA-failure rendering polish was applied first
(0 empty chains over the corpus; closure-faithfulness and label≡query_label
invariants re-verified intact; one cosmetic double-period from `atom_to_text`
noted, non-blocking). Adapter built/validated (2026-05-17): corpus → `coconut-official` JSON array
(`data/ruletaker_symbolic_train.json`, 21,570 recs, passes Hao's get_dataset
token-concat assertion). Two recon resolutions recorded: **(a)** `coconut-official`'s
built-in eval is generation-accuracy, *not* strict-pair-flip; for Run-1
comparability a separate chain-parsed strict-pair-flip harness must score the
trained Hao `Coconut` checkpoints on the same RuleTaker natural pairs (built as
part of step ii; checkpoints saved at comparable intervals) — without this the
comparison to Run 1 is invalid. **(b)** No-ladder (iv-b) is not a Hao config
flag (`scheduled_stage = epoch // epochs_per_stage`) and on base init only
re-tests cold-start curriculum necessity (already known); **dropped from the
flagship** — iv-a (standard staged ladder, `prontoqa_coconut.yaml` template)
only; iv-b is an optional follow-up gated on iv-a success and the Phase-4b
adaptation question becoming active. Step (ii) **executed and decisive
(2026-05-17) — full trajectory in §5.1**: symbolic-curriculum rescue via
`coconut-official` from base GPT-2-124M, scored by the comparability
chain-parsed strict-pair-flip harness (`phase12_coconut_flip_eval.py` on
`data/ruletaker_pairs_val.jsonl`, recon-resolution (a) satisfied), reopened the
Public Bench ceiling. Remaining: §6.6 attribution. The §7 scope is now
fixed for the flagship: it is a *symbolically-generated faithful curriculum*
test of missed-mechanism vs representational-ceiling — explicitly **not** a
self-generated-curriculum demonstration. §6.3 remains a separate research
track. Step (i) was local/CPU; step (ii) ran on the pod and is
reported in §5.1 (run stopped at epoch 35; the result is decisive on the
epoch 15–35 plateau).

### 8.4 Audit-derived prerequisites (Codex review, 2026-05-17)

An independent audit (pytest 23/23; independent corpus re-audit clean; rails
re-confirmed answer-only) raised four actionable items, scoped here:

- **Flagship path is the audit-safe one.** The §6.1 flagship trains via
  `coconut-official` (`get_dataset` tokenises `question\n + step\n… + ###
  answer`, no response cap). The corpus loads there unmodified. The defects
  below are specific to the *holodiff* `v5_public_bench_trainer` path and do
  **not** affect the flagship.
- **Hard prerequisites for the §6.5 124M latent reasoner arm (holodiff path).** That arm is
  the one place the proprietary MLP/latent gradient runs, so it must use the
  holodiff trainer, where: (a) `--max-response-tokens` default 80 truncates
  ~41% (8,906/21,570) of proof chains — must be raised to ≥512 (all fit under
  1024); (b) `encode_v5_public_bench_sequence` appends response tokens directly
  after the answer token with no separator (`### TrueGiven…`) — a delimiter
  must be added; (c) the source must be family-prefixed (`ruletaker:/path`) or
  the family is "" and answer-token label ids are wrong. (c) is now also
  mitigated at source: the curriculum JSONL carries `family_id: "ruletaker"`
  per row. These three are blocking for that arm and are not yet applied.
- **Artifact path clarification.** The validated adapter is
  `machine-learning/coconut-official/data/ruletaker_symbolic_train.json`
  (21,570 recs) — `coconut-official/` is a *sibling* of the Latent Reasoner
  contributions tree, not under it. The artifact exists and is verified; only
  the path reference was ambiguous.
- **PoE implementation was defective — prior defence of it was wrong
  (corrected 2026-05-17).** An earlier revision of this section dismissed the
  audit's "separate CE pressure" finding as incorrect and called the
  implementation canonical bias-product. **That dismissal was wrong.**
  `F.nll_loss(log_softmax(main)+log_softmax(bias), y)` has no partition
  (logsumexp) renormalisation, so it separates exactly into `CE_main +
  CE_bias`: the main-model gradient equals plain cross-entropy and is fully
  decoupled from the bias expert. The required PoE coupling comes from the
  renormalisation (as in `F.cross_entropy(log_softmax(main)+log_softmax(bias),
  y)`), which the code omits. Consequence: the PoE arm trained the main model
  as the control objective; the reported treatment==control equality is a
  no-op confirmation, **not** evidence that PoE is inert. PoE proper was never
  tested. Paper 11 §4.10 item 2 and its synthesis are corrected accordingly.
  Meta-note: this error was authored in-repo *and* defended against a correct
  external audit before being conceded — recorded here because mischaracterised
  negatives are exactly the failure mode this programme guards against.

- **`max_latent_stage = 6` is a deliberate, conscious choice, not a blind
  copy (audit 2026-05-17).** The corpus has chains up to 19 steps (median 4);
  with `pad_latent_to_max: True` and the Hao prontoqa preset cap of 6, the
  ~495 rows with >6 steps retain textual tail steps at the final stage. This
  is **kept on purpose**: 6 is the unmodified Hao ProntoQA preset, and the
  flagship's validity rests on running the **unmodified Hao COCONUT trainer**
  (the latent-isation-only configuration) — raising
  the cap to force full latentisation would itself be a deviation from the
  reference protocol and weaken the comparison. Partial latentisation of long
  chains under `pad_latent_to_max` is standard Hao behaviour, not a defect.
  The flagship claim is therefore "faithful stepwise curriculum under the
  unmodified Hao protocol," not "fully latentised proof curriculum"; the
  distinction is now explicit so the cap is a recorded decision, not an
  unexamined inheritance.

- **Durability + naming (audit 2026-05-17).** Pod-built artifacts (RuleTaker
  Hao config, the chain-parsed strict-flip harness, the monitor probe, the
  curriculum-gen recipe) are now mirrored into the local `coconut-official/`
  tree — they were previously pod-only and a pod loss already occurred this
  programme. The §6.1 flagship is named "symbolic-curriculum rescue test" so
  the section title no longer overreaches the bounded claim.

### 8.5 Arm A / Arm C reproducibility ledger

The main text keeps only the causal comparison. Full run provenance for the
A-vs-C contrast is recorded here.

| field | Arm A staged | Arm C stage-0 + matched resets |
|---|---|---|
| pod | RTX 4090, `2el7ggpmq9v35b` | RTX 4090, `bnw1sjok0xewlx` |
| run cap | step 6000 | step 6000 |
| `disable_latentisation` | `False` | `True` |
| `steps_per_stage` | `1000` | `1000` |
| optimizer resets | 1001/2001/3001/4001/5001/6001 | same |
| `seed` | `42` | `42` |
| `grad_accum` | `16` | `16` |
| `anchor_frac` | `0.1` | `0.1` |
| `mlp_weight` | `1.0` | `1.0` |
| `max_total_len` | `1024` | `1024` |
| `curriculum_sha256` | `35723a862545ec1417f5ebf06c4845785efced4241664a797b693d36fee9ebd6` | same |
| `anchor_sha256` | `bace67456df6db365c808a9cc03727e244c2a04a073fc0b8291158ecff9350f8` | same |
| `hf_revision_pinned` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | same |
| `source_tree_sha256` | `14ed989b0161e77cbf0f54397c1e3ee2d713c33fb508598a0c8f955fae6a2dac` | same |
| raw eval artifact | `/root/orai/runs/final_eval_6000.json` | `/root/orai/runs/armC_retention_6000.json`; per-step `/root/orai/runs/g{500..6000}.json` |

Arm A was stopped immediately after the `step_6000` checkpoint, before the
step-6001 reset. Arm C was stopped immediately after the `step_6000`
checkpoint; the step-6001 reset appears in the log but no post-6001 weights
were kept. Both checkpoints are clean for the reported s6000 read.

### 8.6 Curriculum-leak rebuild discipline (Phase C)

The ProofWriter CWA curriculum used in Phase C
(`curriculum_sha256 = 776631d1…`) was the fourth build of that artifact.
Earlier builds were retired before they entered the reported result, each on a
defect that resolved to the same single principle:

> **Stageable chains require both sound reasoning content and the
> answer-bearing training target, with no shortcut tokens that let the model
> bypass the operation.**

Operationally, three conditions must hold simultaneously, all enforced as
hard gates in the curriculum builder before any training run is permitted:

1. **Answer-bearing terminator present.** Chains end with an explicit
   `…the answer is True/False.` (or the format-appropriate equivalent). The
   chain teaches the operation; the terminator teaches the answer-position
   mapping the K=4 latent block has to learn to predict. Removing it under
   the mistaken impression that it is a leak removes the COCONUT teacher
   signal entirely.
2. **Real per-step reasoning content at depth ≥ 1.** Over-compression to a
   single `Support facts:` line leaves no operation for the stage-budget to
   compress; the model learns label priors instead. Depth-1+ rows must
   contain explicit `Apply rule […]: from X derive Y` steps.
3. **No perfect-predictor n-gram in chain content.** A scan over chain
   n-grams (sizes 1-3) versus row label, at ≥200-occurrence support and
   ≥99% answer purity, is a hard build gate. This catches the obvious
   "Therefore the answer is X" class of leak *and* its disguised cousins
   (polarity tokens, polarity-correlated phrases) without anyone having to
   enumerate them in advance.

The fourth build is the first ProofWriter CWA artifact to satisfy all three;
all V2 invariants and the n-gram scan pass green. The full rebuild log,
including the three retired builds with their specific defects, is preserved
in `notebooks/11c_phaseC_rebuild_history.md`.

### 8.7 Closure-scaffold whitelist discipline (Phase D)

The Phase C n-gram preflight (§8.6.3) was designed against binary-label-
balanced narration where the closure operation's surface tokens distribute
across both labels under polarity collapse. Phase D's canonical OWA curriculum
breaks that assumption: under OWA, the `Unknown` branch's 3-step closure
scaffold (`prove(mode="OWA")` lines 506–511 in `horn_engine.py`) appears only
on rows labelled `Unknown`, so every token in steps 1 and 2 is 100% Unknown-
predictive by construction. A faithful binary-CWA preflight applied to the
OWA curriculum flags 251 high-support n-grams (all from the closure scaffold)
and aborts — but the offending tokens are not a *shortcut* the model could
exploit; they are the OWA reasoning operation itself, narrated as the only
form of teacher signal the OWA `Unknown` branch can carry.

The closure-scaffold whitelist resolves this by exempting the OWA operation
without weakening the gate, through three disciplines wired into the
curriculum builder (`gen_proofwriter_owa_curriculum.py`):

1. **Closed-enumeration whitelist, not regex exemption.** For every Unknown
   row, the literal step 1 and step 2 strings emitted by `prove(mode="OWA")`
   are tokenised and all n-grams of sizes 1–3 added to a per-build whitelist
   set. The whitelist is a finite enumeration (1,635 distinct n-grams on
   the v1 build), recorded verbatim in the curriculum manifest. The raw
   n-gram scan is preserved as provenance; the build passes only when the
   post-exemption flagged set is empty. Any future change to the scaffold
   templates in `horn_engine.py` forces a manifest diff because the
   whitelist regenerates from the engine output.

2. **Row-level faithfulness invariant pairing scaffold to engine state.**
   For every row in the curriculum the build asserts the bi-implication
   `row.label == "Unknown"` ⟺ `branch == "unknown"` ⟺
   `step[0].startswith("No support is derived for")` AND
   `step[1] == OWA_CLOSURE_STEP2_LITERAL`. The whitelist is defensible because
   every whitelisted n-gram corresponds to a verified engine state, not a
   post-hoc label tag. The v1 build runs this invariant over all 26,726 kept
   rows with **zero violations**.

3. **Pre-registered falsifying-prediction frame for run time.** The
   curriculum manifest's `stage_shape.monitor_calibration` block records a
   named falsifying signature: under `max_latent_stage = 6` and
   `steps_per_stage = 1000`, the closure scaffold sits in training input at
   stages 0–2 (s0–s3000) and is fully latent at stage 3+ (s3001 onward). A
   sharp drop in `pw_owa_unk_acc` across the s3000 boundary (e.g. 0.9 at
   s2500 → 0.3 at s3500) would directly evidence the model exploiting the
   scaffold as a surface shortcut and the latent compression failing to
   encode the closure operation. The monitor was instrumented to surface
   `pw_owa_unk_acc` at s2500, s3000, s3500 as the diagnostic window. The
   actual trajectory is the **inverse signature** (§12): 0.000 across
   s500–s3000, jump to 0.921 at s3500. The pre-registered methodological
   risk did not materialise.

The fourth-build discipline for the CWA curriculum (§8.6) and the
closure-scaffold whitelist for the OWA curriculum (§8.7) share a single
principle: the gate is conservative on purpose and catches structural
leak before training, but where the family's reasoning operation has a
label-asymmetric surface (OWA's closure scaffold) the exemption must be a
closed enumeration mechanically derived from the engine output, with a
faithfulness invariant making each whitelisted n-gram trace to a verified
engine state, and with a falsifying-prediction frame that the monitor can
test at run time. The Phase D run satisfied the monitor prediction in the
direction stronger than the design asked for.

### 8.8 LogiQA Step-5 reproducibility ledger (Phase E2)

LogiQA Step-5 is recorded in `Public Bench/logiqa/step5/`. The canonical
lane records are `README.md`, `PHASE2_CONVERGED_RESULT_2026-06-03.md`, and
`LOGIQA_ARTIFACTS_MANIFEST.md`. The code path is split across the Public Bench
builders and the PyTorch port dispatch and trainer files; the lane manifest names
the exact files.

Phase 1 (`geobind`) artifacts are preserved at
`${ARTIFACT_ROOT}/Pytorch Runs/orai-logiqa-step5-geobind-a/`. The Phase-2
warm-start is geobind `step_35200`, with `latent.safetensors` sha
`825726ee1103f3d85949d0404d85e68fb5e4727ee7fddd6d5bdaec29cc5e2865` and
`mlp.safetensors` sha
`2b7f774ac7299cf26c20547e2a7cc410670da5c0bfa81ab3a5387a72330a6a27`, as pinned
in `logiqa_step5_input_manifest_resptail.json`. Dev verification closed the
selection-bias risk: `step_35200` reads 0.821 on blind and 0.810 on held-out
dev (`dev_verify_step35200.json` sha
`b94dd0b7afa1d63929fbaccb3f3d3f9e626b1ba597e3d1aca404b1bb383b2e93`).

Phase 2 (`response-tail`) artifacts are preserved at
`${ARTIFACT_ROOT}/Pytorch Runs/orai-logiqa-step5-resptail-a/`. The
conclusion-first `step_4000` checkpoint has `latent.safetensors` sha
`a5242f22159f8ca1d1e9ae3831bbde35965fda698c587414415d7d5513e66d70` and
`mlp.safetensors` sha
`b5d28ca64115865797a90a0ee8cd9fed34a2a8a7cc61c338ea73519721106126`. The
full-battery result file `full_battery_step_4000.json` has sha
`03cc3d97426d13c5211aa50e8bf3a8852f3d4c190d7e873ba248546f2ca6da0c`.
The in-lane preserved baseline copy
`Public Bench/logiqa/step5/results/full_battery_baseline_conclusionfirst_step_4000.json`
has the same sha
`03cc3d97426d13c5211aa50e8bf3a8852f3d4c190d7e873ba248546f2ca6da0c`.

The d2 distillation follow-up result is preserved in
`Public Bench/logiqa/step5/results/full_battery_d2distill_step_4000.json`
with sha
`bfa01fbde197425a4e474845afb3373dbcde5428c6ae8cf38bf0e9d37702e47e`.
It is not a new claim surface; it is the diagnostic follow-up that establishes
the local-catalyst rule used in §15.5.

The response-tail curriculum is
`Public Bench/logiqa/curricula/slice0_conditional_train_geobind_resptail_30k.jsonl`
with sha `69dfcc77306a095ff2baeae599be82842cc7516b7b0b807d8c2c1ff09efdb193`.
The answer-first negative variant is preserved separately at
`${ARTIFACT_ROOT}/Pytorch Runs/orai-logiqa-step5-resptail-answerfirst-a/`
and uses curriculum sha
`4d6098d89450634e9280861caa814d6f5a5752536f445ce55318b1a4a053508c`.

## 10. Phase A Re-establishment Run

*Trajectory-level reproduction of the original Arm A (§5.4). Dispatch:
`DISPATCH_RULETAKER_REPLICATE_THEN_PROOFWRITER.md` §Phase A. The original
Arm A checkpoints were lost to a pod teardown before they could be mirrored
off-pod; Phase A re-runs Arm A's exact recipe on a frozen source snapshot
(`722eeb34…`) with checkpoints saved every 500 steps, so the downstream
forks (Phase C, Phase D) can warm-start from a preserved substrate. The
re-run is trajectory-level reproduction (same data, same seed, same recipe),
**not byte-identical** to the lost original — the PyTorch port source drifted
between original Arm A and Phase A, by design (see dispatch §Source-drift).*

**Launch provenance (run_manifest.json, 2026-05-20):**

- Pod: RunPod Secure **EU-RO-1**, RTX 4090, `pod_id zx4nkc460zhoqz`
- `source_tree_sha256 = 722eeb349571a2c97b27ac014bdf394cce0e4262a00af2e6d713d94f75eb2cdf` (frozen snapshot; the A / A_pw / C_pw comparability anchor)
- `curriculum_sha256 = 35723a862545ec1417f5ebf06c4845785efced4241664a797b693d36fee9ebd6` (byte-identical to Arm A canonical)
- `anchor_sha256 = bace67456df6db365c808a9cc03727e244c2a04a073fc0b8291158ecff9350f8` (pre-Phase-B v1 6-family Golden Anchor — RuleTaker not yet a prior in Phase A)
- `hf_revision_pinned = 607a30d783dfa663caf39e06633721c8d4cfcd7e`
- `disable_latentisation = False` (Arm A: the mechanism)
- recipe: steps_per_stage 1000 · max_latent_stage 6 · max_total_len 1024 · lr 1e-4 · grad_accum 16 · micro_batch 1 · mlp_weight 1.0 · seed 42 · anchor_frac 0.10 · max_steps 12000 · checkpoint_interval 500 · keep_optimizer_last_n 1
- dry-run sanity gate: **PASS** (build_stage==sched_stage at 0 and 6; finite L_total; strict warm-start match)

**Metric:** constrained closed-choice `strict_pair_flip` from `orai124m.eval`
only (never the in-loop trap — Paper 14 §5.2). Per-family, decomposed never
pooled (§4.8). Reference bands: vanilla 0.004 · Run-1 0.435 · (b-ii) 0.476;
original Arm A ≈0.910 @ s6000. s6000 + the s2500–3000 band are mandatory
preserved fork candidates; fork point is **Julian-named from the joint
trajectory**, not selected on-pod.

| step | ruletaker | c1 | c2 | c4 | d1 | d2 | d3 |
|---|---|---|---|---|---|---|---|
| 500 | 0.025 | 0.965 | 0.960 | 1.000 | 0.910 | 0.678 | 0.895 |
| 1000 | 0.055 | 0.980 | 0.965 | 1.000 | 0.910 | 0.650 | 0.924 |
| 1500 | 0.425 | 0.980 | 0.975 | 1.000 | 0.960 | 0.655 | 0.981 |
| 2000 | 0.460 | 0.995 | 0.990 | 1.000 | 0.990 | 0.689 | 0.990 |
| 2500 | 0.925 | 0.995 | 0.990 | 1.000 | 1.000 | 0.836 | 1.000 |
| **3000** | **0.990** | **1.000** | **1.000** | **1.000** | **1.000** | **0.712** | **1.000** |
| 3500 | 0.870 | 1.000 | 1.000 | 1.000 | 1.000 | 0.655 | 1.000 |
| 4000 | 0.815 | 1.000 | 1.000 | 0.990 | 1.000 | 0.316 | 1.000 |
| 4500 | 0.835 | 1.000 | 1.000 | 0.980 | 1.000 | 0.667 | 1.000 |
| 5000 | 0.730 | 0.995 | 1.000 | 0.890 | 0.990 | 0.684 | 1.000 |
| 5500 | 0.845 | 1.000 | 0.995 | 0.995 | 0.990 | 0.463 | 0.990 |
| 6000 | 0.910 | 1.000 | 1.000 | 1.000 | 1.000 | 0.695 | 1.000 |
| 6500 | 0.900 | 0.995 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 |
| 7000 | 0.820 | 0.980 | 1.000 | 0.960 | 1.000 | 0.684 | 1.000 |
| 7500 | 0.810 | 0.995 | 1.000 | 0.980 | 1.000 | 0.446 | 1.000 |
| 8000 | 0.795 | 0.995 | 0.985 | 0.900 | 0.990 | 0.333 | 0.971 |
| 8500 | 0.815 | 0.995 | 1.000 | 0.975 | 1.000 | 0.531 | 0.971 |
| 9000 | 0.800 | 1.000 | 0.995 | 0.970 | 1.000 | 0.531 | 1.000 |
| 9500 | 0.945 | 0.990 | 1.000 | 0.965 | 0.980 | 0.277 | 0.971 |
| 10000 | 0.915 | 1.000 | 0.995 | 0.880 | 1.000 | 0.429 | 1.000 |
| 10500 | 0.755 | 1.000 | 1.000 | 0.520 | 1.000 | 0.542 | 1.000 |

**Step 3000** is the canonical Phase A fork (warm-start for Phase C / D).

## 14. Phase E1 Pre-Registration — CLUTRR Relation-Composition Supplement

*Spec: `ORAI-124M PYTORCH/dispatches/SPEC_CLUTRR_EXTENSION.md`. Phase E1
adds a fourth trained surface — CLUTRR 18-way kinship relation composition
— on top of the Phase E0 canonical (A_rt s4500). This section is recorded
**before A_clutrr launch**: provenance inputs are hash-pinned in writing,
and the falsifiable predictions are stated in advance so the trajectory
read is constrained by what was predicted rather than fit to what was
observed. Trajectory results are appended post-run; the pre-registration
itself stands regardless of outcome.*

**What Phase E1 tests.** Every prior phase trains an operation whose internal
reasoning state is a variant of Horn-clause underivability-or-derivability
detection (Phase A binary CWA, Phase C CWA retention, Phase D ternary OWA,
Phase E0 canonical RT under the same CWA-Horn geometry). The §13.5 fusion
mechanism fired precisely because Phase D's `Unknown` and Phase E0's CWA
`False` are competing output-label policies over the *same* internal
underivability-detection state. CLUTRR is structurally different on that
axis: 18-way multi-token relation outputs, relation composition over a
kinship graph, no Horn-CWA detection step. The substrate is being asked
to add a genuinely orthogonal operation, not to relabel an existing one.
Phase E1 is therefore a direct test of whether progressive latentisation
extends to non-Horn-CWA-shaped operations under the existing K=4 latent
block at 124M.

### 14.1 Pre-registered predictions (recorded 2026-05-21, pre-launch)

**Acquisition shape (from spec §12).** CLUTRR training chains are 4 steps
for two-hop rows, 6 steps for three-hop rows. With `steps_per_stage = 1000`
and `max_latent_stage = 6`:

- Two-hop CLUTRR acquires at the stage-4 transition (`s4001+`), first
  clean post-transition read around s4500. Same signature as Phase E0's
  canonical-RT stage-4 jump.
- Three-hop CLUTRR lags two-hop and acquires at the stage-6 transition
  (`s6001+`), first clean read around s6500.
- C_clutrr fails to acquire either depth at the matched boundaries —
  same falsification shape as C_rt failed canonical RT.

**No-fusion prediction (from spec §12.1).** Because CLUTRR's
relation-composition operation does not share an internal state with the
substrate's accumulated Horn-CWA geometry, the §13.5 fusion mechanism has
nothing to act on. Concretely:

- `rt_pw_equiv`, `pw_cwa_d0`, and `rt_can_std_symbolic` should hold under
  A_clutrr training without fusion-style displacement.
- The six minibench priors should retain at their Phase E0 levels.
- `pw_owa_unk_acc` is already collapsed to 0.000 under Phase E0 per §13.5
  and is reported but not a retention target.

**Falsifier with a named alternative interpretation.** If `rt_pw_equiv`,
`pw_cwa_d0`, or `rt_can_std_symbolic` drops more than 0.10 absolute from
the A_clutrr s500 retention baseline during CLUTRR acquisition, the
reading is **K=4 capacity bound at 124M**, not fusion. There is no shared
internal state with CLUTRR's relation-composition operation for a policy
to unify through, so any displacement is raw capacity competition between
orthogonal operations — qualitatively different from the §13.5 result.
That outcome graduates the layered-acquisition thesis from "four distinct
trained surfaces stack" to "four-acquisition capacity ceiling at K=4 /
124M," and the paper's continuation question becomes the capacity
addendum rather than further families. This is the second pre-registered
methodological risk in the programme, after Phase D's closure-scaffold
falsifier; naming the capacity-bound signature in advance prevents
post-hoc extension of §13.5's fusion mechanism to a structurally
different observation.

### 14.2 Hash-pinned inputs (frozen pre-launch)

| input | role | sha256 |
|---|---|---|
| warm-start | A_rt s4500 `latent.safetensors` | `7049ed362f7635bf0339bc6927f74d78bc35a66dd30fae625d53cea048e7e8dd` |
| warm-start | A_rt s4500 `mlp.safetensors` | `da65d253d78073414c467c406dad53871405e83ab88e6a00e70ba04a10a137da` |
| anchor | v4 = v3 ∪ canonical_rt_replay_v1 (1,900 rows; six minibench families + PW-derived RT-equivalent + OWA replay + canonical RT replay) | `48d339d6059cc25f8bb08c355e1a0629e9651f8dfd3543de9f0f85c62b2ae32e` |
| anchor pack | v4 `pack_manifest.json` | `8f7cb8f57ca36e48cb922d511ba400ff0f7b91cd28d87b94dacbeed7943a7e5d` |
| anchor sub-pack | `canonical_rt_replay_v1/replay.jsonl` (200 rows, 100T/100F, round-robin over six symbolic configs × label) | `0781d0c0c5863c2f809ae83467a6f8471d5d88647787e031b683eb7adc601d2e` |
| anchor sub-pack | `canonical_rt_replay_v1/pack_manifest.json` | `ee7d449eaba00f1d71978e42d2b0e72ee6b9420832b051065bf6731ad8c05bc2` |
| anchor sub-pack | `owa_replay_v1/replay.jsonl` (300 rows, 100T/100F/100U; retained as surface-policy diagnostic per §13.5, not a retention target) | `8d99da275f4c75ebf06725f18efc1853d7f491428e84884efe48fe5896a13167` |
| curriculum | CLUTRR (9,022 rows; spec §8) | sha pending — to be folded in at A_clutrr launch manifest |
| pair eval | CLUTRR 18-way (1,146 rows) | sha pending |
| standard eval | CLUTRR multiway (1,146 rows) | sha pending |
| source snapshot | Phase E1 source tree (includes mean-logprob multiway scorer, prompt-surface switch, generalised standard-eval driver) | sha pending — hash-pinned at launch |
| hf revision | base GPT-2-124M | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |

Disjointness gates green at v4 build time: canonical RT replay vs canonical
RT pair eval 0 overlap; canonical RT replay vs canonical RT standard eval
0 overlap; canonical RT replay vs v3 anchor 0 overlap.

**Recipe.** Identical to Phase E0: `steps_per_stage = 1000`,
`max_latent_stage = 6`, `lr = 1e-4`, `grad_accum = 16`, `seed = 42`,
`anchor_frac = 0.10`, `max_steps = 6000` (extendable to s9000 for
three-hop reads per spec §12), `checkpoint_interval = 500`. Sole varied
factor A_clutrr ↔ C_clutrr is `disable_latentisation` (False ↔ True),
reset-matched as in every prior phase contrast.

### 14.3 Planned reporting

The preregistration specifies trajectory tables, confusion by depth,
retention at named checkpoints, and the matched A–C contrast. See
main-text §15.9 for the scoped CLUTRR follow-up discussed in this edition.

---

