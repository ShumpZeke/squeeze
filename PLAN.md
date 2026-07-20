# SQUEEZE Plan

`PROMPT.md` v2 is the frozen source of truth. A milestone may start only after the prior milestone's validation passes. Commands below are the intended stable interfaces; implementation milestones must preserve them or update this file and `IMPLEMENT.md` together. Before any M6+ long run, the cross-cutting long-run gate below must pass in the same session.

## M0 - Durable bootstrap

Status: complete (validated 2026-07-16)

Acceptance criteria:

- `PROMPT.md` is byte-identical to the supplied objective.
- `PLAN.md`, `IMPLEMENT.md`, and append-only `LOG.md` exist.
- `AGENTS.md` is under 32 KiB and distills the operating contract.
- The repo is a standalone Git worktree on `main`.

Validation:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/validate-phase0.ps1
```

## M1 - Five-pass primary-source research

Status: complete (validated 2026-07-16)

Acceptance criteria:

- `research/REPORT.md` contains passes A-E and the exact independently framed queries used.
- Every numerical claim has a primary-source link.
- Every recommended repository has current last-commit, archive, and issue-health evidence.
- Pass B ends with an explicit gap statement or a documented pivot recommendation.
- Pass E names one highest-risk assumption and makes Tier 1 test it first.

Validation:

```powershell
py -3.12 scripts/validate_research.py
```

## M2 - Adopt versus build and architecture decisions

Status: complete (validated 2026-07-16)

Acceptance criteria:

- The required candidate table records name, purpose, last commit, adopt/import/skip, and reason.
- `docs/ADR.md` records genome, reward, and loop decisions with alternatives and rejection reasons.
- Each chosen dependency traces to a Phase 2 table row.

Validation:

```powershell
py -3.12 scripts/validate_adrs.py
```

## M3 - Tier 0 reproducible evaluator

Status: complete (independently validated 2026-07-17)

Acceptance criteria:

- Pythia-160M evaluation reports WikiText-2 perplexity, KL divergence to original logits, CPU tok/s, and peak Windows process-tree private commit; peak working set remains a diagnostic.
- Two complete runs use fixed seeds and hashed probe data; every repeated metric differs by at most 2%.
- The full protocol first executes two isolated unreported conditioning repetitions; the two reported repetitions then use the same pinned physical-core affinity, High process priority, native Windows peak counters, a 60-second thermal-settle period before the clean-load check, and total-tokens-over-total-time aggregation across eleven fixed 512-token decode trials after two warmups.
- Unit and integration tests pass without hiding failures.

Validation:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/tier0 -x
& .\.venv\Scripts\python.exe -m squeeze.eval.tier0 --model EleutherAI/pythia-160m --device cpu --repetitions 1 --smoke --output reports/tier0-smoke.json
& .\.venv\Scripts\python.exe -m squeeze.eval.tier0 --model EleutherAI/pythia-160m --device cpu --repetitions 2 --output reports/tier0.json
& .\.venv\Scripts\python.exe -m squeeze.verify.tier0 reports/tier0.json --max-relative-drift 0.02
```

## M4 - Permanent manual baselines

Status: complete (independently validated 2026-07-18)

Acceptance criteria:

- Uniform 4-bit, uniform 8-bit, and one hand-mixed Pythia-160M schedule run through the same harness.
- Harness ranking is explained by measured size, KL, perplexity, speed, and RAM rather than assumptions.
- Baseline manifests and results are immutable search comparisons.

Validation:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/baselines -x
& .\.venv\Scripts\python.exe -m squeeze.baselines --model EleutherAI/pythia-160m --device cpu --output reports/baselines.json
& .\.venv\Scripts\python.exe -m squeeze.verify.baselines reports/baselines.json
```

## M5 - One-block genome and evaluator glue

Status: complete; independently validated on 2026-07-18

Acceptance criteria:

- Genome encoding, repair, perturb, swap, and crossover are covered by tests.
- One-block search reliably rediscovers protection of empirically sensitive blocks.
- Unsupported kernel schedules receive negative-infinity fitness.

Validation:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/genome tests/search/test_one_block.py -x
& .\.venv\Scripts\python.exe -m squeeze.search --config configs/one-block-pythia-160m.toml
```

## M6 - Tier 1 whole-model search

Status: in progress; the tested ONNX and single-protected-block GGUF families fail the fair same-runtime gate, while Pass E's required whole-block-drop joint space and strong dynamic baseline are still being implemented before any broad highest-risk-assumption verdict

Acceptance criteria:

- Island evolution and MAP-Elites retain multiple tradeoffs.
- Random mutation and local-LLM mutation run as separately measured arms.
- A non-uniform Pythia-160M schedule is strictly better on compression or fidelity than uniform 4-bit and no worse on the other axis.
- Every tenth-generation held-out check passes; checkpoint/resume survives forced interruption.
- A 2-generation or 5-minute smoke run of the exact entry point passes, writes an atomic checkpoint, and resumes before the long run starts.
- Every run captures the config snapshot, Git commit, lockfile hash, seed, and probe-set hash.
- The watchdog detects 30 minutes without checkpoint progress and parks after at most three restarts.

Validation:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_structure_report --source reports\tier1.json --output reports\tier1-structure.json
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_gguf_pipeline --config configs\tier1-gguf-pythia-160m.toml
& .\.venv\Scripts\python.exe -m squeeze.verify.tier1_gguf reports\tier1-gguf.json --config configs\tier1-gguf-pythia-160m.toml
```

The last two commands intentionally exit `2` when the evidence is valid but the tested family is not accepted. The current report has `status = gate-failed`, `champion = null`, and an empty eligible set. Q4_0 and Q4_K_M are generated and measured with the same llama.cpp release, source, probe, saved FP16 logits, thread count, CPU runtime, and clean-load guard as every candidate. All 12 single-protected-block schedules pass the 10% perplexity cap but are larger than both uniform-4 comparators, so none Pareto-dominates a fair baseline. This is a family-level negative result, not yet the broad Pass-E kill-test verdict. See `reports/M6_TIER1_FAILURE.md`.

## M6L - Learned schedule meta-optimizer

Status: bootstrap accepted on the pinned Pythia-160M Stage-1 evaluator; cross-model and full Tier-1 quality promotion remain pending

Acceptance criteria:

- Canonical trajectory rows bind source/hash/pointer, evaluator identity, lineage, action schedule, raw outcomes, label masks, and reward components.
- Train/validation/test assignment is grouped by lineage root; active children inherit their parent's split.
- The schedule-native Transformer learns metric/ranking targets on CUDA, uses synthetic schedules only for legality/reconstruction labels, and writes atomic checkpoints with exact resume.
- Model-size and objective choices are decided by measured multi-seed tournaments rather than parameter count.
- A learned proposal batch beats equal-budget random mutation and the unchanged historical local-LLM arm under the real evaluator, then survives repeated alternating replay and independent static verification.
- No cross-model claim is allowed until an outer test contains an unseen model revision or architecture; no DPO/IQL/SAC/PPO promotion is allowed before 250 unique real evaluations.

Current receipt:

- The dataset grew from 45 to 77 real observations while preserving the original 7 validation and 7 test lineage groups.
- The promoted Round-2 ensemble contains three independent 4M replicas. Its best learned proposal scored `0.937129952`, beating matched random `0.919110636` and historical local LLM `0.885966706`.
- Five alternating replays per arm produced median learned fitness `0.926730255` versus random `0.802620327`; all ten KL values were stable and the learned all-pairs win rate was `0.8`.
- Round 1, Round 3, validation weighting, and a six-run rank-heavy tournament were retained as negative evidence. None supersedes the Round-2 champion.
- The claim remains a one-model Stage-1 bootstrap. M7 and M8 stay blocked.

Validation:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-active-round2.json
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-replay-round2.json
```

## M7 - Tier 2 real export

Status: blocked by the failed M6/Tier 1 acceptance gate; not started

Acceptance criteria:

- The Tier 1 method wins on Qwen2.5-0.5B or Llama-3.2-1B.
- The champion exports to GGUF or ONNX, loads in the corresponding runtime, and produces matching quality within the tolerance recorded in ADR-2.
- A clean-machine runbook is complete enough for a stranger to download and run the artifact.

Validation:

```powershell
py -3.12 -m pytest tests/export -x
py -3.12 -m squeeze.export --champion artifacts/tier2/champion.json --format auto
py -3.12 -m squeeze.verify.tier2 artifacts/tier2/manifest.json
```

## M8 - Tier 3 low-end-PC target

Status: blocked by the failed M6/Tier 1 acceptance gate; no 3B-7B model was downloaded or run

Acceptance criteria:

- A 3B-7B model is at least 4x smaller than FP16.
- WikiText-2 perplexity degradation is at most 5%.
- CPU-only throughput is at least 10 tok/s on a documented 8GB-RAM-class target.
- Before model acquisition, the canonical download source and size are logged, the 20 GB tier cap and 100 GB project budget are checked, and at least 50 GB remains free on C:.
- The M6 long-run smoke, provenance, checkpoint/resume, and watchdog gate is rerun for the Tier 3 entry point.

Validation:

```powershell
py -3.12 -m squeeze.run --config configs/tier3.toml --resume
py -3.12 -m squeeze.verify.tier3 reports/tier3.json --min-compression 4 --max-ppl-degradation-pct 5 --min-tokps 10
```

## M9 - Nightly resumability and reporting

Status: pending; reporting closes here, while its smoke/resume/provenance/watchdog rules gate every earlier long run

Acceptance criteria:

- One command resumes for a bounded duration, checkpoints at least every 15 minutes, and emits the specified two-minute Markdown report on completion or crash.

Validation:

```powershell
py -3.12 -m squeeze.run --resume --hours 8
py -3.12 -m squeeze.verify.nightly reports
```
