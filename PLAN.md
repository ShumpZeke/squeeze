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

Status: in progress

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
py -3.12 -m pytest tests/search tests/checkpoint -x
py -3.12 -m squeeze.run --config configs/tier1-pythia-160m.toml --resume
py -3.12 -m squeeze.verify.tier1 reports/tier1.json
```

## M7 - Tier 2 real export

Status: pending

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

Status: pending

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
