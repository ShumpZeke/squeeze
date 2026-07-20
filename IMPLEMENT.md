# SQUEEZE Runbook

This runbook contains only verified or explicitly pending commands. Update it whenever an interface changes.

## Current state

M0-M5 are independently validated under Prompt v2. M3 established the repeatable Transformers reference evaluator; M4 added committed, CPU-kernel-audited ONNX Runtime FP32, uniform INT4, uniform INT8, and hand-mixed baselines with immutable evidence. M5 added the typed ordered genome, deterministic repair/mutation operators, fail-closed capability registry, and a real 12-candidate one-block ONNX experiment. M6 remains in progress: the corrected ONNX and single-protected-block GGUF families fail the fair Tier 1 frontier gate, but Pass E's broader kill test still requires a real whole-block-drop plus bit-allocation space and a strong deployable dynamic baseline. No Tier 1 champion exists, so Tier 2 and Tier 3 remain blocked.

## Prerequisites verified on 2026-07-16

- Windows 11 with PowerShell as the primary shell.
- `py -3.12` resolves to Python 3.12.10.
- Git 2.54.0.windows.1.
- NVIDIA GeForce RTX 3050 with 8192 MiB VRAM and driver 581.29.
- Tier 0 remains CPU-only even when CUDA is available.

## Bootstrap validation

From the repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/validate-phase0.ps1
```

Expected result: the command prints the frozen prompt hash, required-file count, `AGENTS.md` byte size, and `Phase 0 validation passed.` before exiting zero.

## Environment setup

The Tier 0 direct dependencies are pinned in `requirements/tier0.txt`. PyTorch `2.11.0+cu128` is installed from the documented CUDA 12.8 index even though Tier 0 measurements explicitly select CPU; later Stage-1 candidate evaluation requires GPU execution, and Prompt v2 requires proving the project environment can see the RTX 3050.

From the repository root, create the isolated environment and install exactly the declared direct dependencies:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip==26.1.2
& .\.venv\Scripts\python.exe -m pip install --requirement requirements\tier0.txt
```

The resolved CUDA-capable environment is captured in `requirements/tier0-lock.txt`. On 2026-07-17, `pip check` reported no broken requirements and the live probe reported Torch `2.11.0+cu128`, CUDA `12.8`, `torch.cuda.is_available() == True`, and `NVIDIA GeForce RTX 3050`. Invoke project code through the explicit virtual-environment interpreter; do not use bare `python`.

M4 adds `onnx==1.17.0` and `onnxruntime-gpu==1.20.1` through `requirements/baselines.txt`; the complete resolved environment is `requirements/baselines-lock.txt`. The installed ONNX Runtime package exposes CUDA for later stages, but every M4 result explicitly loads only `CPUExecutionProvider`.

## Research

Research output belongs in `research/REPORT.md`. Record every query exactly, link numerical claims to primary sources, and include live repository health checks. The research validator command is reserved as:

```powershell
py -3.12 scripts/validate_research.py
```

## Tier 0 evaluation

Tier 0 commands are specified under M3 in `PLAN.md`. The `--smoke` form runs the same pinned loader and evaluator with 10 perplexity windows, 10 KL probes, and 50 generated tokens. The full local and fresh independent protocol-v11 commands passed the unchanged 2% drift verifier on 2026-07-17.

On Windows, protocol v3 defines `peak_ram_bytes` as the native lifetime peak private commit across the process tree (`PeakPagefileUsage`) and records native peak working set separately in run details. Microsoft documents process commit charge, `PeakPagefileUsage`, and `PeakWorkingSetSize`: https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex. Reading the OS-maintained peaks after the workload avoids a Python polling thread perturbing decode timing. Each repetition runs in a fresh spawned process and loads an atomic protocol-keyed token cache so allocator state from data preparation cannot leak into the measurement.

The current full protocol is version 11: two full isolated conditioning children run first and their metrics are printed diagnostically but discarded from the report and verifier, then the two reported repetitions each run in a fresh child. All full children use six Torch threads pinned to logical CPUs `0,2,4,6,8,10` (one per physical core on this 6-core/12-thread CPU), Windows High priority, and a 60-second cooldown before the clean-load check. After two warmups, decode times eleven fixed 512-token generations and reports total generated tokens divided by total measured wall time. This uses every valid sample and is mathematically the harmonic mean of the equal-token trial rates; the longer aggregate amortizes brief Windows scheduling interruptions that materially skewed the earlier short-sample median. Perplexity and KL explicitly release each batch's full-vocabulary logits before the next forward pass, preventing transient cross-batch tensor overlap from inflating and destabilizing peak RAM. Reports retain current and native-peak memory checkpoints at model-load, perplexity, KL, and decode boundaries. Smoke mode runs no conditioning child and keeps zero cooldown, one 50-token measurement, and no warmup.

## Permanent ONNX baselines

M4 exports one dynamic cached-decoder ONNX graph. It accepts zero-length past tensors for the prompt, returns 24 growing KV-cache tensors, and produces the same bounded greedy tokens as the PyTorch reference. Quality workers load reference and candidate sessions for WikiText-2 perplexity and fixed-probe KL. Separate fresh performance workers load only one candidate, use six physical cores, cool for 30 seconds, time three fixed 512-token trials after two warmups, and read native peak private commit. This separation prevents the reference session from inflating candidate RAM.

Run and verify the permanent baseline set from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\baselines -x
& .\.venv\Scripts\python.exe -m squeeze.baselines --model EleutherAI/pythia-160m --device cpu --output reports\baselines.json
& .\.venv\Scripts\python.exe -m squeeze.verify.baselines reports\baselines.json
```

The command refuses to run unless `requirements`, `squeeze`, and `tests` are clean relative to `HEAD`; this makes the recorded Git commit sufficient to reconstruct the implementation. The accepted report is `reports/baselines.json`, SHA-256 `33FBB81323E0A1382DFD32AE9EA7FE68C134C7E422F456291E982E87A38D7A42`, with immutable snapshot SHA-256 `17DE72E2F1E0E8D73F979AD4DC2F161B6AFECF07BC6279AFFE3CB10B7E746291` and implementation commit `8805a73b537d3e9139e635fd020d70f22b031863`.

Uniform INT4 is smallest and fastest but catastrophically loses fidelity. Uniform INT8 ranks first under the frozen measured-axis policy; the edge-INT8/interior-INT4 hand schedule is smaller and faster than INT8 but less faithful. These are permanent comparisons, not Tier 1 winners.

## One-block genome experiment

M5 schedules are canonical versioned JSON over model/revision/runtime identity and per-block ordered operations. Repair is deterministic and syntax-only: it restores required blocks, resolves duplicate/exclusive operations, clamps declared strengths, and renumbers order without inventing runtime support. The capability registry accepts only registered ordered sequences; M5 proves ONNX Runtime `MatMulNBits` INT4 and dynamic `MatMulInteger` INT8, while unsupported sequences receive negative-infinity fitness.

Run and verify the one-block experiment from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\genome tests\search\test_one_block.py -x
& .\.venv\Scripts\python.exe -m squeeze.search --config configs\one-block-pythia-160m.toml
& .\.venv\Scripts\python.exe -m squeeze.verify.one_block reports\one-block.json
```

The exhaustive seeded experiment fixes the output head at INT8, protects exactly one of 12 transformer blocks at INT8, and assigns the other 11 blocks to INT4. Every candidate therefore contains 44 scheduled `MatMulNBits` kernels plus 5 scheduled `MatMulInteger` kernels, with no scheduled dense fallback. Fitness is `log2(actual FP16 source bytes / actual ONNX artifact bytes) - 2*mean token KL` on the pinned 128-by-64 probe. A content-addressed FP32-logit cache avoids recomputing the reference for every candidate; its identity includes the probe and reference-artifact hashes.

The independently accepted report is `reports/one-block.json`, SHA-256 `55E8EAEF7788AF6A7419CF1668DA5CC03E52A408EB1DF6CDC554C117A21C683B`, with immutable snapshot SHA-256 `FF4DB4ACA5A44EB4BE2F810344B5888BB30A150F3584CBBD46914D035109CEE6` and implementation commit `1d07071934dfce9b05c61b944e456c4d23e6df4a`. It evaluates all 12 unique schedules and identifies `gpt_neox.layers.8` as both maximum fitness and minimum measured KL when protected: 242,926,921 bytes, KL `0.2544883475638926`, and fitness `0.11738650640121162`. Independent validation reran the exact command, rehashed all candidate files, reproduced the same champion/metrics, and loaded the champion solely with `CPUExecutionProvider`, including empty-past cached decoding.

## Tier 1 whole-model search

M6 uses a typed 49-weight-target Pythia schedule with `int4-block128`, `int4-block256`, and dynamic INT8 assignments. Two islands retain their best genomes while a MAP-Elites archive preserves compression/speed cells. Each island measures one seeded random mutation and one LM Studio mutation per generation. The local proposer is the official Qwen2.5-0.5B-Instruct GGUF loaded in LM Studio under API identifier `qwen2.5-0.5b-instruct`; schema-valid no-ops are rejected up to three times, then deterministically repaired while preserving the LLM-selected target. API calls, accepted changes, no-op responses, and repairs are checkpointed and reported separately.

Stage 1 evaluates fixed-probe KL for every real content-addressed ONNX graph through CUDA-preferred ONNX Runtime. Importing PyTorch before session creation makes its CUDA/cuDNN DLLs available to ONNX Runtime 1.20.1 on Windows; session creation fails if `CUDAExecutionProvider` is not active. A provider profile of the measured non-uniform graph assigned all 48 `MatMulNBits` operators to CUDA and its one dynamic INT8 operator to the audited CPU fallback. ONNX Runtime's CUDA block-256 kernel rejects cached one-token decode, so the short speed term deliberately uses the real target CPU kernels; this also makes speed relevant to the target hardware instead of GPU-specific. The immutable verifier reruns the CUDA KL placement audit. Stage-1 fitness uses Prompt v2's active terms: `log2(FP16 bytes / candidate bytes) + 0.5*log2(candidate CPU tok/s / FP32 CPU tok/s) - 2*KL`. Stage 2 remains CPU-only through the established pinned-thread baseline worker.

Full loop state includes populations, MAP-Elites archive, RNG state, generation, both arm counters, proposer accounting, and an evaluator-identity hash. The short FP32 target-CPU speed denominator is measured once into an atomic content-addressed cache; its fingerprint is part of the evaluator identity and its payload is rehashed by the verifier, so resume cannot change previously checkpointed fitness by remeasuring a noisy denominator. Loop checkpoints are atomically written with flush/fsync and rename. A forced mid-generation regression test proves resume from the last complete checkpoint produces the same champion, arm statistics, and archive as an uninterrupted run. The runnable watchdog monitors checkpoint signature changes, kills a stale process after 30 minutes, logs JSONL diagnostics, restarts from the command's resume flag, and parks after at most three restarts.

LM Studio `0.4.19+2` was installed through Windows Package Manager on 2026-07-18. The server binds only `127.0.0.1:1234`; `GET /v1/models` returned the exact pinned identifier, and a real structured proposal produced an actual schedule mutation. These setup facts are not Tier 1 acceptance evidence. The generation-10 loop mechanics are preserved separately in `reports/tier1-structure.json`; this report proves two islands, MAP-Elites diversity, both mutation arms, held-out validation, and checkpoint resume without treating the failed ONNX Stage-2 result as a champion.

Run the exact smoke fresh and then resume it:

```powershell
& .\.venv\Scripts\python.exe -m squeeze.run --config configs\tier1-pythia-160m.toml --smoke
& .\.venv\Scripts\python.exe -m squeeze.run --config configs\tier1-pythia-160m.toml --smoke --resume
& .\.venv\Scripts\python.exe -m squeeze.verify.tier1 reports\tier1-smoke.json
```

Run and verify the full Tier 1 gate:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\search tests\checkpoint -x
& .\.venv\Scripts\python.exe -m squeeze.run --config configs\tier1-pythia-160m.toml --resume
& .\.venv\Scripts\python.exe -m squeeze.verify.tier1 reports\tier1.json
```

The overnight wrapper is:

```powershell
& .\.venv\Scripts\python.exe -m squeeze.watchdog --checkpoint checkpoints\tier1-pythia-160m.json --event-log reports\tier1-watchdog.jsonl --hours 8 -- .\.venv\Scripts\python.exe -m squeeze.run --config configs\tier1-pythia-160m.toml --resume
```

`--resume` is bootstrap-safe: if the named checkpoint is absent, the command starts a fresh atomic run; if it exists, the evaluator/proposer identities must match and the complete loop state is restored. This lets the same watchdog command serve both the first launch and every restart.

### Current family-level Tier 1 result

The corrected GGUF protocol generates Q4_0 and Q4_K_M itself and evaluates them under the identical llama.cpp `b10066` source/probe/logits/runtime identity used for the non-uniform candidates. Before every throughput run, it cools for 30 seconds, requires three consecutive one-second whole-system CPU samples at or below 10%, pins one logical CPU per physical core, sets High process priority, and uses 11 internal repetitions. The report validator recomputes same-runtime Pareto dominance and supports a fail-closed `gate-failed` state with no champion. The standalone verifier rehashes every artifact and, for a failed gate, rebuilds and replays both comparators.

Run the canonical failure audit:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_structure_report --source reports\tier1.json --output reports\tier1-structure.json
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_gguf_pipeline --config configs\tier1-gguf-pythia-160m.toml
& .\.venv\Scripts\python.exe -m squeeze.verify.tier1_gguf reports\tier1-gguf.json --config configs\tier1-gguf-pythia-160m.toml
```

The last two commands return exit code `2`, which means evidence integrity passed but this schedule family is not accepted. Q4_0 is `103,461,056` bytes with KL `0.368604`; Q4_K_M is `109,847,744` bytes with KL `0.210799`. Every searched non-uniform schedule is `133,659,584` bytes. The best is block 8 with KL `0.055342` and `5.8292%` perplexity degradation, but it is larger than Q4_0 by `30,198,528` bytes and larger than Q4_K_M by `23,811,840` bytes. It therefore dominates neither comparator. The eligible set is empty and `champion` is `null`. This evidence does not yet prove that the full joint, kernel-constrained assumption fails; `research/REPORT.md` lines 195-203 additionally require whole-block dropping and a strong dynamic baseline. Tier 2/Tier 3 remain unstarted while those M6 requirements are completed. The scoped evidence is `reports/M6_TIER1_FAILURE.md`.

## Learned meta-optimizer bootstrap

M6L trains a schedule-native PyTorch Transformer, not the compressed target model. It consumes canonical JSONL trajectories extracted from the real evolutionary evaluator, predicts artifact bytes/KL/CPU speed/fitness, learns within-protocol ranking, and reconstructs masked schedule operations. Synthetic legal schedules are permitted only for masked legality and reconstruction targets; they never receive fabricated quality, speed, or reward labels.

The promoted model is the three-member 4M Round-2 ensemble under `artifacts/meta_optimizer/round2`. It was selected from measured 0.8M, 4M, and 15M arms and then challenged with four learned versus four equal-budget random proposals. The best learned schedule scored `0.937129952`, compared with `0.919110636` for matched random and `0.885966706` for the historical unchanged local-LLM arm. Static verification rehashes all three checkpoints, every candidate artifact, config/dataset/source receipts, the immutable snapshot, and recomputes all fitness/baseline comparisons.

Run the accepted evidence checks:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-active-round2.json
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-replay-round2.json
```

The replay report alternates the strongest learned and matched-random candidate for five measurements per arm. It records every raw KL, target-CPU throughput, and recomputed fitness sample; acceptance requires a strict median win. Current medians are `0.926730255` learned and `0.802620327` random, with margin `0.124109928` and learned all-pairs win rate `0.8`.

Refresh the exact interruption/resume proof in separate run directories:

```powershell
& .\.venv\Scripts\python.exe -m squeeze.meta_optimizer.train --config configs\meta-optimizer-smoke.toml --run-dir artifacts\meta_optimizer\proof-current\uninterrupted --stop-after 10
& .\.venv\Scripts\python.exe -m squeeze.meta_optimizer.train --config configs\meta-optimizer-smoke.toml --run-dir artifacts\meta_optimizer\proof-current\resumed --stop-after 5
& .\.venv\Scripts\python.exe -m squeeze.meta_optimizer.train --config configs\meta-optimizer-smoke.toml --run-dir artifacts\meta_optimizer\proof-current\resumed --stop-after 10 --resume
```

The current proof produces identical model SHA-256 `B75E16B20E1D8BB94C808952BDE889DE3E348BCB1470BF82E544845C0BE8AE32` and optimizer SHA-256 `5A8C0CDAC7AD2CF39E5B394B12350CE5C425F2669E3CBBB373BA9FB3839687AA`, with `resume_count=1` in the resumed report.

Do not describe this bootstrap as cross-model generalization or a full Tier-1/Tier-2/Tier-3 result. The 77 current real observations all use Pythia-160M and one ONNX evaluator protocol. Promotion now requires an unseen model/revision outer test and a larger real-evaluation corpus; policy-RL stages remain closed below 250 unique real measurements.
