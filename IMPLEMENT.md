# SQUEEZE Runbook

This runbook contains only verified or explicitly pending commands. Update it whenever an interface changes.

## Current state

Phase 2 remains validated after the Prompt v2 upgrade and M3 Tier 0 is active. Prompt v2 reconciliation requires replacing the CPU-only PyTorch wheel with a CUDA 12-compatible project-local wheel and verifying the RTX 3050 before the real Tier 0 run. `docs/ADR.md` selects the minimum evaluator stack; no compression, search, or export package is installed before its owning milestone.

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

## Research

Research output belongs in `research/REPORT.md`. Record every query exactly, link numerical claims to primary sources, and include live repository health checks. The research validator command is reserved as:

```powershell
py -3.12 scripts/validate_research.py
```

## Evaluation, search, export, and resume

Tier 0 commands are specified under M3 in `PLAN.md`. The `--smoke` form runs the same pinned loader and evaluator with 10 perplexity windows, 10 KL probes, and 50 generated tokens; it must pass before the full two-run evaluator. Tier 0 remains unverified until the tests, smoke, full evaluator, and drift verifier all exit successfully. Search, export, and resume commands remain pending. A command moves into this runbook's verified section only after it exits successfully on this machine.

On Windows, protocol v3 defines `peak_ram_bytes` as the native lifetime peak private commit across the process tree (`PeakPagefileUsage`) and records native peak working set separately in run details. Microsoft documents process commit charge, `PeakPagefileUsage`, and `PeakWorkingSetSize`: https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex. Reading the OS-maintained peaks after the workload avoids a Python polling thread perturbing decode timing. Each repetition runs in a fresh spawned process and loads an atomic protocol-keyed token cache so allocator state from data preparation cannot leak into the measurement.

The current full protocol is version 11: two full isolated conditioning children run first and their metrics are printed diagnostically but discarded from the report and verifier, then the two reported repetitions each run in a fresh child. All full children use six Torch threads pinned to logical CPUs `0,2,4,6,8,10` (one per physical core on this 6-core/12-thread CPU), Windows High priority, and a 60-second cooldown before the clean-load check. After two warmups, decode times eleven fixed 512-token generations and reports total generated tokens divided by total measured wall time. This uses every valid sample and is mathematically the harmonic mean of the equal-token trial rates; the longer aggregate amortizes brief Windows scheduling interruptions that materially skewed the earlier short-sample median. Perplexity and KL explicitly release each batch's full-vocabulary logits before the next forward pass, preventing transient cross-batch tensor overlap from inflating and destabilizing peak RAM. Reports retain current and native-peak memory checkpoints at model-load, perplexity, KL, and decode boundaries. Smoke mode runs no conditioning child and keeps zero cooldown, one 50-token measurement, and no warmup.
