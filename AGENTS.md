# SQUEEZE Project Instructions

## Source of truth and startup ritual

- `PROMPT.md` is the frozen specification. Nothing else overrides it.
- At the start of every phase or resumed session, re-read `agent_identity`, `autonomy_charter`, `mission`, and `non_negotiables` in `PROMPT.md`, then the last 30 lines of `LOG.md`.
- Append exactly three grounding lines to `LOG.md`: current milestone, done-when, and exact validation command.
- Before each task, state its context, constraints, and verifiable done-when.
- Before every commit, name the milestone served. Revert or log work that serves none.
- During long sessions, every tenth action must answer: "Is this still the shortest path to the current done-when?"

## Mission and hard gates

- Discover a per-layer schedule over quantization, pruning, low-rank factorization, block dropping, and FP16 retention for low-end CPU inference.
- Spend novelty only on schedule search and hardware-aware evaluation; adopt maintained compression primitives.
- Pass tiers in order. Do not touch a model over 1B parameters until Tier 1 passes.
- Fix failed validation before beginning another milestone. Never disable a failing test.
- Ask the human only for irreversible actions outside the repo, remote publishing/uploading, paid resources, disk/VRAM guardrail violations, or a required directional pivot.
- Long jobs are authorized only after the same entry point passes a short smoke run and checkpoint/resume is proven. Use atomic checkpoints every 15 minutes.

## Supported commands

- Shell: Windows PowerShell. Keep `.ps1` files ASCII.
- Python: invoke as `py -3.12`; never assume bare `python` is correct.
- Inside the project environment, invoke the explicit `.venv\Scripts\python.exe`; create that environment with `py -3.12 -m venv .venv`.
- Bootstrap validation: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/validate-phase0.ps1`.
- Dependency, test, lint, evaluation, search, export, and resume commands are defined milestone-by-milestone in `PLAN.md` and maintained in `IMPLEMENT.md`. Do not invent an undocumented command.
- Do not install a dependency until its Phase 2 adopt/import/skip row justifies it.
- PyTorch must use a CUDA 12-compatible project-local wheel and verify `torch.cuda.is_available()` plus the RTX 3050 device name; Tier 0 measurements still force CPU execution.
- If ONNX Runtime is adopted, pin `onnxruntime-gpu==1.20.1`; version 1.27 is known broken here, and add `torch/lib` to the DLL search path when required.
- The local mutation-proposer endpoint is `http://localhost:1234/v1`; use hosted APIs only after measuring a local-quality bottleneck.

## Research and evidence

- Use at least three independently framed queries per research question and record the exact queries in `research/REPORT.md`.
- Read papers, official documentation, and repository code. Do not cite secondary summaries as evidence for technical claims.
- Every numerical claim must link to its source or be deleted.
- Before recommending a repository, record its last commit date, archive status, and open-issue health.
- Report gaps, failed searches, dead repositories, plateaus, and non-reproducible results plainly.

## Implementation constraints

- Keep diffs scoped to the active milestone; do not refactor unrelated working code.
- No search code before `docs/ADR.md` records the genome, reward, and loop decisions with rejected alternatives.
- The evaluator precedes the search. Tier 0 must measure WikiText-2 perplexity, KL divergence, CPU tok/s, and peak RAM twice with every metric within 2%.
- Every genome operation must map to a real runtime kernel; unsupported schedules are hard-rejected.
- Checkpoint long runs every 15 minutes and make interruption/resume safe.
- Every run records its config snapshot, Git commit, lockfile hash, seed, and probe-set hash. Missing provenance invalidates the result.
- A watchdog parks a run after at most three restarts when checkpoint progress is stale for 30 minutes.
- From M3 onward, an independent fresh-context red-team must rerun the validation and probe failure cases before a milestone closes.
- Use comments only for non-obvious reasons, never to narrate obvious code.

## Resource and external-action guardrails

- Before a download over 500 MB, log its canonical source and size, confirm the 100 GB project budget, and preserve at least 50 GB free on C:.
- Tier model caps are 1 GB through Tier 1, 5 GB for Tier 2, and 20 GB for Tier 3. Never touch a model over 1B parameters before Tier 1 passes.
- Install only into `.venv`; do not modify global Python, CUDA, or system configuration.
- Local branches and commits are allowed. Never push, publish, upload, or spend money without the human's approval.

## Artifacts

- Durable files are `PROMPT.md`, `PLAN.md`, `IMPLEMENT.md`, and append-only `LOG.md`.
- Do not add documentation beyond those four files, `research/REPORT.md`, `docs/ADR.md`, the required nightly reports, and an explicitly requested artifact.
- Deliver working code and plain Markdown only. Do not build dashboards, HTML reports, or visualization-first outputs.
- Update `PLAN.md`, `IMPLEMENT.md`, `LOG.md`, and this file whenever a verified command or project convention changes.
