# SQUEEZE Architecture Decisions

Status: accepted for implementation on 2026-07-16. `PROMPT.md` remains the frozen source of truth. These decisions narrow its allowed implementation choices; they do not relax a tier gate.

## Decision vocabulary

- **Adopt** means use the maintained project through its public interface instead of recreating it.
- **Import** means place a small adapter around a useful algorithm or contract. Importing design mechanics does not imply copying source.
- **Skip** means keep the project out of the initial dependency graph. A skip may be revisited only with new evidence and a logged decision.

Repository health was checked through the GitHub API on 2026-07-16. "Open" is GitHub's combined open issue and pull-request count, so it is a maintenance-load signal rather than a defect count. Dates are the latest commit timestamps returned by the repository's default branch; 2026-07-17 timestamps are UTC after local midnight.

## Adopt-versus-build candidate table

| Name | Category | What it does | Last commit / health | Decision | Why |
|---|---|---|---|---|---|
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) | Search backbone | Evolves source programs with cascaded evaluators, islands, migration, MAP-Elites, and checkpointed program storage. | 2026-07-14; active; not archived; 108 open. | Import architecture only; skip package. | Its `Program.code` and evaluator contract execute temporary source files. SQUEEZE needs a typed schedule and must never execute LLM-authored code. Reuse the island, archive, cascade, and resume mechanics in a smaller typed engine. |
| [CodeEvolve](https://github.com/inter-co/science-codeevolve) | Search backbone | General evolutionary coding agent with optional islands and quality-diversity search. | 2026-04-08; active; not archived; 1 open. | Skip. | It has the same source-code-genome mismatch as OpenEvolve and adds no compression-specific advantage. |
| [EvoTorch](https://github.com/nnaisense/evotorch) | Search backbone | General PyTorch evolutionary-computation toolkit with distributed algorithms. | 2025-05-14; active; not archived; 19 open. | Skip. | It supplies optimizers, not SQUEEZE's typed repair, staged model evaluation, two-arm attribution, MAP-Elites cells, or artifact-aware resume contract. |
| [PyGAD](https://github.com/ahmedfgad/GeneticAlgorithmPython) | Search backbone | General genetic-algorithm library. | 2026-07-09; active; not archived; 102 open. | Skip. | A simple chromosome GA is easy to obtain, but islands, the two-dimensional archive, staged promotion, and exact resumability would still be custom. |
| [EvoPress](https://github.com/IST-DASLab/EvoPress) | Search baseline | Evolves model-level quantization, sparsity, or layer-drop profiles using staged selection. | 2026-06-14; active; not archived; 0 open. | Import algorithms and reproduce baseline. | Its staged token budgets and profile mutations are the closest domain precedent. Its separate CUDA-only scripts and precomputed 100-200 GB databases are not a suitable runtime dependency for this Windows CPU target. |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) | Atoms library | Transformers-compatible one-shot GPTQ, AWQ, AutoRound, mixed precision, transforms, SparseGPT, Wanda, and other pruning modifiers. | 2026-07-16; active; not archived; 121 open. | Adopt behind an adapter. | It already expresses non-uniform config groups and ordered modifier pipelines. Each atom remains disabled until a Pythia smoke test and an evaluator-exporter-runtime capability entry prove the exact path. |
| [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize) | Quantization fallback | Converts and packs GGUF K-quants, supports imatrix guidance, tensor-type overrides, and CPU kernels. | 2026-07-16; active; not archived; 1,864 open. | Adopt CLI boundary. | GGUF is the primary CPU deployment path and measures packed artifacts in their real runtime. Keep it out-of-process so Python package ABI issues cannot corrupt the evaluator. |
| [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) | Quantization fallback | GPTQ quantization and inference integration. | 2025-04-11; archived; 272 open. | Skip. | Archived and superseded for this project by llm-compressor's GPTQ modifier plus maintained runtimes. |
| [AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | Quantization fallback | AWQ quantization and packed inference. | 2025-05-11; archived; 202 open. | Skip. | Archived and superseded by llm-compressor's AWQ transform/quantization path. |
| [HQQ](https://github.com/mobiusml/hqq) | Quantization fallback | Fast calibration-free low-bit weight quantization with per-module configuration. | 2026-02-26; active; not archived; 2 open. | Import only if a capability gap is measured. | It is maintained and supports dynamic configs, but a fallback is unnecessary until llm-compressor or ONNX cannot express a required kernel-backed schedule. |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Quantization fallback | GPU-focused 8-bit and 4-bit training/inference primitives including NF4. | 2026-07-16; active; not archived; 44 open. | Skip for search/runtime. | NF4 storage for training is not evidence of a deployable Windows CPU kernel, so nominal size would mislead the hardware-aware reward. |
| [optimum-quanto](https://github.com/huggingface/optimum-quanto) | Quantization fallback | PyTorch eager quantization with Transformers integration. | 2026-07-15; active; not archived; 1 open. | Skip initially. | It overlaps llm-compressor without providing the pruning pipeline or the primary GGUF CPU runtime; revisit only if its backend closes a measured model-coverage gap. |
| [QTIP](https://github.com/Cornell-RelaxML/qtip) | Quantization fallback | Trellis quantization after incoherence processing. | 2025-06-22; active; not archived; 5 open; GPL-3.0. | Skip initially; reference only. | Low-bit quality is interesting, but Windows CPU kernel support is unproven and the license would constrain copied integration code. |
| [AutoRound](https://github.com/intel/auto-round) | Quantization fallback | SignRound-family calibration and low-bit/mixed-precision quantization. | 2026-07-15; active; not archived; 101 open. | Import through llm-compressor first. | The maintained algorithm is valuable, but llm-compressor already exposes an AutoRound modifier. Direct integration is justified only by a failed adapter capability test. |
| [SparseGPT](https://github.com/IST-DASLab/SparseGPT) | Pruning | One-shot approximate-second-order unstructured or semi-structured pruning. | 2024-05-26; active; not archived; 18 open. | Import through llm-compressor. | The atom is required, but direct reference code would duplicate the maintained modifier. A schedule is admitted only where the export runtime preserves and accelerates its sparsity pattern. |
| [Wanda](https://github.com/locuslab/wanda) | Pruning | One-shot activation-aware magnitude pruning. | 2023-11-03; active; not archived; 47 open. | Import through llm-compressor. | The maintained modifier avoids a second reference-code integration. As with SparseGPT, dense fallback execution does not earn a speed reward. |
| ShortGPT | Pruning | Ranks transformer blocks by Block Influence and removes whole blocks. | N/A; no canonical maintained implementation was found in the recorded Phase 1 searches. | Import paper method; hand-write the small adapter. | Whole-block removal reduces dense compute without requiring a sparse kernel. The scorer and model-config rewrite are small, testable project glue, but must be checked against the paper equations. |
| [bitnet.cpp](https://github.com/microsoft/BitNet) | Runtime | CPU inference kernels for native ternary BitNet-family models. | 2026-07-16; active; not archived; 305 open. | Skip for arbitrary post-training models. | It is valid only when the source architecture and weights are natively compatible; it cannot be treated as a generic ternary exporter. |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Runtime | Executes ONNX graphs and supplies CPU quantized operators, including blockwise INT4 paths. | 2026-07-17 UTC; active; not archived; 1,445 open. | Adopt as Tier 2 fallback runtime. | It gives a second real CPU artifact path when GGUF cannot represent an admitted operation. Operator and execution-provider coverage must be recorded for every result. |
| [T-MAC](https://github.com/microsoft/T-MAC) | Runtime experiment | Lookup-table low-bit CPU kernels. | 2025-06-03; active; not archived; 46 open. | Skip initially. | Its Windows toolchain and CPU-specific speed caveats make it an experiment after the llama.cpp/ONNX gates, not the evaluator default. |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Evaluation | Reproducible downstream language-model tasks and common model adapters. | 2026-07-13; active; not archived; 911 open. | Adopt from Tier 2. | Use it for downstream validation after the cheap deterministic evaluator is stable; it is too broad and slow to sit inside every fitness call. |
| [llama.cpp perplexity](https://github.com/ggml-org/llama.cpp/tree/master/examples/perplexity) | Evaluation | Measures perplexity through the exact GGUF runtime. | 2026-07-16; active; not archived; 1,864 open. | Adopt for exported candidates. | It detects conversion/runtime drift and validates the same kernels used for CPU throughput. The Transformers harness remains the pre-export reference. |
| [PyTorch](https://github.com/pytorch/pytorch) | Evaluation foundation | Loads the reference model and computes logits, KL divergence, and perplexity. | 2026-07-17 UTC; active; not archived; 18,369 open. | Adopt. | Tier 0 needs a transparent reference implementation with explicit CPU placement and deterministic tensor math. |
| [Transformers](https://github.com/huggingface/transformers) | Evaluation foundation | Loads pinned Hugging Face model revisions and tokenizers. | 2026-07-16; active; not archived; 2,481 open. | Adopt. | It is the maintained Pythia model interface used by llm-compressor and the reference evaluator. |
| [Datasets](https://github.com/huggingface/datasets) | Evaluation foundation | Retrieves and fingerprints WikiText-2 and fixed probe samples. | 2026-07-06; active; not archived; 1,183 open. | Adopt. | It supplies versionable source data; SQUEEZE will additionally hash the realized token IDs so cache drift is visible. |
| [psutil](https://github.com/giampaolo/psutil) | Measurement foundation | Reads process and child-process resident memory on Windows. | 2026-07-16; active; not archived; 388 open. | Adopt. | Peak RAM is a hard metric, and Windows process-tree sampling is more reliable through its maintained API than ad hoc shell parsing. |
| [pytest](https://github.com/pytest-dev/pytest) | Verification foundation | Runs unit and integration tests. | 2026-07-13; active; not archived; 988 open. | Adopt. | Milestone gates require focused, failure-visible tests before long evaluations. |

### Phase 2 outcome

The direct search-backbone dependency is the one justified deviation from the frozen default bias. SQUEEZE adopts OpenEvolve-style architecture but does not install OpenEvolve: the maintained package's central abstraction is LLM-mutated source code, while this project's safety and reproducibility depend on canonical typed schedules. The local search core is therefore limited to schedule encoding and repair, deterministic mutation/crossover, island state, a two-axis cell archive, and atomic checkpoint/resume. It does not reimplement compression algorithms, model loaders, dataset loaders, or inference kernels.

`llm-compressor` is the primary atom executor. "Supported by the library" is not enough to activate an atom: every active `(operation, model architecture, exporter, runtime, hardware)` tuple must appear in a tested capability registry. Missing tuples are hard-rejected, never silently converted to dense or FP16 execution.

## ADR-1 - Genome

### Context

A genome must describe ordered, per-layer compression without becoming executable code. It also has to survive JSON checkpoints, compare equal across processes, and make unsupported runtime combinations visible before expensive evaluation.

### Decision

The canonical genome is a versioned JSON-compatible `Schedule`. It contains the exact model ID and revision, tokenizer revision, target runtime, and an ordered vector of block records. Each record identifies a stable module path and contains zero or more operations represented as `(op, strength, order, backend)`.

The operation vocabulary is:

- `quant-k-bit`, where `k` is one of `{2, 3, 4, 5, 6, 8}` and `strength` also names the family and group parameters. Trellis and VQ variants are legal only when their real exporter/runtime kernel is registered.
- `prune-magnitude-p%`, where `strength` is the requested sparsity and the capability registry names the supported pattern.
- `prune-structured`, where `strength` names an actual structured pattern accepted by the runtime.
- `lowrank-r`, where `strength` is the retained rank and the executor records whether factors remain separate or are materialized.
- `drop-block`, a whole-transformer-block removal. It is the only initial operation guaranteed to cut dense compute rather than only stored bytes.
- `keep-fp16`, an explicit protection operation.

`order` is an integer normalized to a contiguous zero-based sequence inside each block. The canonical serializer sorts block paths, normalizes operation fields, and emits stable JSON before hashing. Equality and the evaluation cache key use that hash plus model, data, executor, exporter, and runtime fingerprints.

The initial population mixes random schedules, uniform FP16/8-bit/4-bit anchors, hand-mixed anchors, imatrix-informed precision schedules, and Block Influence-informed `drop-block` schedules. Guidance seeds candidates; it never bypasses evaluation or guarantees archive admission.

Mutation operators are deliberately small and attributable:

1. **Perturb one layer**: change one operation, strength, backend, or order position.
2. **Swap two layers' schedules**: exchange complete operation lists between two compatible block targets.
3. **Crossover between two elites**: copy a contiguous block interval from one parent into the other, then canonicalize and validate.

The repair rule is deterministic and syntax-only: restore every model block exactly once; remove duplicate operations by keeping the last ordered occurrence; make `keep-fp16` and `drop-block` mutually exclusive with all other operations; clamp values to the declared operation domain; renumber order fields; and restore missing mandatory model components to `keep-fp16`. Repair does **not** invent kernel support or substitute a different algorithm. A syntactically repaired schedule with an unregistered operation sequence is invalid and receives `fitness = -inf`.

### Alternatives considered

- **LLM-authored Python programs** were rejected because arbitrary code execution weakens reproducibility and makes repair semantic rather than mechanical.
- **One integer bit-width per layer** was rejected because it cannot represent operation order, pruning, low rank, or block dropping; it would merely reproduce mixed-precision search.
- **A free-form text schedule** was rejected because equivalent schedules would hash differently and invalid fields would fail late.
- **Aggressive semantic repair** was rejected because silently swapping an unsupported operation for a supported one would score a different candidate than the proposer emitted.

### Consequences

The proposer can emit only a JSON patch against a parent schedule. Every candidate is schema-validated, repaired, capability-checked, and hashed before touching model weights. Adding an atom requires an executor adapter, capability entry, round-trip test, and real runtime proof; adding a string to the vocabulary is insufficient.

## ADR-2 - Reward

### Context

Full perplexity and CPU generation are too costly for every candidate, but nominal bit counts and layer-local error do not predict deployable size or speed. KL divergence - how much the candidate's output probabilities drift from the original's - is the cheap behavioral signal, while the tier gates require real artifact and CPU measurements.

### Decision

Evaluation is a two-stage cascade with immutable data manifests and cached original-model outputs.

**Stage 1 - every candidate.** On a fixed, tokenized, hashed 128-sample probe set, measure compression ratio and token-masked mean `D_KL(P_original || P_candidate)` in float32. `size` is the bytes of the candidate's encoded tensors plus required metadata according to its registered exporter, not a nominal average bit width. Tier 0 runs on CPU only; later GPU-assisted Stage 1 runs must identify the device and cannot be compared across device protocols. The promotion score is `F1 = log2(size_fp16 / size) - 2.0 * KL`.

**Stage 2 - frontier candidates only.** Promote candidates that open or improve a MAP-Elites cell, are nondominated on Stage 1 size/KL, or are the current island champion. Measure true WikiText-2 perplexity, actual artifact bytes where an exporter exists, CPU-only steady-state decode `tok/s`, and peak RAM for the process tree. On Windows, the primary capacity metric is the OS-maintained lifetime peak private commit (`PeakPagefileUsage`) across the process tree; native peak working set is retained as a diagnostic because the OS can trim resident pages independently of model allocation. Microsoft defines process commit charge and distinguishes the native peak commit and working-set counters ([official API](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex)). The timing manifest fixes prompt tokens, generated tokens, thread count, affinity policy, warm-up, runtime, model revision, and memory-counter definition. Stage 2 results from different manifests are not ranked together.

The accepted full fitness is:

```text
F = 1.0*log2(size_fp16/size)
  + 0.5*log2(tokps/tokps_fp16)
  - 2.0*KL
  - 1.0*max(0, dPPL_percent - 1)
```

Every component is logged separately. Any weight change is a directional decision and must be appended to `LOG.md` before it affects a generation. Scalar fitness ranks candidates inside a cell; it does not replace the Pareto frontier or any tier's strict acceptance predicate.

Hard rejects use `fitness = -inf` for any non-finite metric, `dPPL_percent > 10`, missing or falsely emulated kernel support, failed export/load/inference, a mutated model/tokenizer/data revision, or a schedule that survives syntax repair but fails capability validation. A smaller dense fallback is recorded as an unsupported candidate, not credited with hypothetical speed.

For the anti-Goodhart check, every 10 generations the current champion runs on a second hashed held-out probe set that is never used for fitness or parent selection. Material divergence between fitness-set and held-out quality stops selection and opens a reward investigation; the implementation must set a quantitative divergence threshold from Tier 0 repeatability before search starts.

Tier 1 has two distinct comparisons. The frozen gate requires strict Pareto dominance over uniform 4-bit on compression or fidelity with no regression on the other axis. The research-value gate separately requires matching or beating the strongest reproduced dynamic baseline and not losing CPU decode speed; failure of the second gate triggers the documented packaging/pivot conclusion rather than a novelty claim.

### Alternatives considered

- **Perplexity on every candidate** was rejected because it spends minutes before cheap failures are eliminated.
- **KL alone** was rejected because a proxy can miss corpus-level quality and says nothing about runtime speed or memory.
- **Nominal bits or parameter count as size** was rejected because metadata, mixed formats, dense fallbacks, and packing change real artifact bytes.
- **File size as a speed proxy** was rejected because the Phase 1 kernel evidence shows smaller formats can decode more slowly.
- **A single scalar leaderboard** was rejected because one weight choice would erase useful size-speed tradeoffs and make Tier 1 dominance harder to audit.

### Consequences

Stage 1 is allowed to be optimistic only where its byte calculation has an exporter-specific test. Stage 2 is the first point that can establish a runtime win. Reports must show raw metrics, baselines, manifests, and rejection reasons so a fitness increase can always be traced to a measured cause.

## ADR-3 - Loop

### Context

The search must preserve multiple compression-speed tradeoffs, resume after arbitrary interruption, and quantify whether an LLM proposer adds value. A single-population GA can converge early, while a source-code evolutionary agent brings unnecessary execution risk.

### Decision

Use a local typed, island-based evolutionary loop with 2-4 configurable islands; Tier 1 starts with 3. Each island owns an independent seeded random-number stream, a population, and a MAP-Elites archive. MAP-Elites is a quality-diversity grid: one elite survives in each behavior cell instead of one global winner consuming the population.

The grid keys are a fixed **compression-ratio bucket** and a fixed **speed bucket** normalized against the same FP16 baseline. Bucket boundaries live in the run config and are frozen in the checkpoint; they never rescale from the current population. Candidates without Stage 2 speed remain provisional and cannot displace a speed-validated elite in the final archive.

Migration occurs every 10 generations in a ring topology. Each source island offers one valid elite from an underrepresented occupied cell to the next island; the destination re-evaluates cache identity and admits it through normal cell rules. Migration copies a genome and lineage metadata, never mutable model state.

Each generation gives equal proposal budgets to two attributable arms:

- The **random-mutation arm** uses the ADR-1 perturb, swap, and crossover operators.
- The **LM Studio arm** calls the local OpenAI-compatible endpoint at `http://localhost:1234/v1` and requests a schema-constrained JSON patch plus a short rationale. The response is untrusted data and passes through the same repair, capability, and evaluation path.

"Parallel" means both arms progress under equal candidate budgets and can be executed concurrently when resources allow; it does not permit competing jobs to contaminate CPU timing. Stage 2 timing is serialized. Every result records its arm, parent, operator, seed, prompt hash when applicable, repair diff, and rejection reason. If LM Studio is unavailable, the run continues with the random arm and records the missing arm; a hosted API is not selected automatically.

Checkpoint after every completed generation or 15 minutes, whichever comes first. Write a new checkpoint directory, fsync its files where supported, then atomically replace a small `latest.json` pointer. A checkpoint contains canonical genomes, populations, archive cells, pending/promoted status, metric cache, lineage, per-island RNG state, arm budgets, generation counters, model/data/runtime fingerprints, reward weights, and the last completed held-out check. Resume discards only an incomplete candidate transaction and must reproduce the next random proposal exactly.

The proposer curriculum follows the tier ladder: one Pythia-160M block, whole-model Pythia-160M, a Qwen2.5-0.5B or Llama-3.2-1B export, then an approved 3B-7B run. No curriculum prompt or config may reference a model over 1B before Tier 1 passes.

### Alternatives considered

- **Direct OpenEvolve adoption** was rejected because its source-file genome, LLM code mutation, edit-distance diversity, and program executor are the wrong safety and identity contract for schedules.
- **CodeEvolve, EvoTorch, or PyGAD as a package backbone** was rejected because adapting them still leaves the domain archive, staged promotion, arm accounting, and atomic checkpoint format custom.
- **One panmictic population** was rejected because early high-fitness schedules can remove behavior diversity needed for a Pareto frontier.
- **LLM-only mutation** was rejected because its causal contribution would be unknowable and endpoint downtime would stop the experiment.
- **Random-only search** remains the mandatory baseline arm but was rejected as the only production arm because semantic cross-layer proposals are an explicit hypothesis to measure.
- **Adaptive MAP-Elites bucket scaling** was rejected because moving cell boundaries make checkpoints and day-to-day coverage incomparable.

### Consequences

The local search engine is small but is project-critical code and needs unit tests for deterministic replay, repair, cell replacement, migration, arm budgets, checkpoint interruption, and resume. Compression and inference stay behind adapters. The LLM can suggest a schedule but cannot define metrics, bypass validation, execute code, or overwrite an elite.

## ADR-4 - Learned meta-optimizer

### Context

The owner clarified that SQUEEZE must learn an optimizer which discovers schedules for other models, rather than treating the compressed Pythia target as the trained product. The existing evolutionary loop remains useful as the environment, typed action generator, evaluator, and source of measured trajectories, but random mutation and an unchanged language-model proposer are baselines rather than the final optimizer.

The current evidence is a bootstrap dataset, not a generalization benchmark. There are 93 measured observations across several evaluator protocols, but only the 45 candidates in `reports/tier1.json` share one coherent action space and evaluator identity. Those 45 candidates form 11 parent-lineage components with 34 resolved parent-to-child transitions. All use Pythia-160M, and their observed generic actions cover only INT4 block sizes 128/256 and dynamic INT8. GGUF and joint-drop evidence use different protocols and cannot be naively pooled with the ONNX rewards.

### Decision

Build a schedule-native Transformer in local PyTorch before adapting a general-purpose language model. Its input is the ordered target graph: one token per compressible node, categorical operation and backend embeddings, normalized layer position and role, static tensor/model features when present, an evaluator-domain token, and explicit hardware/budget conditioning. Unsupported actions remain masked by the ADR-1 capability registry.

The first shared encoder has four layers, width 128, four attention heads, and a 512-wide feed-forward path, approximately 0.8 million parameters. It has three jointly trained outputs:

1. a masked-operation head for self-supervised schedule reconstruction and legality learning;
2. a multi-metric surrogate for artifact bytes, KL, CPU throughput, fitness, and feasibility, with missing-label masks;
3. a ranking/value head trained on within-protocol measured pairs and improving parent-child transitions.

The learned proposer initially generates legal candidates through the existing typed mutation/action space and uses the surrogate to rank them. It does not emit executable code and it never overrides capability, quality, artifact, or runtime gates. After the bootstrap proves the pipeline, run physically serialized 0.8M, approximately 4M, and approximately 15M scaling arms under identical data, steps, and seeds. Fifteen million parameters is the upper initial architecture, not a promise that the largest arm wins; promotion is entirely evidence-driven.

The canonical trajectory format is versioned JSONL with one row per observation. It binds source path/hash/JSON pointer and verification state; target model, data, runtime, toolchain, hardware, and evaluator identity; lineage arm/parent/root; canonical action; raw outcome values and label-presence masks; hard-reject reasons; and reward version/components. Raw outcomes are authoritative and reward is derived during training. Immutable copies and repeated action/runtime observations are not silently duplicated or overwritten.

The bootstrap split is deterministic and grouped by parent-lineage root, never by individual schedule: 31 train, 7 validation, and 7 test candidates for the current ONNX report. This prevents a parent and its one-target child from crossing splits. No cross-model claim is allowed until an outer test contains an unseen model revision or architecture. GGUF, joint-drop, baselines, and Stage-2 remeasurements remain separately identified auxiliary domains; provisional or partial labels are masked rather than filled in.

Training is a serialized tournament because the RTX 3050 has 8 GiB VRAM. The arms are supervised metric/ranking only, supervised plus masked-schedule learning, and the full masked plus metric plus pairwise/transition objective. Synthetic legal schedules may supply masked reconstruction, constraint, analytic byte, and contrastive targets. They may not supply invented KL, perplexity, throughput, or terminal rewards. DPO, IQL, SAC, or PPO cannot make a promotion claim on the current 45-example protocol; preference/offline-RL stages open only after at least 250 unique real evaluations, and online policy optimization remains anchored to real evaluator audits.

Every run fingerprints the config and dataset, seeds CPU and CUDA, records raw per-objective losses and held-out metrics, and writes atomic immutable checkpoints containing model, optimizer, scheduler, step, tournament arm, and CPU/CUDA RNG state. An interrupted/resumed run must reproduce the uninterrupted final tensor hash at the same step. The first learned milestone passes only when the dataset audit and resume proof pass and the learned ranker beats deterministic random selection plus the historical unchanged local-LLM arm on a lineage-held-out offline proposal test. This is a pipeline/bootstrap claim only; target-model improvement still requires new candidates to pass the unchanged real evaluator.

### Alternatives considered

- **Fine-tuning the cached Qwen GGUF** is impossible because the local file is an inference artifact, not trainable weights.
- **Downloading and LoRA-tuning Qwen2.5-0.5B immediately** was deferred because the official trainable snapshot is about 953 MiB while the coherent dataset contains only 45 observations; a text model would spend capacity on serialization and overfit before establishing that the schedule representation learns.
- **Training every method concurrently** was rejected because competing GPU jobs would reduce effective memory and contaminate timing. Data preparation can run concurrently, while GPU arms use identical serialized budgets.
- **Treating all 93 observations as exchangeable** was rejected because ONNX, GGUF, joint-drop, and Stage-2 measurements use different action and evaluator protocols.
- **Zero-data proxy rewards as benchmark truth** were rejected because analytic or weight-only proxies do not establish downstream quality or real runtime behavior.

### Consequences

The learned system is an additional proposal arm inside the existing guarded loop, not a replacement for real measurements. The first smoke can train quickly without a package install or model download, while the data collector and active-learning loop become the main path to strength. Scaling to a 15M policy, Qwen LoRA, preference optimization, or offline RL is gated by held-out evidence and real-label count rather than enthusiasm.

## Dependency trace

Every selected external component maps to a Phase 2 row above. Versions and hashes are pinned only when the milestone first installs them, after a clean resolver and smoke test on this machine.

| Capability | Selected component | Phase 2 row | First milestone | Current state |
|---|---|---|---|---|
| Reference model/logits | PyTorch + Transformers | Evaluation foundation rows | M3 | Chosen; pin/install pending. |
| WikiText-2 and probe realization | Datasets | Evaluation foundation row | M3 | Chosen; pin/install pending. |
| Windows peak-RAM measurement | psutil | Measurement foundation row | M3 | Chosen; pin/install pending. |
| Unit/integration tests | pytest | Verification foundation row | M3 | Chosen; pin/install pending. |
| Search state and mutations | Local typed engine | OpenEvolve, EvoPress, EvoTorch, and PyGAD rows | M5 | Build only the ADR-1/ADR-3 glue; no package dependency. |
| Transformers compression atoms | llm-compressor | Atoms library row | M4-M5 | Adopted conditionally; Pythia capability smoke test pending. |
| GGUF packing and CPU runtime | llama.cpp CLI | Quantization fallback and evaluation rows | M4-M7 | Adopted; binary/source pin and model-architecture smoke test pending. |
| ONNX export/runtime fallback | ONNX Runtime | Runtime row | M7 | Adopted but deferred until Tier 1. |
| Downstream task evaluation | lm-evaluation-harness | Evaluation row | M7 | Adopted but deferred until Tier 1. |
| Local semantic mutation | LM Studio HTTP endpoint | ADR-3 loop contract; no library required | M6 | Use schema-constrained HTTP; endpoint readiness test pending. |
| Learned schedule policy and surrogate | Local PyTorch Transformer | ADR-4 learned meta-optimizer | M6L | Chosen; no new dependency or model download for the first smoke. |

The initial M3 environment must contain only PyTorch, Transformers, Datasets, psutil, pytest, and their resolver-required transitive dependencies. Compression/search/export packages wait for their owning milestone so Tier 0 can expose dependency and measurement failures without a speculative stack hiding them.
