# SQUEEZE Phase 1 Research Report

Research date: 2026-07-16. `PROMPT.md` is the source of truth. This report uses papers, official project documentation, model cards, and repository code; secondary summaries are excluded from technical conclusions.

## Pass A - Compression atoms

### Queries actually run

1. `site:arxiv.org GPTQ AWQ HQQ NF4 SparseGPT Wanda SVD-LLM post-training compression papers`
2. `site:arxiv.org QuIP# AQLM QTIP SignRoundV2 2-bit post-training quantization`
3. `site:arxiv.org ShortGPT Prune&Comp block pruning large language models`
4. `site:github.com GPTQ AWQ HQQ SparseGPT Wanda QTIP official repositories`
5. `site:arxiv.org "SignRoundV2"`
6. `site:arxiv.org "Prune&Comp" LLM`
7. `site:arxiv.org "QuIP#" quantization`
8. `site:arxiv.org "QTIP" trellis quantization incoherence processing`
9. `site:arxiv.org HQQ Half-Quadratic Quantization large language models`
10. `site:github.com/mobiusml/hqq HQQ official repository`
11. `site:arxiv.org bitsandbytes NF4 NormalFloat post-training inference`
12. `site:github.com/ggerganov/llama.cpp K-quants GGUF quantization README`
13. `site:github.com Prune&Comp magnitude compensation official`
14. `site:github.com "ShortGPT" Block Influence official`

### Instruction-set catalog

| Atom | What it really provides | Fidelity and compression evidence | Training and CPU deployment consequence |
|---|---|---|---|
| GPTQ | One-shot, approximate-second-order weight quantization. | The paper reports practical 3-bit and 4-bit weights with negligible degradation on its tested large models, plus GPU speedups; its 2-bit mode is described only as reasonable, not near-lossless ([paper](https://arxiv.org/abs/2210.17323)). | Post-training with calibration. The original speed evidence is GPU-specific, so CPU support must come from a runtime such as GGUF or ONNX rather than the algorithm name. |
| AWQ | Activation statistics identify salient channels and an equivalent scaling protects them without irregular mixed-precision storage. | The authors protect about 1% of salient weights and report more than 3x speedup in their TinyChat GPU runtime ([paper](https://arxiv.org/abs/2306.00978)). | No backpropagation or reconstruction, but it needs calibration activations. CPU speed is a runtime question; the atom alone does not prove it. |
| HQQ | Calibration-free half-quadratic weight quantization with per-module dynamic configurations. | The official implementation supports 1, 2, 3, 4, and 8-bit settings ([repository](https://github.com/dropbox/hqq)). | Fast fused backends are primarily GPU-oriented and have axis/group restrictions. Treat HQQ as an atom candidate, not proof of CPU acceleration. |
| bitsandbytes NF4 | A 4-bit NormalFloat storage type designed for normally distributed weights, introduced for QLoRA. | QLoRA uses a frozen NF4 base to fine-tune a 65B model on one 48GB GPU while preserving its reported full-precision fine-tuning quality ([paper](https://arxiv.org/abs/2305.14314)). | NF4 is excellent for training memory, but it is not by itself a cheap-CPU inference format. Do not confuse a training storage format with a deployable CPU kernel. |
| GGUF K-quants | A shipping family of block quantizers with broad llama.cpp backend support and tensor-level type overrides. | The official encoding table records effective rates such as 2.5625 bpw for Q2_K and 4.5 bpw for Q4_K ([encoding table](https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes)). | This is the strongest default CPU deployment path because llama.cpp consumes the packed representation directly and supports imatrix plus per-tensor quant types ([quantizer documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)). |
| SparseGPT | One-shot Hessian-aware pruning with unstructured and semi-structured masks. | The paper reports at least 50% sparsity without retraining and up to 60% unstructured sparsity with negligible perplexity increase on its largest tested models ([paper](https://arxiv.org/abs/2301.00774)). | Sparse weights reduce stored nonzeros only if the export/runtime preserves and accelerates the pattern. Dense CPU kernels can erase the theoretical win. |
| Wanda | Activation-weight magnitude scoring, without weight reconstruction. | The method requires no retraining or weight update and is competitive with more intensive pruning in its paper ([paper](https://arxiv.org/abs/2306.11695)). | Cheap to score and useful for seeding, but unstructured zeros are not a CPU speedup unless a real sparse kernel consumes them. |
| SVD-LLM | Post-training low-rank factorization with activation-aware whitening and a compensating update. | The ICLR paper evaluates multiple model families and reports the largest gains over prior SVD methods at high compression ([paper](https://arxiv.org/abs/2403.07378)). | Low rank changes one dense multiply into two smaller multiplies. Admit a rank only when measured parameter count and end-to-end CPU latency both improve. |
| QuIP# | Hadamard incoherence plus lattice vector codebooks for extreme low-bit weight quantization. | The paper targets at most 4 bits per weight and reports fast inference with strong extreme-compression fidelity ([paper](https://arxiv.org/abs/2402.04396)). | Correction to the frozen premise: QuIP# explicitly includes fine-tuning, so it is not a strictly retraining-free atom. |
| AQLM | Additive multi-codebook quantization optimized using calibration activations and block-level tuning. | It targets 2-3 bits per parameter; the paper supplies CPU kernels and reports up to 4x layer-wise CPU speedup for supported encodings ([paper](https://arxiv.org/abs/2401.06118)). | A serious extreme-bit candidate, but only its implemented codebook shapes are admissible. Arbitrary AQLM schedules are not automatically kernel-backed. |
| QTIP | Trellis-coded quantization after incoherence processing. | The paper reports state-of-the-art quality and speed with hardware-oriented lookup and lookup-free trellises ([paper](https://arxiv.org/abs/2406.11235)). | Keep experimental until the exact target architecture, bit rate, and Windows CPU path are demonstrated. |
| SignRoundV2 | Sensitivity-guided layer allocation plus scale pre-tuning for very low bits. | The paper reports strong 2-bit results and about 1% variance from full precision at 4-5 bits on its tests ([paper](https://arxiv.org/abs/2512.04746)). | The maintained AutoRound implementation is attractive for calibration and allocation; CPU speed still depends on its export format and runtime. |
| ShortGPT | Whole-block removal ranked by Block Influence, the similarity between block input and output. | It is training-free and orthogonal to quantization ([paper](https://arxiv.org/abs/2403.03853)). | Whole-block removal is the clearest atom here that reduces dense compute proportionally without a sparse kernel. |
| Prune&Comp | Iterative layer removal with offline magnitude compensation. | With five Llama-3-8B layers removed, the paper reports 93.19% retained question-answering performance and a 4.01-point gain over its baseline ([paper](https://arxiv.org/abs/2507.18212)). | Training-free and zero runtime overhead, but no official implementation was found in the recorded searches; reimplement only after the equations and target-model behavior are reproduced. |

### Pass A decision

The initial deployable instruction set should be narrower than the paper catalog:

- Baseline quantization: GGUF K-quants and ONNX Runtime blockwise INT4, because both have real CPU operators.
- Searchable structured compute reduction: whole-block dropping first.
- Searchable unstructured pruning only when the chosen runtime proves that the exact sparse pattern is accelerated.
- Searchable low-rank factors only when the exported graph contains real smaller multiplies and measured latency improves.
- AQLM, QTIP, HQQ, and SignRoundV2 remain adapters behind capability checks; unsupported configurations receive negative-infinity fitness.
- QuIP# is reference evidence, not a retraining-free default.

## Pass B - Direct competitors

### Queries actually run

1. `site:aclanthology.org AMQ EMNLP 2025 AutoML mixed precision weight-only quantization`
2. `site:arxiv.org EvoPress ScaleBITS RAMP GAMMA LAMPQ CoopQ LLM mixed precision quantization`
3. `site:unsloth.ai Dynamic 2.0 GGUF per-layer quantization KL divergence`
4. `PrismML Bonsai 27B Apache 2.0 ternary binary compression official Hugging Face`
5. `site:arxiv.org EvoPress evolutionary compression large language models`
6. `site:arxiv.org ScaleBITS hardware aligned bitwidth search LLM`
7. `site:arxiv.org RAMP reinforcement learning adaptive mixed precision on-device LLM`
8. `site:arxiv.org GAMMA LAMPQ CoopQ global bit allocation LLM quantization`
9. `site:arxiv.org LAMPQ LLM mixed precision quantization Fisher sensitivity`
10. `site:arxiv.org CoopQ LLM mixed precision quantization interaction`
11. `"CoopQ" quantization LLM`
12. `"LAMPQ" LLM quantization`
13. `mixed precision LLM quantization cooperative game layer interactions paper`
14. `Fisher sensitivity global bit allocation LLM mixed precision paper`
15. `site:unsloth.ai/blog "Dynamic 2.0"`
16. `site:unsloth.ai "Dynamic 2.0 GGUF"`
17. `site:huggingface.co/unsloth Dynamic 2.0 GGUF KL divergence`
18. `site:github.com/unslothai "Dynamic 2.0"`
19. `site:prismml.com PrismML Bonsai training retraining quantization post-training`
20. `site:huggingface.co/prism-ml Bonsai 27B training method ternary binary`
21. `site:prismml.com/news Bonsai 27B Apache 2.0 training data`
22. `site:github.com/prism-ml Bonsai quantization kernels`
23. `site:github.com "ScaleBITS" mixed precision`
24. `site:github.com "CoopQ" mixed precision LLM`

### Competitor map

| Competitor | Search and objective | What it does not establish |
|---|---|---|
| AMQ | Searches layer-wise weight bit widths under a memory constraint using virtual quantization, a quality predictor, and iterative search; the authors frame a search space over 10^100 configurations ([ACL paper](https://aclanthology.org/2025.emnlp-main.1799/)). | Quantization only; no joint pruning/low-rank ordering, measured cheap-CPU reward, or open-ended loop. |
| EvoPress | Evolution over actual model compression error instead of additive layer proxies; covers dynamic quantization, unstructured sparsity, and layer dropping ([paper](https://arxiv.org/abs/2410.14649)). | The official code has separate quantization, pruning, and drop searches rather than one ordered multi-atom genome, and its generated compressed databases can require 100-200 GB ([repository](https://github.com/IST-DASLab/EvoPress)). It does not optimize measured CPU tok/s and RAM. |
| ScaleBITS | Hardware-aligned block partitioning plus a scalable greedy approximation for bit allocation; reports improvements over uniform and sensitivity baselines without runtime overhead ([paper](https://arxiv.org/abs/2602.17698)). | Mixed-precision quantization only. It is a stronger baseline against any claim that bit-width allocation itself is novel. |
| RAMP | Soft Actor-Critic chooses per-layer bits from activation, weight, and structure features; the paper exports allocations to GGUF and reports a Llama-2-7B point that is smaller and lower-perplexity than uniform AWQ ([paper](https://arxiv.org/abs/2603.17891)). | No joint compression atoms or measured hardware in the reward described by the abstract. It is a recent preprint and needs code/result reproduction before adoption. |
| GAMMA | Learns reusable module precision preferences with hidden-state reconstruction and projects them to exact budgets with integer programming ([paper](https://arxiv.org/abs/2605.18475)). | Quantization only; no direct CPU speed/RAM objective or operation ordering. |
| CoopQ | Uses Shapley-style cooperative-game estimates to capture cross-layer interactions and solves a binary quadratic 2-bit/4-bit allocation ([ACL paper](https://aclanthology.org/2026.findings-acl.373/)). | Quantization only; no kernel-aware measured CPU objective. |
| LampQ | The located primary paper is for Vision Transformers, not LLMs ([paper](https://arxiv.org/abs/2511.10004)). | It must not be presented as a direct LLM competitor without another primary source. |
| Unsloth Dynamic 2.0 | Ships model-specific GGUF recipes, changes quantization type across possible layers, calibrates on more than 1.5M curated tokens for some models, and benchmarks perplexity and KL divergence ([official documentation](https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs)). | The public page does not disclose a reproducible selection objective or search algorithm. Treat released quants as mandatory artifacts to benchmark, not an importable search implementation. |
| PrismML Bonsai | Native binary and ternary models use end-to-end low-bit language weights and custom kernels; the ternary representation is 1.71 effective bits per weight, while the binary representation is 1.125 bits per weight ([official release](https://prismml.com/news/bonsai-27b)). | This is trained low-bit model production, not post-training compression of an arbitrary model. PrismML states Bonsai 27B was trained on Google TPUs ([official announcement](https://prismml.com/news/prismml-releases-bonsai-27b)). It is a download baseline when a released model covers the use case, not an atom SQUEEZE can reproduce on this machine. |

### New 2026 gap-closing work

The frozen prompt's candidate gap “nobody jointly searches techniques” is no longer defensible:

- A June preprint jointly optimizes architecture and mixed-precision quantization and reports accuracy-latency advantages over a sequential pipeline ([paper](https://arxiv.org/abs/2606.04063)).
- A separate June preprint jointly learns structural pruning and mixed-precision policies in one space ([paper](https://arxiv.org/abs/2606.07819)).
- UniQL, published at ICLR 2026, combines quantization-aware low-rank compression with on-device configurable pruning and reports 4x-5.7x memory reduction plus 2.7x-3.4x throughput improvement at its tested point ([paper](https://arxiv.org/abs/2512.03383)). Its cloud workflow includes fine-tuning, so it does not close the retraining-free lane.
- SPQ combines SVD, pruning, and uniform quantization, but its current evidence is a single preprint/repository and must be reproduced before it is used as a strong baseline ([paper](https://arxiv.org/abs/2602.18420), [repository](https://github.com/JiaminYao/spq-compression)).

### Positioning statement

SQUEEZE does not own “per-layer compression search,” “evolutionary compression,” or even “joint compression techniques.” Those claims are occupied by the work above.

The remaining candidate lane is narrower: **post-training, retraining-free compression of an arbitrary model using an ordered per-layer schedule, with every candidate constrained by a real export kernel and selected against measured CPU throughput, peak RAM, and fidelity on the target machine.** The open-ended LLM proposer is an experiment, not the novelty claim; it must beat the random-mutation arm.

Continue only as an adoption-first Tier 1 experiment. If the implementation merely rediscovers an EvoPress/ScaleBITS-style bit allocation, fails to beat the strongest reproduced dynamic baseline, or produces a smaller artifact that is slower on the target CPU, pivot to packaging the best existing method. This is a kill gate, not a promise that the gap remains open.

## Pass C - Search-loop precedents

### Queries actually run

1. `AlphaDev faster sorting algorithms Nature primary paper reinforcement learning virtual CPU`
2. `FunSearch mathematical discoveries Nature primary paper program search LLM evaluator`
3. `AlphaEvolve Google DeepMind paper evolutionary coding agent official`
4. `OpenEvolve CodeEvolve island MAP-Elites evaluator GitHub primary source`

### Mechanics and consequences

| System | Mechanics that matter here | SQUEEZE consequence |
|---|---|---|
| AlphaDev | An AlphaZero-style agent acts over virtual CPU instructions and is rewarded for correctness plus measured performance; discovered routines were integrated into LLVM ([Nature paper](https://www.nature.com/articles/s41586-023-06004-9)). | The key lesson is measurement at the level that matters. CPU tok/s cannot be replaced by compressed file size. |
| FunSearch | A frozen LLM proposes programs, while a deterministic evaluator rejects incorrect ideas and scores valid ones; the system scales asynchronously ([Nature paper](https://doi.org/10.1038/s41586-023-06924-6)). | The proposer may be creative, but it never becomes the source of truth. Invalid schedules die in the evaluator. |
| AlphaEvolve | LLM-generated code mutations are combined with automated evaluators and evolutionary selection across an archive ([white paper](https://arxiv.org/abs/2506.13131)). | Use the local model only for semantic mutations; retain random mutation as the causal baseline. |
| OpenEvolve | Its repository implements multiple islands, migration, an evaluator cascade, and MAP-Elites-style quality-diversity storage ([repository](https://github.com/algorithmicsuperintelligence/openevolve)). | Strong general backbone candidate if its evaluator can return SQUEEZE's staged metrics without forcing code mutation as the genome. |
| CodeEvolve | Open-source evolutionary coding agent with optional islands and MAP-Elites ([paper](https://arxiv.org/abs/2510.14150), [repository](https://github.com/inter-co/science-codeevolve)). | Viable fallback, but less directly compression-specific than EvoPress. |
| EvoPress | Directly evolves non-uniform compression profiles against model-level error ([paper](https://arxiv.org/abs/2410.14649)). | Its compression representation and efficient search are the domain baseline; Phase 2 should test reuse before importing a generic coding agent. |

Backbone decision criterion for Phase 2: prefer the smallest maintained implementation that supports deterministic genome mutation, staged evaluators, checkpoint/resume, separate proposer/random arms, multiple islands, and a two-dimensional archive. Do not adopt code-generation machinery that the schedule representation does not need.

## Pass D - Cheap-hardware ground truth

### Queries actually run

1. `site:github.com/ggml-org/llama.cpp I-quants slower CPU K-quants benchmark imatrix`
2. `site:github.com/microsoft/BitNet bitnet.cpp official CPU 1.58 bit benchmark`
3. `site:arxiv.org T-MAC CPU table lookup low-bit LLM 2.4 6.2 x86`
4. `site:onnxruntime.ai/docs performance quantization CPU int4 LLM official`
5. `site:arxiv.org LLM CPU inference memory bandwidth bottleneck tokens per second quantization`
6. `site:github.com/ggml-org/llama.cpp memory bandwidth bottleneck CPU inference benchmark`
7. `site:github.com/microsoft/T-MAC T-MAC x86 speedup official repository`
8. `site:github.com/ggml-org/llama.cpp imatrix README calibration official`

### Findings that must enter the reward

1. Autoregressive CPU decoding is commonly memory-bandwidth-bound. QTIP states that weight-only PTQ can improve throughput because inference is usually memory-bound ([paper](https://arxiv.org/abs/2406.11235)); llama.cpp maintainers and users report the same practical bottleneck ([CPU discussion](https://github.com/ggml-org/llama.cpp/discussions/3167)). Size is therefore useful but not sufficient.
2. Kernel availability dominates nominal precision. llama.cpp's current feature matrix explicitly marks I-quants slower than comparable-size K-quants on CPU and several other backends ([feature matrix](https://github.com/ggml-org/llama.cpp/wiki/Feature-matrix)). Fitness must keep size and speed as separate axes.
3. GGUF can encode an imatrix, tensor-specific quant types, and explicit layer pruning ([quantizer documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)). Imatrix is a useful seed signal, not ground truth: maintainers document calibration-text overfitting risks ([discussion](https://github.com/ggml-org/llama.cpp/discussions/5263)).
4. bitnet.cpp is a real CPU runtime for natively ternary models and reports x86 speedups between 2.37x and 6.17x in its test set ([official repository](https://github.com/microsoft/BitNet)). It does not turn an arbitrary post-trained dense model into a faithful BitNet model; admit it only for a compatible native representation.
5. T-MAC uses lookup tables for low-bit CPU inference and reports strong platform-specific gains, but its maintainers explicitly decline to guarantee significant speedup on older x86 systems and document a heavier Windows toolchain ([official repository](https://github.com/microsoft/T-MAC)). It is an export experiment, not the default evaluator.
6. ONNX Runtime supports blockwise INT4/UINT4 MatMul with RTN, GPTQ, and HQQ algorithms, but warns that missing hardware instructions and quantize/dequantize overhead can make a quantized model slower ([official documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)). Record the execution provider and operator coverage for every timing.

### This machine

Live inspection on 2026-07-16 found an Intel Core i5-12400F with 6 physical cores, 12 logical processors, and 15.86 GiB installed RAM. These are local measurements from PowerShell, not literature claims. Tier 0 must pin thread count, affinity policy, context, prompt, generated-token count, warmup, and background-load notes. The final 8GB-RAM-class Tier 3 claim cannot be proven from this 15.86 GiB machine alone; it will require a documented constrained-memory protocol or a real 8GB target.

### Reward implications

- Stage 1: serialized artifact bytes, KL divergence on the fixed probe, kernel-support verdict, and transform time.
- Stage 2: WikiText-2 perplexity, CPU decode tok/s, prompt tok/s, peak process RSS, and end-to-end load time.
- Hard reject: unsupported operator, runtime fallback that densifies the representation, load failure, non-finite output, or perplexity degradation above the frozen threshold.
- Archive coordinates: measured compression ratio and measured CPU decode speed, not nominal bits and estimated FLOPs.
- Store the exact runtime build, CPU flags, thread count, model hash, probe hash, and command beside every measurement.

## Pass E - Gap synthesis

### Queries actually run

1. `site:arxiv.org LLM joint quantization pruning low-rank compression evolutionary search hardware-aware CPU`
2. `site:arxiv.org automated mixed-technique LLM compression quantization pruning low-rank schedule`
3. `site:github.com LLM compression search quantization pruning low-rank CPU benchmark`
4. `site:arxiv.org continual open-ended evolutionary compression LLM`

### One-page synthesis

What exists:

- Mature post-training quantizers, pruning atoms, low-rank methods, depth pruning, and CPU runtimes.
- Strong automated bit allocation from AMQ, ScaleBITS, RAMP, GAMMA, CoopQ, and Unsloth.
- Model-level evolutionary compression from EvoPress.
- Joint technique systems, including UniQL and recent joint architecture/pruning-plus-quantization work.
- Native low-bit trained releases from PrismML that can dominate “compress it yourself” when the released model already fits the user's need.

What does not yet have convincing primary-source closure:

- One reproducible, retraining-free tool that accepts an arbitrary Transformers model and searches an ordered per-layer combination of quantization, structured compute removal, and low rank.
- A search whose optimization loop measures actual cheap-Windows-CPU tok/s and peak RAM while rejecting schedules without a deployed kernel.
- Evidence that an LLM proposer improves this search over well-tuned random/evolutionary mutation.

The highest-risk assumption is **that a joint, kernel-constrained schedule has enough remaining freedom to Pareto-dominate strong deployable dynamic quantization after real CPU overhead is counted**. Existing work has already captured much of the easy win from protecting sensitive layers. Low rank and sparsity may add theoretical compression while losing wall-clock speed through extra multiplies, densification, or weak kernels.

The Tier 1 kill test must test that assumption first:

1. Reproduce FP16, uniform 8-bit, and uniform 4-bit measurements through one evaluator.
2. Reproduce a dynamic-quantization baseline using EvoPress or the closest maintained equivalent.
3. Search the smallest joint space that adds whole-block dropping to per-layer GGUF/ONNX bit allocation.
4. Require the champion to Pareto-dominate uniform 4-bit on compression and fidelity as the frozen gate states.
5. Separately require it to match or beat the reproduced dynamic baseline and avoid slower CPU decode before claiming SQUEEZE adds research value.
6. If only the frozen uniform-4-bit gate passes, continue engineering only as a useful wrapper; do not claim a novel search result.
7. If the dynamic baseline wins, pivot to adopting and packaging it.

## Live repository health

Checked with the GitHub API on 2026-07-16 UTC. “Open” below is GitHub's combined open issue/pull-request count, so it is a load signal rather than a defect count.

| Repository | Last push / archive state / open load | Disposition |
|---|---|---|
| [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) | Pushed 2024-03-27; not archived; 27 open. | Reference implementation only; stale for direct adoption. |
| [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) | Pushed 2025-07-17; not archived; 189 open. | Reference/compatibility baseline; prefer maintained integrations. |
| [dropbox/hqq](https://github.com/dropbox/hqq) | Pushed 2026-02-26; not archived; 2 open; an issue was closed 2026-03-18 ([issue](https://github.com/dropbox/hqq/issues/175)). | Evaluate as an atom adapter. |
| [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Pushed 2026-07-16; not archived; 44 open; issue activity is same-day ([issue](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/2005)). | Healthy, but NF4 is not the CPU export default. |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Pushed 2026-07-17 UTC; not archived; 1,864 open; issue activity is same-day ([issue](https://github.com/ggml-org/llama.cpp/issues/20914)). | Adopt as primary GGUF runtime/export candidate. |
| [IST-DASLab/sparsegpt](https://github.com/IST-DASLab/sparsegpt) | Pushed 2024-08-20; not archived; 18 open. | Reference atom; prefer a maintained library integration. |
| [locuslab/wanda](https://github.com/locuslab/wanda) | Pushed 2024-08-09; not archived; 47 open. | Reference metric/seed; prefer a maintained integration. |
| [AIoT-MLSys-Lab/SVD-LLM](https://github.com/AIoT-MLSys-Lab/SVD-LLM) | Pushed 2025-08-28; not archived; 32 open. | Evaluate equations and exportability before adoption. |
| [Cornell-RelaxML/quip-sharp](https://github.com/Cornell-RelaxML/quip-sharp) | Pushed 2024-10-29; not archived; 8 open. | Reference only because the method includes fine-tuning. |
| [Vahe1994/AQLM](https://github.com/Vahe1994/AQLM) | Pushed 2026-02-26; not archived; 15 open. | Evaluate its exact CPU-supported encodings. |
| [Cornell-RelaxML/qtip](https://github.com/Cornell-RelaxML/qtip) | Pushed 2025-06-22; not archived; 5 open. | Experimental adapter only until Windows CPU proof. |
| [intel/auto-round](https://github.com/intel/auto-round) | Pushed 2026-07-16; not archived; 101 open; issue activity is same-day ([issue](https://github.com/intel/auto-round/issues/2037)). | Evaluate for SignRoundV2 and maintained calibration/export. |
| [IST-DASLab/EvoPress](https://github.com/IST-DASLab/EvoPress) | Pushed 2026-06-14; not archived; 0 open; latest located closure was 2026-01-07 ([issue](https://github.com/IST-DASLab/EvoPress/issues/7)). | Mandatory search baseline and reuse candidate. |
| [algorithmicsuperintelligence/openevolve](https://github.com/algorithmicsuperintelligence/openevolve) | Pushed 2026-07-14; not archived; 108 open; recent timeout fix activity ([issue](https://github.com/algorithmicsuperintelligence/openevolve/issues/297)). | Evaluate as general island/MAP-Elites backbone. |
| [inter-co/science-codeevolve](https://github.com/inter-co/science-codeevolve) | Pushed 2026-04-08; not archived; 1 open. | Fallback backbone candidate. |
| [microsoft/BitNet](https://github.com/microsoft/BitNet) | Pushed 2026-07-16; not archived; 305 open; a current ARM correctness issue remains open ([issue](https://github.com/microsoft/BitNet/issues/585)). | Export option only for compatible native ternary representations. |
| [microsoft/T-MAC](https://github.com/microsoft/T-MAC) | Pushed 2025-06-05; not archived; 46 open. | Experimental CPU backend; Windows and CPU-specific risk. |
| [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | Pushed 2026-07-17 UTC; not archived; 1,445 open; issue activity is same-day ([issue](https://github.com/microsoft/onnxruntime/issues/29613)). | Adopt as the ONNX runtime candidate. |
| [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | Pushed 2026-07-16; not archived; 121 open; issue activity is same-day ([issue](https://github.com/vllm-project/llm-compressor/issues/2933)). | Evaluate first as the unified compression-atom library. |

No repository in this table is installed merely because it is active. Phase 2 owns adopt/import/skip decisions and must reproduce the relevant API and kernel path before adding a dependency.
