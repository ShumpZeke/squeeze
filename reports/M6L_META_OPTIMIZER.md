# M6L Learned Meta-Optimizer Report

Date: 2026-07-18  
Status: accepted Stage-1 bootstrap on Pythia-160M; cross-model promotion pending

## Outcome

SQUEEZE now trains a learned schedule optimizer rather than treating the compressed target model as the trained product. The promoted system is a three-checkpoint, approximately 4M-parameter schedule-native Transformer ensemble. It proposes legal per-weight INT4 block-128, INT4 block-256, and dynamic-INT8 assignments, while the unchanged real evaluator remains authoritative for artifact size, KL, target-CPU throughput, and fitness.

The strongest learned proposal is schedule `1f254cff44241e14a1ca4f6f459d083939116d79d75e85c22be28130fc1591e4`:

| Metric | Learned | Strongest matched random | Historical local LLM |
| --- | ---: | ---: | ---: |
| Fitness | 0.937129952 | 0.919110636 | 0.885966706 |
| Artifact bytes | 242,328,185 | 240,643,475 | n/a |
| KL divergence | 0.252174382 | 0.283119512 | n/a |
| Short CPU tok/s | 216.536 | 226.926 | n/a |

The learned margin over the strongest same-round random proposal is `+0.018019316`; the margin over the historical unchanged local-LLM arm is `+0.051163247`.

## Stability replay

The strongest learned and matched-random candidates were replayed five times each with alternating measurement order. KL was identical across all repeats for each artifact. CPU timing contained real outliers in both arms, so the frozen comparison uses median recomputed fitness.

| Replay statistic | Learned | Matched random |
| --- | ---: | ---: |
| Repeats | 5 | 5 |
| Median fitness | 0.926730255 | 0.802620327 |
| Median margin | +0.124109928 | — |
| Learned all-pairs win rate | 0.8 | — |

The replay verifier rehashes both model artifacts, the source active report, config/source/provenance receipts, and immutable snapshot before recomputing all ten samples and both summaries.

## Data and leakage controls

- Initial coherent dataset: 45 Pythia-160M ONNX candidates, split 31 train / 7 validation / 7 test by parent-lineage root.
- Current dataset after four real active batches: 77 observations, split 63 / 7 / 7. Active children inherit their parent's split, so held-out lineage membership never moves.
- Current dataset SHA-256: `B995F1DB6D55CFC94C8FC9D215B914B0268239EF95C97E4D387B5F5732D2C8C1`.
- Synthetic legal schedules provide masked reconstruction/legality labels only. No KL, speed, perplexity, feasibility outcome, or reward is invented.
- Test metrics are never used for training, weighting, or proposal selection.

## Training and hardware

- GPU: NVIDIA GeForce RTX 3050, 8 GiB.
- Training: CUDA BF16 with atomic model/optimizer/scheduler/RNG checkpoints.
- Scaling arms: approximately 0.8M, 4M, and 15M parameters.
- The 15M arm instantiated 14,516,746 parameters and peaked near 6.03 GiB allocated, but it did not beat the 4M arm and was not promoted for size alone.
- Live 15M/4M telemetry reached 100% GPU utilization, approximately 7.4-7.6 GiB device memory, about 90 W, and 61-67 C.
- A current-code exact-resume proof produced identical uninterrupted/resumed model SHA-256 `B75E16B20E1D8BB94C808952BDE889DE3E348BCB1470BF82E544845C0BE8AE32` and optimizer SHA-256 `5A8C0CDAC7AD2CF39E5B394B12350CE5C425F2669E3CBBB373BA9FB3839687AA` at step 10, with `resume_count=1`.

## Falsified alternatives

- Active Round 1 failed: learned best `0.633433192`, random best `0.890645105`.
- Round 3 did not supersede Round 2: learned best `0.906365371`, strongest prior random `0.919110636`.
- Validation-softmax ensemble weighting failed its ablation: learned best `0.868955033`, fresh random best `0.887330806`.
- On the 77-record dataset, a three-seed 0.8M rank-heavy/500-step arm had validation-Spearman median `-0.357143`.
- The matching three-seed 4M arm had validation-Spearman median `-0.214286`.

These failures remain evidence. They show that larger models, more steps, stronger ranking weight, or validation weighting are not automatically better in the current low-data regime.

## Evidence receipts

- Active report: `reports/meta-optimizer-active-round2.json`, SHA-256 `EF2EB3EB8FEF2A9545FF13C9627D9723113669D51C2AC6FE59108686A0A9DE54`.
- Active immutable snapshot: SHA-256 `8572A0A38297CF1CB1B1EA64FDA786C60F9C02DEC428F5CC41A5D70A35C3E399`.
- Replay report: `reports/meta-optimizer-replay-round2.json`, SHA-256 `B3A4DCC235F8F8B8B08EBB8CDC175C70C14569B9F7A83AD474FAE42EA8BE0D6D`.
- Replay immutable snapshot: SHA-256 `78F69EB5944CDB2BA39E30DFF07A86BD7652469CE84A2EA4FD134109A564A8F1`.

Run the final checks from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-active-round2.json
& .\.venv\Scripts\python.exe -m squeeze.verify.meta_optimizer reports\meta-optimizer-replay-round2.json
```

Expected result: 180 tests pass and both verifiers return `evidence_valid=true` and `accepted=true`.

## Claim boundary and next gate

This is a real learned-proposal win, but only a Pythia-160M Stage-1 bootstrap under one pinned ONNX evaluator. It is not evidence of cross-model generalization, a full Tier-1 quality champion, a Tier-2 export, or the requested Tier-3 3B-7B deployment target.

The next promotion gate is an outer test on an unseen model revision or architecture. Expensive preference/offline/online RL remains closed until at least 250 unique real evaluations exist; the current corpus has 77.
