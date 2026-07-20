# M6 Tier 1 Tested-Family Gate-Failure Report

Date: 2026-07-18  
Frozen Prompt v2 SHA-256: `C95F9EA6437D7BA3A899D0DDA4C608AF75D371131F9BF5307CB73D5AB0C641C9`  
Canonical implementation commit: `cef7578dd0ddfee8933c63537f4ff38530caa0dd`

## Outcome

Tier 1 has not passed. The current result proves that the implemented ONNX family and the single-protected-block GGUF family do not beat a fair uniform 4-bit baseline on the compression/fidelity frontier.

This is a verified negative result, not an incomplete run:

- `reports/tier1-gguf.json` has `status = gate-failed`, `champion = null`, and zero eligible candidates.
- All 12 non-uniform candidates passed the frozen 10% perplexity hard gate.
- Every candidate improved fidelity but was larger than both same-runtime uniform-4 comparators.
- This does not yet close Pass E's broader joint-schedule kill test, which also requires whole-block dropping and a strong deployable dynamic baseline. Tier 2 and Tier 3 remain blocked while that M6 work continues.

## Fair frontier

All rows use llama.cpp `b10066` commit `86a9c79f866799eb0e7e89c03578ccfbcc5d808e`, the same FP16 GGUF, fixed probe, saved FP16 logits, six CPU threads, clean-load protocol, and CPU runtime.

| Schedule | Bytes | KL | PPL degradation | Frontier result |
|---|---:|---:|---:|---|
| Uniform Q4_0 | 103,461,056 | 0.368604 | 40.8988% | Smallest uniform-4 comparator |
| Uniform Q4_K_M | 109,847,744 | 0.210799 | 20.6001% | More faithful uniform-4 comparator |
| Best non-uniform, protect block 8 | 133,659,584 | 0.055342 | 5.8292% | Fails: larger than both comparators |

The best candidate is `30,198,528` bytes larger than Q4_0 and `23,811,840` bytes larger than Q4_K_M. It therefore Pareto-dominates neither. The cross-runtime ONNX uniform-INT4 result is retained only as historical context because its runtime and probe identity differ; it is excluded from acceptance.

## Search-mechanics evidence

`reports/tier1-structure.json` independently preserves the completed loop mechanics without accepting the failed ONNX quality result:

- generation 10;
- two islands;
- 45 unique candidates;
- 26 MAP-Elites cells;
- random arm: 20 proposals, 8 wins;
- local-LLM arm: 20 proposals, 8 wins;
- held-out generation-10 check passed;
- checkpoint `resume_count = 1`;
- source report and resumed checkpoint bytes/SHA-256 verified.

Structural report SHA-256: `6047EC792D01996A08D680463488D5C35161AEAA9B8A4A58853DBFCA455A42A9`  
Structural immutable SHA-256: `21DFE66C1A923ECFEDB775F9CF1D2FC3B6F499E226F5D6D41C680EC53BD0CA17`

## Clean-load and replay evidence

The canonical timing receipt below was later found insufficiently stable by fresh QA and is superseded for future runs. Commit `6606a22` strengthens the protocol with a 30-second cooldown, three consecutive one-second whole-system CPU samples at or below 10%, physical-core affinity, Windows High priority, and 11 internal repetitions. Its direct three-run Q4_K_M probe measured `412.767873`, `414.255377`, and `408.614685` tok/s (about `1.37%` maximum pairwise spread). A new canonical report is pending the full Pass-E joint search.

The standalone verifier:

- rehashed the FP16 source, probe, saved logits, five llama.cpp/toolchain receipts, structural report, 12 candidates, two uniform comparators, and immutable snapshot;
- rebuilt Q4_0 and Q4_K_M byte-for-byte;
- reproduced both comparator PPL and KL values exactly;
- replayed Q4_0 at `446.958005` versus recorded `444.757` tok/s;
- replayed Q4_K_M at `394.349474` versus recorded `397.494` tok/s;
- returned `evidence_valid = true`, `accepted = false`, and exit code `2`.

## Canonical receipts

- Mutable report SHA-256: `F2065434AD95035F64AFC9D38699773B6771ECAAFE039B020A6119D9E6E995AD`
- Immutable report SHA-256: `836C718075E43BEA130D52500D746827FDE2CB59BD2DEDCC06AD3FF6B88CA162`
- Evaluation identity: `A2668DE2319E58E873C1E51912B3BDF8DEA58B53842C2106931CD0CA823345D7`
- Full repository tests before evidence: `129 passed`
- Disk after evidence: project `31.629 GiB`; C: free `121.001 GiB`

## Rerun

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_structure_report --source reports\tier1.json --output reports\tier1-structure.json
& .\.venv\Scripts\python.exe -m squeeze.search.tier1_gguf_pipeline --config configs\tier1-gguf-pythia-160m.toml
& .\.venv\Scripts\python.exe -m squeeze.verify.tier1_gguf reports\tier1-gguf.json --config configs\tier1-gguf-pythia-160m.toml
```

The last two commands intentionally exit `2` for this evidence: the report is valid, but Tier 1 is not accepted.

## Scope and next required work

Do not begin Tier 2 or Tier 3 under the frozen contract. Complete Pass E's smallest joint bit-allocation plus whole-block-drop space, reproduce the closest maintained deployable dynamic baseline, and rerun the strengthened timing/verifier protocol. The current family result must not be relabeled as a pass or as proof that the broader assumption has already failed.
