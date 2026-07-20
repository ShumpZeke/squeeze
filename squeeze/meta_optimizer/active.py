from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any, Sequence

import onnx

from squeeze.baselines.graph import discover_weight_matmuls
from squeeze.baselines.manifest import write_content_addressed_json
from squeeze.baselines.onnx_artifacts import (
    artifact_receipt,
    ensure_reference_model,
    sha256_file,
)
from squeeze.eval.tier0 import (
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    write_json_atomic,
)
from squeeze.genome import Schedule
from squeeze.meta_optimizer.proposer import (
    CheckpointEnsemble,
    ClassicalScheduleEnsemble,
    select_active_candidates,
)
from squeeze.search.pipeline import PROJECT_ROOT, REFERENCE_MODEL, _disk_guardrail
from squeeze.search.tier1 import schedule_to_node_specs
from squeeze.search.tier1_artifacts import ensure_tier1_candidate
from squeeze.search.tier1_pipeline import (
    _git_commit,
    _inside_project,
    _measure_stage1,
    _require_reproducible_git_state,
    _tier0_protocol,
    load_tier1_config,
)


def _finite(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or any(not math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def compare_active_results(
    *,
    learned_fitness: Sequence[float],
    matched_random_fitness: Sequence[float],
    historical_local_llm_fitness: float,
    prior_active_random_fitness: Sequence[float] = (),
) -> dict[str, object]:
    learned = _finite(learned_fitness, name="learned_fitness")
    random = _finite(matched_random_fitness, name="matched_random_fitness")
    local_llm = float(historical_local_llm_fitness)
    if not math.isfinite(local_llm):
        raise ValueError("historical_local_llm_fitness must be finite")
    prior_random = tuple(float(value) for value in prior_active_random_fitness)
    if any(not math.isfinite(value) for value in prior_random):
        raise ValueError("prior_active_random_fitness must contain finite values")
    learned_best = max(learned)
    random_best = max(random)
    prior_random_best = max(prior_random) if prior_random else None
    strongest_baseline = max(
        random_best,
        local_llm,
        prior_random_best if prior_random_best is not None else -math.inf,
    )
    accepted = learned_best > strongest_baseline
    return {
        "accepted": accepted,
        "status": "learned-beats-baselines" if accepted else "bootstrap-no-strict-win",
        "learned_best_fitness": learned_best,
        "matched_random_best_fitness": random_best,
        "historical_local_llm_best_fitness": local_llm,
        "prior_active_random_best_fitness": prior_random_best,
        "strongest_baseline_fitness": strongest_baseline,
        "learned_minus_random": learned_best - random_best,
        "learned_minus_local_llm": learned_best - local_llm,
    }


def rank_active_parents(
    *,
    source_evaluations: Sequence[dict[str, object]],
    prior_reports: Sequence[dict[str, object]],
    count: int = 3,
) -> tuple[dict[str, object], ...]:
    if count < 1:
        raise ValueError("active parent count must be positive")
    by_fingerprint: dict[str, dict[str, object]] = {}
    candidates: list[object] = list(source_evaluations)
    for report in prior_reports:
        evaluations = report.get("evaluations")
        if not isinstance(evaluations, list):
            raise ValueError("prior active report has invalid evaluations")
        candidates.extend(evaluations)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("active parent candidate is not an object")
        schedule_payload = candidate.get("schedule")
        metrics = candidate.get("metrics")
        if not isinstance(schedule_payload, dict) or not isinstance(metrics, dict):
            raise ValueError("active parent candidate is incomplete")
        schedule = Schedule.from_dict(schedule_payload)
        fingerprint = schedule.fingerprint()
        if fingerprint != candidate.get("schedule_fingerprint"):
            raise ValueError("active parent schedule fingerprint mismatch")
        fitness = float(metrics.get("fitness", math.nan))
        if not math.isfinite(fitness):
            raise ValueError("active parent fitness is non-finite")
        previous = by_fingerprint.get(fingerprint)
        if previous is None or fitness > float(previous["metrics"]["fitness"]):
            by_fingerprint[fingerprint] = candidate
    ranked = sorted(
        by_fingerprint.values(),
        key=lambda item: (
            float(item["metrics"]["fitness"]),
            str(item["schedule_fingerprint"]),
        ),
        reverse=True,
    )
    if len(ranked) < count:
        raise ValueError("active search has fewer unique parents than requested")
    return tuple(ranked[:count])


def summarize_replay(
    *,
    learned_fitness: Sequence[float],
    matched_random_fitness: Sequence[float],
) -> dict[str, object]:
    learned = _finite(learned_fitness, name="learned_fitness")
    matched_random = _finite(
        matched_random_fitness,
        name="matched_random_fitness",
    )
    learned_median = float(statistics.median(learned))
    random_median = float(statistics.median(matched_random))
    wins = sum(left > right for left in learned for right in matched_random)
    comparisons = len(learned) * len(matched_random)
    accepted = learned_median > random_median
    return {
        "accepted": accepted,
        "status": (
            "learned-median-beats-matched-random"
            if accepted
            else "no-strict-median-win"
        ),
        "learned_median_fitness": learned_median,
        "matched_random_median_fitness": random_median,
        "median_margin": learned_median - random_median,
        "learned_pairwise_win_rate": wins / comparisons,
        "learned_repeats": len(learned),
        "matched_random_repeats": len(matched_random),
    }


def _receipt(path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def run_active_evaluation(
    *,
    config_path: Path,
    source_report_path: Path,
    dataset_path: Path,
    manifest_path: Path,
    ensemble_run_dirs: Sequence[Path],
    prior_active_report_paths: Sequence[Path],
    output_path: Path,
    learned_budget: int,
    random_budget: int,
    seed: int,
    ensemble_weighting: str = "uniform",
    exploit_count: int | None = None,
    uncertainty_count: int | None = None,
    scorer_kind: str = "transformer",
    classical_seed: int = 1745,
    classical_tree_count: int = 800,
) -> dict[str, Any]:
    _require_reproducible_git_state()
    config_path = _inside_project(config_path)
    source_report_path = _inside_project(source_report_path)
    dataset_path = _inside_project(dataset_path)
    manifest_path = _inside_project(manifest_path)
    output_path = _inside_project(output_path)
    run_dirs = tuple(_inside_project(path) for path in ensemble_run_dirs)
    prior_paths = tuple(_inside_project(path) for path in prior_active_report_paths)
    before_disk = _disk_guardrail()
    config = load_tier1_config(config_path)
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    if source_report.get("model", {}).get("id") != config.model_id:
        raise ValueError("active source report model does not match config")
    if source_report.get("model", {}).get("revision") != config.model_revision:
        raise ValueError("active source report revision does not match config")

    evaluations = source_report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("active source report has no evaluations")
    prior_reports = [json.loads(path.read_text(encoding="utf-8")) for path in prior_paths]
    ranked_parents = rank_active_parents(
        source_evaluations=tuple(evaluations),
        prior_reports=tuple(prior_reports),
    )
    parents = tuple(Schedule.from_dict(item["schedule"]) for item in ranked_parents)
    if scorer_kind == "transformer":
        if not run_dirs:
            raise ValueError("transformer scorer requires at least one ensemble run")
        scorer = CheckpointEnsemble(
            run_dirs=run_dirs,
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            device="cpu",
            weighting=ensemble_weighting,
        )
        resolved_weighting = ensemble_weighting
        scorer_descriptor: dict[str, object] = {
            "kind": "transformer-checkpoint-ensemble-v1",
            "weighting": resolved_weighting,
            "member_count": len(run_dirs),
        }
    elif scorer_kind == "classical":
        if run_dirs:
            raise ValueError("classical scorer does not accept transformer ensemble runs")
        scorer = ClassicalScheduleEnsemble(
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            seed=classical_seed,
            tree_count=classical_tree_count,
        )
        resolved_weighting = "standardized-uniform"
        scorer_descriptor = scorer.descriptor()
    else:
        raise ValueError(f"unknown active scorer kind: {scorer_kind}")
    existing_fingerprints = {
        str(evaluation["schedule_fingerprint"]) for evaluation in evaluations
    }
    existing_fingerprints.update(
        str(row.get("action", {}).get("schedule_fingerprint") or "")
        for row in scorer.data.rows
    )
    prior_random_fitness: list[float] = []
    for prior_report in prior_reports:
        for evaluation in prior_report.get("evaluations", []):
            existing_fingerprints.add(str(evaluation["schedule_fingerprint"]))
            if evaluation.get("arm") == "matched-random":
                prior_random_fitness.append(float(evaluation["metrics"]["fitness"]))
    selection = select_active_candidates(
        parents=parents,
        scorer=scorer,
        existing_fingerprints=existing_fingerprints,
        learned_budget=learned_budget,
        random_budget=random_budget,
        seed=seed,
        exploit_count=exploit_count,
        uncertainty_count=uncertainty_count,
    )
    role_counts = {
        role: sum(
            item["selection_role"] == role for item in selection["learned"]
        )
        for role in ("exploit", "uncertainty", "novelty")
    }

    tier0_protocol = _tier0_protocol(config)
    data_cache = _prepare_tier0_data_cache(tier0_protocol)
    assets = _prepare_tier0_assets(tier0_protocol, data_cache_path=data_cache)
    reference_audit = ensure_reference_model(
        snapshot_path=assets.snapshot_path,
        model_path=REFERENCE_MODEL,
        threads=config.threads,
    )
    reference_receipt = artifact_receipt(REFERENCE_MODEL, project_root=PROJECT_ROOT)
    reference = source_report.get("reference", {})
    logits = reference.get("fitness_logits_cache", {})
    logits_identity = logits.get("identity", {})
    if logits_identity.get("probe_sha256") != assets.probe_sha256:
        raise ValueError("active probe does not match the source evaluator")
    reference_cache_path = _inside_project(Path(str(logits.get("path") or "")))
    if sha256_file(reference_cache_path) != logits.get("data_sha256"):
        raise ValueError("active reference logits hash mismatch")
    source_fp16 = reference.get("source_fp16", {})
    source_bytes = int(source_fp16.get("bytes", 0))
    reference_tok_per_s = float(
        reference.get("stage1_fp32_target_cpu", {}).get("tok_per_s", 0.0)
    )
    if source_bytes <= 0 or reference_tok_per_s <= 0:
        raise ValueError("active source size or speed reference is invalid")
    weight_nodes = discover_weight_matmuls(
        onnx.load(str(REFERENCE_MODEL), load_external_data=False)
    )
    if len(weight_nodes) != 49:
        raise ValueError("active evaluator expected 49 weight nodes")

    details_by_fingerprint: dict[str, dict[str, Any]] = {}

    def evaluate(item: dict[str, object], arm: str) -> dict[str, object]:
        schedule = item["schedule"]
        if not isinstance(schedule, Schedule):
            raise ValueError("active selection did not contain a typed schedule")
        fingerprint = schedule.fingerprint()
        details = details_by_fingerprint.get(fingerprint)
        if details is None:
            node_specs = schedule_to_node_specs(schedule, weight_nodes)
            details = ensure_tier1_candidate(
                schedule=schedule,
                node_specs=node_specs,
                reference_path=REFERENCE_MODEL,
                reference_receipt=reference_receipt,
            )
            details_by_fingerprint[fingerprint] = details
        kl, tok_per_s = _measure_stage1(
            candidate_path=details["model_path"],
            reference_cache_path=reference_cache_path,
            probe_windows=assets.probe_windows,
            config=config,
            measure_speed=True,
        )
        artifact_bytes = int(details["artifact"]["total_bytes"])
        fitness = (
            config.size_weight * math.log2(source_bytes / artifact_bytes)
            + config.speed_weight * math.log2(tok_per_s / reference_tok_per_s)
            - config.kl_weight * kl
        )
        print(
            f"active arm={arm} role={item['selection_role']} candidate={fingerprint[:12]} "
            f"bytes={artifact_bytes} KL={kl:.9f} short_tok/s={tok_per_s:.3f} F1={fitness:.9f}",
            flush=True,
        )
        return {
            "arm": arm,
            "selection_role": item["selection_role"],
            "parent_fingerprint": item["parent_fingerprint"],
            "predicted_fitness": item["predicted_fitness"],
            "predicted_uncertainty": item["predicted_uncertainty"],
            "schedule_fingerprint": fingerprint,
            "schedule": schedule.canonical_dict(),
            "metrics": {
                "artifact_bytes": artifact_bytes,
                "kl_divergence": kl,
                "tok_per_s": tok_per_s,
                "fitness": fitness,
            },
            "artifact": details["artifact"],
            "artifact_manifest": details["artifact_manifest"],
            "capability_audit": details["capability_audit"],
            "node_specs": details["node_specs"],
        }

    measured: list[dict[str, object]] = []
    for index in range(max(learned_budget, random_budget)):
        if index < learned_budget:
            measured.append(evaluate(selection["learned"][index], "learned"))
        if index < random_budget:
            measured.append(evaluate(selection["random"][index], "matched-random"))

    historical_llm = [
        float(item["metrics"]["fitness"])
        for item in evaluations
        if item.get("arm") == "local-llm"
    ]
    comparison = compare_active_results(
        learned_fitness=tuple(
            float(item["metrics"]["fitness"])
            for item in measured
            if item["arm"] == "learned"
        ),
        matched_random_fitness=tuple(
            float(item["metrics"]["fitness"])
            for item in measured
            if item["arm"] == "matched-random"
        ),
        historical_local_llm_fitness=max(historical_llm),
        prior_active_random_fitness=tuple(prior_random_fitness),
    )
    ensemble_receipts: list[dict[str, object]] = []
    if scorer_kind == "transformer":
        for run_dir, member_weight in zip(run_dirs, scorer.member_weights, strict=True):
            report_path = run_dir / "report.json"
            latest_path = run_dir / "latest.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            ensemble_receipts.append(
                {
                    "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
                    "report": _receipt(report_path),
                    "latest": _receipt(latest_path),
                    "model_tensor_sha256": report["model_tensor_sha256"],
                    "seed": report["config"]["training"]["seed"],
                    "arm": report["arm"],
                    "weight": member_weight,
                }
            )
    else:
        ensemble_receipts = list(scorer_descriptor["members"])
    immutable_payload: dict[str, Any] = {
        "schema_version": 1,
        "milestone": "M6L-learned-active-bootstrap",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": comparison["status"],
        "provenance": {
            "git_commit": _git_commit(),
            "config": _receipt(config_path),
            "source_report": _receipt(source_report_path),
            "dataset": _receipt(dataset_path),
            "dataset_manifest": _receipt(manifest_path),
            "prior_active_reports": [_receipt(path) for path in prior_paths],
            "seed": seed,
        },
        "model": source_report["model"],
        "evaluator_identity": source_report["evaluation_identity"],
        "reference": {
            "artifact": reference_receipt,
            "capability_audit": reference_audit,
            "probe_sha256": assets.probe_sha256,
            "source_fp16": source_fp16,
            "reference_tok_per_s": reference_tok_per_s,
        },
        "scorer": scorer_descriptor,
        "ensemble": ensemble_receipts,
        "selection": {
            "learned_budget": learned_budget,
            "matched_random_budget": random_budget,
            "parent_fingerprints": [item["schedule_fingerprint"] for item in ranked_parents],
            "parent_policy": "rolling-best-source-and-prior-active",
            "policy": "explicit-exploit-uncertainty-remainder-novelty",
            "role_counts": role_counts,
            "ensemble_weighting": resolved_weighting,
            "scorer_kind": scorer_kind,
        },
        "evaluations": measured,
        "comparison": comparison,
        "disk_guardrails": {"before": before_disk, "after": _disk_guardrail()},
    }
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "meta-optimizer-active-immutable",
        immutable_payload,
    )
    report = {
        **immutable_payload,
        "immutable_snapshot": _receipt(immutable_path),
    }
    write_json_atomic(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate learned SQUEEZE proposals")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ensemble-run", type=Path, action="append", default=[])
    parser.add_argument("--prior-active-report", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learned-budget", type=int, default=4)
    parser.add_argument("--random-budget", type=int, default=4)
    parser.add_argument("--exploit-count", type=int)
    parser.add_argument("--uncertainty-count", type=int)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--ensemble-weighting",
        choices=("uniform", "validation-softmax"),
        default="uniform",
    )
    parser.add_argument(
        "--scorer",
        choices=("transformer", "classical"),
        default="transformer",
    )
    parser.add_argument("--classical-seed", type=int, default=1745)
    parser.add_argument("--classical-tree-count", type=int, default=800)
    args = parser.parse_args()
    report = run_active_evaluation(
        config_path=args.config,
        source_report_path=args.source_report,
        dataset_path=args.dataset,
        manifest_path=args.manifest,
        ensemble_run_dirs=args.ensemble_run,
        prior_active_report_paths=args.prior_active_report,
        output_path=args.output,
        learned_budget=args.learned_budget,
        random_budget=args.random_budget,
        seed=args.seed,
        ensemble_weighting=args.ensemble_weighting,
        exploit_count=args.exploit_count,
        uncertainty_count=args.uncertainty_count,
        scorer_kind=args.scorer,
        classical_seed=args.classical_seed,
        classical_tree_count=args.classical_tree_count,
    )
    print(json.dumps({"status": report["status"], "comparison": report["comparison"]}, indent=2))
    return 0 if report["comparison"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
