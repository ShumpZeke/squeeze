from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import Mapping, Sequence

from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.genome import Schedule
from squeeze.meta_optimizer.active import (
    compare_active_results,
    rank_active_parents,
    summarize_replay,
)
from squeeze.meta_optimizer.proposer import (
    CheckpointEnsemble,
    ClassicalScheduleEnsemble,
    schedule_action_tokens,
)
from squeeze.search.pipeline import PROJECT_ROOT
from squeeze.search.tier1_pipeline import load_tier1_config


def _close(left: float, right: float, *, tolerance: float = 1e-9) -> bool:
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def validate_active_metrics(
    report: Mapping[str, object],
    *,
    config: object,
    historical_local_llm_fitness: float,
    prior_active_random_fitness: Sequence[float],
) -> dict[str, object]:
    selection = report.get("selection")
    reference = report.get("reference")
    evaluations = report.get("evaluations")
    if not isinstance(selection, Mapping) or not isinstance(reference, Mapping):
        raise ValueError("active report is missing selection or reference")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("active report has no evaluations")
    source_fp16 = reference.get("source_fp16")
    if not isinstance(source_fp16, Mapping):
        raise ValueError("active report has no source size")
    source_bytes = int(source_fp16.get("bytes", 0))
    reference_speed = float(reference.get("reference_tok_per_s", 0.0))
    if source_bytes <= 0 or reference_speed <= 0:
        raise ValueError("active report source size or speed is invalid")

    fingerprints: set[str] = set()
    learned: list[float] = []
    random: list[float] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, Mapping):
            raise ValueError("active evaluation is not an object")
        schedule_payload = evaluation.get("schedule")
        metrics = evaluation.get("metrics")
        if not isinstance(schedule_payload, dict) or not isinstance(metrics, Mapping):
            raise ValueError("active evaluation is missing schedule or metrics")
        schedule = Schedule.from_dict(schedule_payload)
        fingerprint = schedule.fingerprint()
        if fingerprint != evaluation.get("schedule_fingerprint"):
            raise ValueError("active schedule fingerprint mismatch")
        if fingerprint in fingerprints:
            raise ValueError("active schedule fingerprint is duplicated")
        fingerprints.add(fingerprint)
        values = {
            name: float(metrics.get(name, math.nan))
            for name in ("artifact_bytes", "kl_divergence", "tok_per_s", "fitness")
        }
        if any(not math.isfinite(value) for value in values.values()):
            raise ValueError("active metric is non-finite")
        if values["artifact_bytes"] <= 0 or values["kl_divergence"] < 0 or values["tok_per_s"] <= 0:
            raise ValueError("active metric is outside its domain")
        expected = (
            float(config.size_weight)
            * math.log2(source_bytes / values["artifact_bytes"])
            + float(config.speed_weight)
            * math.log2(values["tok_per_s"] / reference_speed)
            - float(config.kl_weight) * values["kl_divergence"]
        )
        if not _close(values["fitness"], expected):
            raise ValueError("active fitness does not recompute")
        arm = evaluation.get("arm")
        if arm == "learned":
            learned.append(values["fitness"])
        elif arm == "matched-random":
            random.append(values["fitness"])
        else:
            raise ValueError(f"active evaluation has unknown arm: {arm}")
    if len(learned) != int(selection.get("learned_budget", -1)):
        raise ValueError("active learned budget does not match evaluations")
    if len(random) != int(selection.get("matched_random_budget", -1)):
        raise ValueError("active random budget does not match evaluations")
    recorded_role_counts = selection.get("role_counts")
    if recorded_role_counts is not None:
        if not isinstance(recorded_role_counts, Mapping):
            raise ValueError("active role counts are invalid")
        roles = ("exploit", "uncertainty", "novelty")
        if set(recorded_role_counts) != set(roles):
            raise ValueError("active role counts have invalid fields")
        computed_role_counts = {
            role: sum(
                evaluation.get("arm") == "learned"
                and evaluation.get("selection_role") == role
                for evaluation in evaluations
            )
            for role in roles
        }
        if any(
            int(recorded_role_counts[role]) != computed_role_counts[role]
            for role in roles
        ):
            raise ValueError("active role counts do not match evaluations")
        if any(
            evaluation.get("arm") == "matched-random"
            and evaluation.get("selection_role") != "matched-random"
            for evaluation in evaluations
        ):
            raise ValueError("active random selection role is invalid")

    computed = compare_active_results(
        learned_fitness=learned,
        matched_random_fitness=random,
        historical_local_llm_fitness=historical_local_llm_fitness,
        prior_active_random_fitness=prior_active_random_fitness,
    )
    recorded = report.get("comparison")
    if not isinstance(recorded, Mapping):
        raise ValueError("active comparison is missing")
    if set(recorded) != set(computed):
        raise ValueError("active comparison fields differ from the verifier contract")
    for name, expected in computed.items():
        actual = recorded[name]
        if isinstance(expected, float):
            if actual is None or not _close(float(actual), expected):
                raise ValueError(f"active comparison field does not recompute: {name}")
        elif actual != expected:
            raise ValueError(f"active comparison field does not recompute: {name}")
    if report.get("status") != computed["status"]:
        raise ValueError("active status does not match comparison")
    return computed


def validate_scorer_predictions(
    report: Mapping[str, object], scorer: object
) -> None:
    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("active report has no scorer evaluations")
    schedules: list[tuple[str, ...]] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, Mapping):
            raise ValueError("active scorer evaluation is invalid")
        schedule_payload = evaluation.get("schedule")
        if not isinstance(schedule_payload, dict):
            raise ValueError("active scorer evaluation has no schedule")
        schedules.append(schedule_action_tokens(Schedule.from_dict(schedule_payload)))
    scores = scorer.score_many(tuple(schedules))
    if len(scores) != len(evaluations):
        raise ValueError("active scorer returned the wrong number of predictions")
    for evaluation, (predicted, uncertainty) in zip(evaluations, scores, strict=True):
        if not _close(
            float(evaluation.get("predicted_fitness", math.nan)),
            predicted,
            tolerance=1e-6,
        ):
            raise ValueError("active predicted fitness does not recompute")
        if not _close(
            float(evaluation.get("predicted_uncertainty", math.nan)),
            uncertainty,
            tolerance=1e-6,
        ):
            raise ValueError("active predicted uncertainty does not recompute")


def validate_replay_metrics(report: Mapping[str, object]) -> dict[str, object]:
    protocol = report.get("protocol")
    candidates = report.get("candidates")
    if not isinstance(protocol, Mapping) or not isinstance(candidates, list):
        raise ValueError("replay report is missing protocol or candidates")
    repeats = int(protocol.get("repeats_per_arm", 0))
    if repeats < 3 or repeats % 2 == 0:
        raise ValueError("replay repeats must be an odd integer of at least 3")
    source_bytes = int(protocol.get("source_fp16_bytes", 0))
    reference_speed = float(protocol.get("reference_tok_per_s", 0.0))
    weights = {
        "size": float(protocol.get("size_weight", math.nan)),
        "speed": float(protocol.get("speed_weight", math.nan)),
        "kl": float(protocol.get("kl_weight", math.nan)),
    }
    if source_bytes <= 0 or reference_speed <= 0 or any(
        not math.isfinite(value) for value in weights.values()
    ):
        raise ValueError("replay protocol values are invalid")

    by_arm: dict[str, list[float]] = {}
    expected_arms = {"learned", "matched-random"}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("replay candidate is not an object")
        arm = str(candidate.get("arm") or "")
        if arm not in expected_arms or arm in by_arm:
            raise ValueError("replay candidates must contain one candidate per arm")
        artifact_bytes = int(candidate.get("artifact_bytes", 0))
        samples = candidate.get("samples")
        summary = candidate.get("summary")
        if artifact_bytes <= 0 or not isinstance(samples, list) or not isinstance(summary, Mapping):
            raise ValueError("replay candidate fields are invalid")
        if len(samples) != repeats:
            raise ValueError("replay sample count does not match protocol")

        fitness_values: list[float] = []
        speed_values: list[float] = []
        kl_values: list[float] = []
        seen_repeats: set[int] = set()
        for sample in samples:
            if not isinstance(sample, Mapping):
                raise ValueError("replay sample is not an object")
            repeat = int(sample.get("repeat", 0))
            values = {
                name: float(sample.get(name, math.nan))
                for name in (
                    "artifact_bytes",
                    "kl_divergence",
                    "tok_per_s",
                    "fitness",
                )
            }
            if repeat < 1 or repeat > repeats or repeat in seen_repeats:
                raise ValueError("replay sample repeat index is invalid")
            seen_repeats.add(repeat)
            if any(not math.isfinite(value) for value in values.values()):
                raise ValueError("replay sample contains a non-finite metric")
            if (
                int(values["artifact_bytes"]) != artifact_bytes
                or values["kl_divergence"] < 0
                or values["tok_per_s"] <= 0
            ):
                raise ValueError("replay sample is outside its metric domain")
            expected_fitness = (
                weights["size"] * math.log2(source_bytes / artifact_bytes)
                + weights["speed"] * math.log2(values["tok_per_s"] / reference_speed)
                - weights["kl"] * values["kl_divergence"]
            )
            if not _close(values["fitness"], expected_fitness):
                raise ValueError("replay sample fitness does not recompute")
            fitness_values.append(values["fitness"])
            speed_values.append(values["tok_per_s"])
            kl_values.append(values["kl_divergence"])

        expected_summary = {
            "median_fitness": float(statistics.median(fitness_values)),
            "min_fitness": min(fitness_values),
            "max_fitness": max(fitness_values),
            "median_tok_per_s": float(statistics.median(speed_values)),
            "min_tok_per_s": min(speed_values),
            "max_tok_per_s": max(speed_values),
            "median_kl_divergence": float(statistics.median(kl_values)),
        }
        if set(summary) != set(expected_summary):
            raise ValueError("replay summary fields differ from verifier contract")
        for name, expected in expected_summary.items():
            if not _close(float(summary[name]), expected):
                raise ValueError(f"replay summary does not recompute: {name}")
        by_arm[arm] = fitness_values

    if set(by_arm) != expected_arms:
        raise ValueError("replay report does not contain both comparison arms")
    computed = summarize_replay(
        learned_fitness=by_arm["learned"],
        matched_random_fitness=by_arm["matched-random"],
    )
    recorded = report.get("comparison")
    if not isinstance(recorded, Mapping) or set(recorded) != set(computed):
        raise ValueError("replay comparison fields differ from verifier contract")
    for name, expected in computed.items():
        actual = recorded[name]
        if isinstance(expected, float):
            if not _close(float(actual), expected):
                raise ValueError(f"replay comparison does not recompute: {name}")
        elif actual != expected:
            raise ValueError(f"replay comparison does not recompute: {name}")
    if report.get("status") != computed["status"]:
        raise ValueError("replay status does not match comparison")
    return computed


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    resolved = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    root = PROJECT_ROOT.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"receipt escapes project: {resolved}")
    return resolved


def _verify_receipt(receipt: Mapping[str, object]) -> Path:
    if not isinstance(receipt, Mapping):
        raise ValueError("invalid receipt")
    path = _resolve(str(receipt.get("path") or ""))
    if not path.is_file():
        raise ValueError(f"receipt file is missing: {path}")
    if "bytes" in receipt and path.stat().st_size != int(receipt["bytes"]):
        raise ValueError(f"receipt byte count mismatch: {path}")
    if sha256_file(path) != receipt.get("sha256"):
        raise ValueError(f"receipt hash mismatch: {path}")
    return path


def verify_report(report_path: Path) -> dict[str, object]:
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("active report schema_version must be 1")
    provenance = report.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("active report provenance is missing")
    config_path = _verify_receipt(provenance["config"])
    source_report_path = _verify_receipt(provenance["source_report"])
    dataset_path = _verify_receipt(provenance["dataset"])
    manifest_path = _verify_receipt(provenance["dataset_manifest"])
    prior_paths = [
        _verify_receipt(receipt) for receipt in provenance.get("prior_active_reports", [])
    ]
    commit = str(provenance.get("git_commit") or "")
    commit_check = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
    )
    if commit_check.returncode:
        raise ValueError("active provenance commit does not exist")

    immutable_path = _verify_receipt(report["immutable_snapshot"])
    immutable = json.loads(immutable_path.read_text(encoding="utf-8"))
    mutable_payload = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if immutable != mutable_payload:
        raise ValueError("active immutable snapshot differs from report payload")

    for evaluation in report.get("evaluations", []):
        artifact = evaluation.get("artifact")
        if not isinstance(artifact, Mapping) or not isinstance(artifact.get("files"), list):
            raise ValueError("active artifact receipt is invalid")
        total = 0
        for file_receipt in artifact["files"]:
            path = _verify_receipt(file_receipt)
            total += path.stat().st_size
        if total != int(artifact.get("total_bytes", -1)):
            raise ValueError("active artifact total does not recompute")
        _verify_receipt(evaluation["artifact_manifest"])
        capability = evaluation.get("capability_audit")
        if not isinstance(capability, Mapping) or capability.get("accepted") is not True:
            raise ValueError("active capability audit is not accepted")

    ensemble = report.get("ensemble")
    if not isinstance(ensemble, list) or not ensemble:
        raise ValueError("active ensemble is missing")
    selection = report.get("selection")
    scorer_kind = (
        str(selection.get("scorer_kind", "transformer"))
        if isinstance(selection, Mapping)
        else "transformer"
    )
    scorer_receipt = report.get("scorer")
    if scorer_kind == "classical":
        if not isinstance(scorer_receipt, Mapping):
            raise ValueError("classical scorer descriptor is missing")
        scorer = ClassicalScheduleEnsemble(
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            seed=int(scorer_receipt.get("seed", -1)),
            tree_count=int(scorer_receipt.get("tree_count", -1)),
        )
        recomputed_descriptor = scorer.descriptor()
        if scorer_receipt != recomputed_descriptor:
            raise ValueError("classical scorer descriptor does not recompute")
        if ensemble != recomputed_descriptor["members"]:
            raise ValueError("classical ensemble members do not recompute")
        if selection.get("ensemble_weighting") != "standardized-uniform":
            raise ValueError("classical ensemble weighting is invalid")
    elif scorer_kind == "transformer":
        run_dirs = []
        for member in ensemble:
            _verify_receipt(member["report"])
            _verify_receipt(member["latest"])
            run_dirs.append(_resolve(str(member["run_dir"])))
        weighting = (
            str(selection.get("ensemble_weighting", "uniform"))
            if isinstance(selection, Mapping)
            else "uniform"
        )
        scorer = CheckpointEnsemble(
            run_dirs=run_dirs,
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            device="cpu",
            weighting=weighting,
        )
        for index, member in enumerate(ensemble):
            recorded_weight = member.get("weight")
            if recorded_weight is None:
                if weighting != "uniform":
                    raise ValueError("weighted ensemble member has no recorded weight")
                continue
            if not _close(float(recorded_weight), scorer.member_weights[index]):
                raise ValueError("ensemble member weight does not recompute")
        if isinstance(scorer_receipt, Mapping):
            if scorer_receipt.get("kind") != "transformer-checkpoint-ensemble-v1":
                raise ValueError("transformer scorer descriptor is invalid")
            if int(scorer_receipt.get("member_count", -1)) != len(ensemble):
                raise ValueError("transformer scorer member count does not recompute")
    else:
        raise ValueError(f"active scorer kind is invalid: {scorer_kind}")
    validate_scorer_predictions(report, scorer)

    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    if report.get("evaluator_identity") != source_report.get("evaluation_identity"):
        raise ValueError("active evaluator identity differs from source report")
    historical_llm = [
        float(item["metrics"]["fitness"])
        for item in source_report.get("evaluations", [])
        if item.get("arm") == "local-llm"
    ]
    if not historical_llm:
        raise ValueError("source report has no local-LLM baseline")
    prior_random = []
    prior_reports = []
    for path in prior_paths:
        prior = json.loads(path.read_text(encoding="utf-8"))
        prior_reports.append(prior)
        prior_random.extend(
            float(item["metrics"]["fitness"])
            for item in prior.get("evaluations", [])
            if item.get("arm") == "matched-random"
        )
    if isinstance(selection, Mapping) and selection.get("parent_policy") == (
        "rolling-best-source-and-prior-active"
    ):
        ranked_parents = rank_active_parents(
            source_evaluations=tuple(source_report.get("evaluations", [])),
            prior_reports=tuple(prior_reports),
        )
        expected_parents = [item["schedule_fingerprint"] for item in ranked_parents]
        if selection.get("parent_fingerprints") != expected_parents:
            raise ValueError("active rolling parents do not recompute")
    config = load_tier1_config(config_path)
    comparison = validate_active_metrics(
        report,
        config=config,
        historical_local_llm_fitness=max(historical_llm),
        prior_active_random_fitness=tuple(prior_random),
    )
    return {
        "evidence_valid": True,
        "accepted": comparison["accepted"],
        "status": comparison["status"],
        "report_sha256": sha256_file(report_path),
        "immutable_sha256": sha256_file(immutable_path),
        "evaluations_verified": len(report["evaluations"]),
        "ensemble_members_verified": len(ensemble),
        "comparison": comparison,
    }


def verify_replay_report(report_path: Path) -> dict[str, object]:
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("replay report schema_version must be 1")
    if report.get("milestone") != "M6L-learned-active-replay":
        raise ValueError("replay report milestone is invalid")
    provenance = report.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("replay provenance is missing")
    active_path = _verify_receipt(provenance["active_report"])
    _verify_receipt(provenance["config"])
    _verify_receipt(provenance["source_report"])
    commit = str(provenance.get("git_commit") or "")
    commit_check = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
    )
    if commit_check.returncode:
        raise ValueError("replay provenance commit does not exist")

    immutable_path = _verify_receipt(report["immutable_snapshot"])
    immutable = json.loads(immutable_path.read_text(encoding="utf-8"))
    mutable_payload = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if immutable != mutable_payload:
        raise ValueError("replay immutable snapshot differs from report payload")

    active_verification = verify_report(active_path)
    if report.get("active_verification") != active_verification:
        raise ValueError("replay active verification receipt does not recompute")
    active_report = json.loads(active_path.read_text(encoding="utf-8"))
    if report.get("evaluator_identity") != active_report.get("evaluator_identity"):
        raise ValueError("replay evaluator identity differs from active report")
    for candidate in report.get("candidates", []):
        _verify_receipt(candidate["model"])
    comparison = validate_replay_metrics(report)
    sample_count = sum(len(candidate["samples"]) for candidate in report["candidates"])
    return {
        "evidence_valid": True,
        "accepted": comparison["accepted"],
        "status": comparison["status"],
        "report_sha256": sha256_file(report_path),
        "immutable_sha256": sha256_file(immutable_path),
        "candidates_verified": len(report["candidates"]),
        "samples_verified": sample_count,
        "comparison": comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify learned meta-optimizer evidence")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.report.read_text(encoding="utf-8"))
    result = (
        verify_replay_report(args.report)
        if payload.get("milestone") == "M6L-learned-active-replay"
        else verify_report(args.report)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
