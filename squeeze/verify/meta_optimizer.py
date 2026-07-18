from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
from typing import Mapping, Sequence

from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.genome import Schedule
from squeeze.meta_optimizer.active import compare_active_results
from squeeze.meta_optimizer.proposer import CheckpointEnsemble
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
    run_dirs = []
    for member in ensemble:
        _verify_receipt(member["report"])
        _verify_receipt(member["latest"])
        run_dirs.append(_resolve(str(member["run_dir"])))
    CheckpointEnsemble(
        run_dirs=run_dirs,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
        device="cpu",
    )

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
    for path in prior_paths:
        prior = json.loads(path.read_text(encoding="utf-8"))
        prior_random.extend(
            float(item["metrics"]["fitness"])
            for item in prior.get("evaluations", [])
            if item.get("arm") == "matched-random"
        )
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify learned meta-optimizer evidence")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = verify_report(args.report)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
