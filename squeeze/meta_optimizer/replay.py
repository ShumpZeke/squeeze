from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from squeeze.baselines.manifest import write_content_addressed_json
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.eval.tier0 import (
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    write_json_atomic,
)
from squeeze.search.pipeline import PROJECT_ROOT, _disk_guardrail
from squeeze.search.tier1_pipeline import (
    _git_commit,
    _inside_project,
    _measure_stage1,
    _require_reproducible_git_state,
    _tier0_protocol,
    load_tier1_config,
)
from squeeze.verify.meta_optimizer import verify_report


def _finite(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or any(not math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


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
    path = _inside_project(path)
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _received_path(receipt: Mapping[str, object]) -> Path:
    path = _inside_project(Path(str(receipt.get("path") or "")))
    if not path.is_file():
        raise ValueError(f"replay receipt is missing: {path}")
    if path.stat().st_size != int(receipt.get("bytes", -1)):
        raise ValueError(f"replay receipt byte count changed: {path}")
    if sha256_file(path) != receipt.get("sha256"):
        raise ValueError(f"replay receipt hash changed: {path}")
    return path


def _best_evaluation(report: Mapping[str, object], arm: str) -> Mapping[str, object]:
    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("active report has no evaluations")
    matches = [item for item in evaluations if item.get("arm") == arm]
    if not matches:
        raise ValueError(f"active report has no {arm} evaluation")
    return max(matches, key=lambda item: float(item["metrics"]["fitness"]))


def _candidate_model_path(evaluation: Mapping[str, object]) -> Path:
    artifact = evaluation.get("artifact")
    if not isinstance(artifact, Mapping) or not isinstance(artifact.get("files"), list):
        raise ValueError("active evaluation has no artifact files")
    model_receipts = [
        receipt
        for receipt in artifact["files"]
        if str(receipt.get("path") or "").endswith("/model.onnx")
    ]
    if len(model_receipts) != 1:
        raise ValueError("active evaluation must contain exactly one model.onnx receipt")
    return _received_path(model_receipts[0])


def _sample_summary(samples: Sequence[Mapping[str, float]]) -> dict[str, float]:
    fitness = [float(sample["fitness"]) for sample in samples]
    speed = [float(sample["tok_per_s"]) for sample in samples]
    kl = [float(sample["kl_divergence"]) for sample in samples]
    return {
        "median_fitness": float(statistics.median(fitness)),
        "min_fitness": min(fitness),
        "max_fitness": max(fitness),
        "median_tok_per_s": float(statistics.median(speed)),
        "min_tok_per_s": min(speed),
        "max_tok_per_s": max(speed),
        "median_kl_divergence": float(statistics.median(kl)),
    }


def run_replay(
    *,
    active_report_path: Path,
    output_path: Path,
    repeats: int,
) -> dict[str, Any]:
    if repeats < 3 or repeats % 2 == 0:
        raise ValueError("repeats must be an odd integer of at least 3")
    _require_reproducible_git_state()
    active_report_path = _inside_project(active_report_path)
    output_path = _inside_project(output_path)
    before_disk = _disk_guardrail()
    active_verification = verify_report(active_report_path)
    if active_verification.get("evidence_valid") is not True:
        raise ValueError("active report did not pass static verification")
    active_report = json.loads(active_report_path.read_text(encoding="utf-8"))
    provenance = active_report.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("active report provenance is missing")
    config_path = _received_path(provenance["config"])
    source_report_path = _received_path(provenance["source_report"])
    config = load_tier1_config(config_path)
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))

    tier0_protocol = _tier0_protocol(config)
    data_cache = _prepare_tier0_data_cache(tier0_protocol)
    assets = _prepare_tier0_assets(tier0_protocol, data_cache_path=data_cache)
    reference = source_report.get("reference")
    if not isinstance(reference, Mapping):
        raise ValueError("source report reference is missing")
    logits = reference.get("fitness_logits_cache")
    if not isinstance(logits, Mapping):
        raise ValueError("source report fitness cache is missing")
    reference_cache_path = _inside_project(Path(str(logits.get("path") or "")))
    if sha256_file(reference_cache_path) != logits.get("data_sha256"):
        raise ValueError("source report fitness cache hash changed")

    source_bytes = int(active_report["reference"]["source_fp16"]["bytes"])
    reference_tok_per_s = float(active_report["reference"]["reference_tok_per_s"])
    selected = {
        "learned": _best_evaluation(active_report, "learned"),
        "matched-random": _best_evaluation(active_report, "matched-random"),
    }
    candidate_paths = {
        arm: _candidate_model_path(evaluation)
        for arm, evaluation in selected.items()
    }
    samples: dict[str, list[dict[str, float]]] = {
        "learned": [],
        "matched-random": [],
    }

    # Alternate the two arms on every repeat so thermal or background drift is
    # distributed across both candidates instead of favoring measurement order.
    for repeat in range(repeats):
        arms = ("learned", "matched-random") if repeat % 2 == 0 else (
            "matched-random",
            "learned",
        )
        for arm in arms:
            evaluation = selected[arm]
            kl, tok_per_s = _measure_stage1(
                candidate_path=candidate_paths[arm],
                reference_cache_path=reference_cache_path,
                probe_windows=assets.probe_windows,
                config=config,
                measure_speed=True,
            )
            artifact_bytes = int(evaluation["metrics"]["artifact_bytes"])
            fitness = (
                config.size_weight * math.log2(source_bytes / artifact_bytes)
                + config.speed_weight * math.log2(tok_per_s / reference_tok_per_s)
                - config.kl_weight * kl
            )
            sample = {
                "repeat": repeat + 1,
                "artifact_bytes": artifact_bytes,
                "kl_divergence": kl,
                "tok_per_s": tok_per_s,
                "fitness": fitness,
            }
            samples[arm].append(sample)
            print(
                f"replay repeat={repeat + 1}/{repeats} arm={arm} "
                f"candidate={evaluation['schedule_fingerprint'][:12]} "
                f"KL={kl:.9f} short_tok/s={tok_per_s:.3f} F1={fitness:.9f}",
                flush=True,
            )

    comparison = summarize_replay(
        learned_fitness=tuple(sample["fitness"] for sample in samples["learned"]),
        matched_random_fitness=tuple(
            sample["fitness"] for sample in samples["matched-random"]
        ),
    )
    candidates = []
    for arm in ("learned", "matched-random"):
        evaluation = selected[arm]
        candidates.append(
            {
                "arm": arm,
                "schedule_fingerprint": evaluation["schedule_fingerprint"],
                "schedule": evaluation["schedule"],
                "model": _receipt(candidate_paths[arm]),
                "artifact_bytes": int(evaluation["metrics"]["artifact_bytes"]),
                "original_metrics": evaluation["metrics"],
                "samples": samples[arm],
                "summary": _sample_summary(samples[arm]),
            }
        )
    immutable_payload: dict[str, Any] = {
        "schema_version": 1,
        "milestone": "M6L-learned-active-replay",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": comparison["status"],
        "provenance": {
            "git_commit": _git_commit(),
            "active_report": _receipt(active_report_path),
            "config": _receipt(config_path),
            "source_report": _receipt(source_report_path),
        },
        "active_verification": active_verification,
        "evaluator_identity": active_report["evaluator_identity"],
        "protocol": {
            "repeats_per_arm": repeats,
            "measurement_order": "alternating-by-repeat",
            "primary_statistic": "median-fitness",
            "acceptance": "strict-learned-median-greater-than-matched-random-median",
            "source_fp16_bytes": source_bytes,
            "reference_tok_per_s": reference_tok_per_s,
            "size_weight": config.size_weight,
            "speed_weight": config.speed_weight,
            "kl_weight": config.kl_weight,
        },
        "candidates": candidates,
        "comparison": comparison,
        "disk_guardrails": {"before": before_disk, "after": _disk_guardrail()},
    }
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "meta-optimizer-replay-immutable",
        immutable_payload,
    )
    report = {**immutable_payload, "immutable_snapshot": _receipt(immutable_path)}
    write_json_atomic(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay the strongest learned and matched-random schedules"
    )
    parser.add_argument("--active-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    report = run_replay(
        active_report_path=args.active_report,
        output_path=args.output,
        repeats=args.repeats,
    )
    print(json.dumps({"status": report["status"], "comparison": report["comparison"]}, indent=2))
    return 0 if report["comparison"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
