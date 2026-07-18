from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes, write_content_addressed_json
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.eval.tier0 import write_json_atomic


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Tier 1 structural {label} must be a mapping")
    return value


def _receipt(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"Tier 1 structural evidence is missing: {resolved}")
    return {
        "path": resolved.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _validate_receipt(value: object, label: str) -> dict[str, Any]:
    receipt = _mapping(value, f"{label} receipt")
    if not isinstance(receipt.get("path"), str) or not receipt["path"]:
        raise ValueError(f"Tier 1 structural {label} path is invalid")
    if not isinstance(receipt.get("bytes"), int) or receipt["bytes"] <= 0:
        raise ValueError(f"Tier 1 structural {label} bytes are invalid")
    if not isinstance(receipt.get("sha256"), str) or _SHA256.fullmatch(receipt["sha256"]) is None:
        raise ValueError(f"Tier 1 structural {label} SHA-256 is invalid")
    return receipt


def validate_tier1_structure_report(report: dict[str, Any]) -> None:
    if report.get("schema_version") != 1:
        raise ValueError("Tier 1 structural report schema is invalid")
    if report.get("milestone") != "M6-tier1-search-mechanics":
        raise ValueError("Tier 1 structural milestone is invalid")
    source = _validate_receipt(report.get("source_report"), "source report")
    checkpoint = _validate_receipt(report.get("checkpoint"), "checkpoint")
    provenance = _mapping(report.get("provenance"), "provenance")
    components = _mapping(
        provenance.get("evaluation_identity_components"),
        "identity components",
    )
    expected_identity = hashlib.sha256(canonical_json_bytes(components)).hexdigest()
    if provenance.get("evaluation_identity") != expected_identity:
        raise ValueError("Tier 1 structural identity does not recompute")
    if components.get("source_report") != source or components.get("checkpoint") != checkpoint:
        raise ValueError("Tier 1 structural receipts are absent from evaluator identity")
    if not isinstance(provenance.get("git_commit"), str) or not provenance["git_commit"]:
        raise ValueError("Tier 1 structural source Git commit is missing")
    for name in ("lockfile_sha256", "probe_sha256"):
        if not isinstance(provenance.get(name), str) or _SHA256.fullmatch(provenance[name]) is None:
            raise ValueError(f"Tier 1 structural {name} is invalid")

    search = _mapping(report.get("search"), "search")
    generation = search.get("generation")
    if not isinstance(generation, int) or generation < 10:
        raise ValueError("Tier 1 structural generation-10 evidence is missing")
    islands = search.get("islands")
    if not isinstance(islands, int) or not 2 <= islands <= 4:
        raise ValueError("Tier 1 structural island count is invalid")
    resume_count = search.get("resume_count")
    if not isinstance(resume_count, int) or resume_count < 1:
        raise ValueError("Tier 1 structural checkpoint-resume proof is missing")
    candidate_count = search.get("candidate_count")
    if not isinstance(candidate_count, int) or candidate_count <= 0:
        raise ValueError("Tier 1 structural candidate count is invalid")
    archive = _mapping(search.get("archive"), "archive")
    cell_count = archive.get("cell_count")
    if not isinstance(cell_count, int) or cell_count < 2:
        raise ValueError("Tier 1 structural MAP-Elites diversity proof is missing")
    arm_stats = _mapping(search.get("arm_stats"), "mutation-arm statistics")
    for arm in ("random", "local-llm"):
        stats = _mapping(arm_stats.get(arm), f"{arm} mutation arm")
        if not isinstance(stats.get("proposals"), int) or stats["proposals"] <= 0:
            raise ValueError(f"Tier 1 structural {arm} mutation arm did not run")
    heldout = search.get("heldout_checks")
    if not isinstance(heldout, list) or not heldout:
        raise ValueError("Tier 1 structural held-out proof is missing")
    if heldout[-1].get("generation") != generation or any(
        item.get("passed") is not True for item in heldout
    ):
        raise ValueError("Tier 1 structural held-out check failed")
    local_llm = _mapping(report.get("local_llm"), "local-LLM accounting")
    if local_llm.get("accepted_changes") != arm_stats["local-llm"]["proposals"]:
        raise ValueError("Tier 1 structural local-LLM accounting is inconsistent")
    if local_llm.get("api_calls", 0) < local_llm["accepted_changes"]:
        raise ValueError("Tier 1 structural local-LLM API accounting is inconsistent")
    if "immutable_snapshot" in report:
        _validate_receipt(report["immutable_snapshot"], "immutable snapshot")


def _project_path(receipt: dict[str, Any]) -> Path:
    path = (PROJECT_ROOT / receipt["path"]).resolve()
    path.relative_to(PROJECT_ROOT)
    return path


def verify_tier1_structure_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.resolve().read_text(encoding="utf-8"))
    validate_tier1_structure_report(report)
    for label in ("source_report", "checkpoint", "immutable_snapshot"):
        receipt = report[label]
        artifact = _project_path(receipt)
        if artifact.stat().st_size != receipt["bytes"] or sha256_file(artifact) != receipt["sha256"]:
            raise ValueError(f"Tier 1 structural {label} receipt changed")
    immutable_path = _project_path(report["immutable_snapshot"])
    immutable = json.loads(immutable_path.read_text(encoding="utf-8"))
    expected = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if canonical_json_bytes(immutable) != canonical_json_bytes(expected):
        raise ValueError("Tier 1 structural immutable snapshot changed")
    return report


def build_tier1_structure_report(*, source_path: Path, output_path: Path) -> dict[str, Any]:
    source_path = source_path.resolve()
    output_path = output_path.resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("milestone") != "M6-tier1-whole-model-search":
        raise ValueError("Tier 1 structural source report milestone is invalid")
    source_search = _mapping(source.get("search"), "source search")
    source_provenance = _mapping(source.get("provenance"), "source provenance")
    checkpoint_path = (PROJECT_ROOT / source_search["checkpoint"]["path"]).resolve()
    source_receipt = _receipt(source_path)
    checkpoint_receipt = _receipt(checkpoint_path)
    proposal_stats = _mapping(source.get("local_llm", {}).get("proposal_stats"), "source local-LLM stats")
    identity_components = {
        "source_report": source_receipt,
        "checkpoint": checkpoint_receipt,
        "config_snapshot": source_provenance["config_snapshot"],
        "lockfile_sha256": source_provenance["lockfile_sha256"],
        "probe_sha256": source_provenance["probe_sha256"],
        "seed": source_provenance["seed"],
    }
    payload = {
        "schema_version": 1,
        "milestone": "M6-tier1-search-mechanics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_report": source_receipt,
        "checkpoint": checkpoint_receipt,
        "provenance": {
            "git_commit": source_provenance["git_commit"],
            "lockfile_sha256": source_provenance["lockfile_sha256"],
            "probe_sha256": source_provenance["probe_sha256"],
            "seed": source_provenance["seed"],
            "evaluation_identity_components": identity_components,
            "evaluation_identity": hashlib.sha256(
                canonical_json_bytes(identity_components)
            ).hexdigest(),
        },
        "search": {
            "generation": source_search["generation"],
            "islands": source_search["islands"],
            "resume_count": source_search["resume_count"],
            "candidate_count": source_search["candidate_count"],
            "archive": {"cell_count": len(source_search["archive"]["cells"])},
            "arm_stats": source_search["arm_stats"],
            "heldout_checks": source_search["heldout_checks"],
        },
        "local_llm": {
            "model": source.get("local_llm", {}).get("model"),
            "api_calls": proposal_stats["api_calls"],
            "accepted_changes": proposal_stats["accepted_changes"],
        },
    }
    validate_tier1_structure_report(payload)
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "tier1-structure-immutable",
        payload,
    )
    report = {**payload, "immutable_snapshot": _receipt(immutable_path)}
    validate_tier1_structure_report(report)
    write_json_atomic(output_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract verified Tier 1 search mechanics")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_tier1_structure_report(
        source_path=args.source,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
