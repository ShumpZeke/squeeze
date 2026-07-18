from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
OUTCOME_FIELDS = (
    "artifact_bytes",
    "kl_divergence",
    "tok_per_s",
    "fitness",
    "perplexity_degradation_percent",
)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _finite_number(value: object, *, field: str) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number or null")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite")
    return value


@dataclass(frozen=True)
class TrajectoryRecord:
    example_id: str
    schedule_fingerprint: str
    split_group_id: str
    source: Mapping[str, object]
    target: Mapping[str, object]
    lineage: Mapping[str, object]
    action: Mapping[str, object]
    action_tokens: tuple[str, ...]
    outcomes: Mapping[str, int | float | bool | None | list[str]]
    label_mask: Mapping[str, bool]

    def to_dict(self, *, split: str) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "example_id": self.example_id,
            "split_group_id": self.split_group_id,
            "split": split,
            "source": dict(self.source),
            "target": dict(self.target),
            "lineage": dict(self.lineage),
            "action": dict(self.action),
            "action_tokens": list(self.action_tokens),
            "outcome": dict(self.outcomes),
            "label_mask": dict(self.label_mask),
        }


def _lineage_roots(evaluations: Sequence[Mapping[str, object]]) -> dict[str, str]:
    parents: dict[str, str | None] = {}
    for evaluation in evaluations:
        fingerprint = str(evaluation.get("schedule_fingerprint") or "")
        if not fingerprint:
            raise ValueError("evaluation is missing schedule_fingerprint")
        parent = evaluation.get("parent_fingerprint")
        parents[fingerprint] = str(parent) if parent else None

    roots: dict[str, str] = {}
    for fingerprint in parents:
        current = fingerprint
        visited: set[str] = set()
        while parents.get(current) in parents:
            if current in visited:
                raise ValueError(f"lineage cycle at {fingerprint}")
            visited.add(current)
            parent = parents[current]
            if parent is None:
                break
            current = parent
        roots[fingerprint] = current
    return roots


def _action_tokens(evaluation: Mapping[str, object]) -> tuple[str, ...]:
    node_specs = evaluation.get("node_specs")
    if not isinstance(node_specs, Mapping) or not node_specs:
        raise ValueError("evaluation is missing node_specs")
    tokens = tuple(str(node_specs[path]) for path in sorted(node_specs, key=str))
    if any(not token for token in tokens):
        raise ValueError("node_specs contains an empty action")
    return tokens


def extract_onnx_trajectories(report_path: Path) -> tuple[TrajectoryRecord, ...]:
    """Extract one coherent ONNX evaluator domain without inventing labels."""

    report_path = Path(report_path)
    raw = report_path.read_bytes()
    try:
        report = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid report JSON: {report_path}") from exc
    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("report must contain a non-empty evaluations list")
    if not all(isinstance(item, Mapping) for item in evaluations):
        raise ValueError("every evaluation must be an object")

    source_sha256 = _sha256_bytes(raw)
    evaluation_identity = str(report.get("evaluation_identity") or "")
    if not evaluation_identity:
        raise ValueError("report is missing evaluation_identity")
    roots = _lineage_roots(evaluations)
    model = report.get("model") if isinstance(report.get("model"), Mapping) else {}
    provenance = (
        report.get("provenance")
        if isinstance(report.get("provenance"), Mapping)
        else {}
    )
    dataset = report.get("dataset") if isinstance(report.get("dataset"), Mapping) else {}

    records: list[TrajectoryRecord] = []
    seen: dict[tuple[str, str], str] = {}
    for index, evaluation in enumerate(evaluations):
        fingerprint = str(evaluation["schedule_fingerprint"])
        schedule = evaluation.get("schedule")
        if not isinstance(schedule, Mapping):
            raise ValueError(f"evaluation {fingerprint} is missing a schedule")
        metrics = evaluation.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ValueError(f"evaluation {fingerprint} is missing metrics")

        outcomes: dict[str, int | float | bool | None | list[str]] = {}
        label_mask: dict[str, bool] = {}
        for field in OUTCOME_FIELDS:
            value = _finite_number(metrics.get(field), field=field)
            outcomes[field] = value
            label_mask[field] = value is not None
        capability = evaluation.get("capability_audit")
        capability_accepted = bool(
            isinstance(capability, Mapping) and capability.get("accepted") is True
        )
        outcomes["hard_rejected"] = not capability_accepted
        outcomes["rejection_reasons"] = [] if capability_accepted else ["capability-rejected"]

        tokens = _action_tokens(evaluation)
        root = roots[fingerprint]
        parent = evaluation.get("parent_fingerprint")
        arm = str(evaluation.get("arm") or "unknown")
        action = {
            "family": "onnx-node-mixed-precision",
            "schedule_fingerprint": fingerprint,
            "operations": schedule.get("blocks", []),
            "raw_schedule": dict(schedule),
        }
        target = {
            "model_id": str(model.get("id") or schedule.get("model_id") or ""),
            "model_revision": str(
                model.get("revision") or schedule.get("model_revision") or ""
            ),
            "target_runtime": str(schedule.get("target_runtime") or "onnxruntime-cpu"),
            "evaluation_identity": evaluation_identity,
            "probe_sha256": str(dataset.get("probe_sha256") or ""),
        }
        lineage = {
            "arm": arm,
            "parent_fingerprint": str(parent) if parent else None,
            "root_fingerprint": root,
        }
        observation_identity = {
            "evaluation_identity": evaluation_identity,
            "schedule_fingerprint": fingerprint,
            "action_tokens": tokens,
            "outcomes": outcomes,
            "label_mask": label_mask,
        }
        payload_hash = _sha256_json(observation_identity)
        duplicate_key = (evaluation_identity, fingerprint)
        previous = seen.get(duplicate_key)
        if previous is not None:
            if previous != payload_hash:
                raise ValueError(
                    f"conflicting duplicate for schedule {fingerprint} and evaluator "
                    f"{evaluation_identity}"
                )
            continue
        seen[duplicate_key] = payload_hash
        example_id = payload_hash
        split_group_id = _sha256_json(
            {
                "kind": "lineage-root",
                "evaluation_identity": evaluation_identity,
                "model_revision": target["model_revision"],
                "root_fingerprint": root,
            }
        )
        records.append(
            TrajectoryRecord(
                example_id=example_id,
                schedule_fingerprint=fingerprint,
                split_group_id=split_group_id,
                source={
                    "path": report_path.as_posix(),
                    "sha256": source_sha256,
                    "json_pointer": f"/evaluations/{index}",
                    "source_commit": str(provenance.get("source_commit") or ""),
                    "verification": "static-only",
                    "fidelity": "search-probe",
                },
                target=target,
                lineage=lineage,
                action=action,
                action_tokens=tokens,
                outcomes=outcomes,
                label_mask=label_mask,
            )
        )
    return tuple(records)


def _split_targets(record_count: int) -> dict[str, int]:
    if record_count < 3:
        raise ValueError("at least three records are required for train/validation/test")
    train = max(1, int(record_count * 0.70))
    validation = max(1, round(record_count * 0.15))
    test = record_count - train - validation
    if test < 1:
        train -= 1 - test
        test = 1
    return {"train": train, "validation": validation, "test": test}


def assign_lineage_splits(
    records: Sequence[TrajectoryRecord], *, seed: int
) -> dict[str, str]:
    """Assign whole lineage groups while minimizing distance to a 70/15/15 split."""

    if not records:
        raise ValueError("cannot split an empty dataset")
    by_group: dict[str, list[TrajectoryRecord]] = {}
    for record in records:
        by_group.setdefault(record.split_group_id, []).append(record)
    if len(by_group) < 3:
        raise ValueError("at least three lineage groups are required")

    def group_order(item: tuple[str, list[TrajectoryRecord]]) -> tuple[int, str]:
        group_id, members = item
        tie = _sha256_json({"seed": seed, "group": group_id})
        return (-len(members), tie)

    groups = sorted(by_group.items(), key=group_order)
    targets = _split_targets(len(records))
    split_names = ("train", "validation", "test")

    # DP states track train/validation counts; test is implied. Keeping one
    # assignment per state makes the result deterministic and inexpensive.
    states: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
    consumed = 0
    for _, members in groups:
        size = len(members)
        next_states: dict[tuple[int, int], tuple[str, ...]] = {}
        for (train_count, validation_count), assignment in states.items():
            for split in split_names:
                new_train = train_count + (size if split == "train" else 0)
                new_validation = validation_count + (
                    size if split == "validation" else 0
                )
                new_test = consumed + size - new_train - new_validation
                if new_train > targets["train"] or new_validation > targets["validation"]:
                    continue
                if new_test > targets["test"]:
                    continue
                key = (new_train, new_validation)
                candidate = assignment + (split,)
                current = next_states.get(key)
                if current is None or candidate < current:
                    next_states[key] = candidate
        consumed += size
        if next_states:
            states = next_states
            continue

        # Exact capacities may be impossible for indivisible groups. Retain all
        # states without caps and select the closest final allocation below.
        states = {(0, 0): ()}
        consumed = 0
        for _, fallback_members in groups:
            fallback_size = len(fallback_members)
            expanded: dict[tuple[int, int], tuple[str, ...]] = {}
            for (train_count, validation_count), assignment in states.items():
                for split in split_names:
                    key = (
                        train_count + (fallback_size if split == "train" else 0),
                        validation_count
                        + (fallback_size if split == "validation" else 0),
                    )
                    candidate = assignment + (split,)
                    current = expanded.get(key)
                    if current is None or candidate < current:
                        expanded[key] = candidate
            states = expanded
            consumed += fallback_size
        break

    def state_score(item: tuple[tuple[int, int], tuple[str, ...]]) -> tuple[object, ...]:
        (train_count, validation_count), assignment = item
        test_count = len(records) - train_count - validation_count
        counts = (train_count, validation_count, test_count)
        empty_penalty = sum(count == 0 for count in counts)
        distance = sum(
            abs(count - targets[name]) for count, name in zip(counts, split_names)
        )
        return (empty_penalty, distance, assignment)

    (_, _), chosen = min(states.items(), key=state_score)
    result: dict[str, str] = {}
    for (group_id, members), split in zip(groups, chosen):
        for record in members:
            result[record.example_id] = split
    return result


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_dataset(
    *,
    source_report: Path,
    output_path: Path,
    manifest_path: Path,
    split_seed: int,
) -> dict[str, object]:
    records = extract_onnx_trajectories(source_report)
    splits = assign_lineage_splits(records, seed=split_seed)
    ordered = sorted(records, key=lambda record: record.example_id)
    lines = [
        _canonical_json(record.to_dict(split=splits[record.example_id]))
        for record in ordered
    ]
    dataset_payload = ("\n".join(lines) + "\n").encode("utf-8")
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    _atomic_write(output_path, dataset_payload)

    split_counts = {name: 0 for name in ("train", "validation", "test")}
    for split in splits.values():
        split_counts[split] += 1
    source_bytes = Path(source_report).read_bytes()
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "records": len(records),
        "split_seed": split_seed,
        "split_strategy": "parent-lineage-root-size-balanced-70-15-15",
        "split_counts": split_counts,
        "source": {
            "path": Path(source_report).as_posix(),
            "sha256": _sha256_bytes(source_bytes),
        },
        "dataset_path": output_path.as_posix(),
        "dataset_sha256": _sha256_bytes(dataset_payload),
    }
    manifest_payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    _atomic_write(manifest_path, manifest_payload)
    return manifest


def append_active_observations(
    *,
    base_dataset_path: Path,
    base_manifest_path: Path,
    active_report_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    """Append real active measurements without moving their lineage split."""

    base_payload = Path(base_dataset_path).read_bytes()
    base_sha256 = _sha256_bytes(base_payload)
    base_manifest = json.loads(Path(base_manifest_path).read_text(encoding="utf-8"))
    if base_manifest.get("dataset_sha256") != base_sha256:
        raise ValueError("base dataset hash does not match its manifest")
    rows = [
        json.loads(line)
        for line in base_payload.decode("utf-8").splitlines()
        if line.strip()
    ]
    if int(base_manifest.get("records", -1)) != len(rows):
        raise ValueError("base dataset record count does not match its manifest")
    by_fingerprint: dict[str, dict[str, object]] = {}
    for row in rows:
        fingerprint = str(row.get("action", {}).get("schedule_fingerprint") or "")
        if not fingerprint or fingerprint in by_fingerprint:
            raise ValueError("base dataset has a missing or duplicate schedule fingerprint")
        by_fingerprint[fingerprint] = row

    active_payload = Path(active_report_path).read_bytes()
    active_sha256 = _sha256_bytes(active_payload)
    active_report = json.loads(active_payload)
    evaluations = active_report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("active report must contain evaluations")
    evaluation_identity = str(active_report.get("evaluator_identity") or "")
    if not evaluation_identity:
        raise ValueError("active report is missing evaluator_identity")
    added: list[dict[str, object]] = []
    for index, evaluation in enumerate(evaluations):
        if not isinstance(evaluation, Mapping):
            raise ValueError("active evaluation must be an object")
        fingerprint = str(evaluation.get("schedule_fingerprint") or "")
        parent_fingerprint = str(evaluation.get("parent_fingerprint") or "")
        if not fingerprint or fingerprint in by_fingerprint:
            raise ValueError(f"active schedule is missing or duplicated: {fingerprint}")
        parent = by_fingerprint.get(parent_fingerprint)
        if parent is None:
            raise ValueError(f"active parent is absent from the base dataset: {parent_fingerprint}")
        parent_target = parent.get("target")
        if not isinstance(parent_target, Mapping):
            raise ValueError("active parent target is invalid")
        if parent_target.get("evaluation_identity") != evaluation_identity:
            raise ValueError("active evaluator identity differs from the parent")
        schedule = evaluation.get("schedule")
        metrics = evaluation.get("metrics")
        if not isinstance(schedule, Mapping) or not isinstance(metrics, Mapping):
            raise ValueError("active evaluation is missing schedule or metrics")
        tokens = _action_tokens(evaluation)
        outcomes: dict[str, int | float | bool | None | list[str]] = {}
        label_mask: dict[str, bool] = {}
        for field in OUTCOME_FIELDS:
            value = _finite_number(metrics.get(field), field=field)
            outcomes[field] = value
            label_mask[field] = value is not None
        capability = evaluation.get("capability_audit")
        accepted = bool(isinstance(capability, Mapping) and capability.get("accepted") is True)
        outcomes["hard_rejected"] = not accepted
        outcomes["rejection_reasons"] = [] if accepted else ["capability-rejected"]
        lineage = parent.get("lineage")
        if not isinstance(lineage, Mapping):
            raise ValueError("active parent lineage is invalid")
        observation_identity = {
            "evaluation_identity": evaluation_identity,
            "schedule_fingerprint": fingerprint,
            "action_tokens": tokens,
            "outcomes": outcomes,
            "label_mask": label_mask,
        }
        row = {
            "schema_version": SCHEMA_VERSION,
            "example_id": _sha256_json(observation_identity),
            "split_group_id": parent["split_group_id"],
            "split": parent["split"],
            "source": {
                "path": Path(active_report_path).as_posix(),
                "sha256": active_sha256,
                "json_pointer": f"/evaluations/{index}",
                "source_commit": str(
                    active_report.get("provenance", {}).get("git_commit") or ""
                ),
                "verification": "static-only",
                "fidelity": "active-search-probe",
            },
            "target": dict(parent_target),
            "lineage": {
                "arm": str(evaluation.get("arm") or "unknown"),
                "parent_fingerprint": parent_fingerprint,
                "root_fingerprint": lineage.get("root_fingerprint"),
            },
            "action": {
                "family": "onnx-node-mixed-precision",
                "schedule_fingerprint": fingerprint,
                "operations": schedule.get("blocks", []),
                "raw_schedule": dict(schedule),
            },
            "action_tokens": list(tokens),
            "outcome": outcomes,
            "label_mask": label_mask,
        }
        added.append(row)
        by_fingerprint[fingerprint] = row

    combined = sorted([*rows, *added], key=lambda row: str(row["example_id"]))
    output_payload = (
        "\n".join(_canonical_json(row) for row in combined) + "\n"
    ).encode("utf-8")
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    _atomic_write(output_path, output_payload)
    split_counts = {name: 0 for name in ("train", "validation", "test")}
    for row in combined:
        split_counts[str(row["split"])] += 1
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "records": len(combined),
        "added_records": len(added),
        "split_strategy": "inherit-parent-lineage-split",
        "split_counts": split_counts,
        "sources": [
            {
                "kind": "base-dataset",
                "path": Path(base_dataset_path).as_posix(),
                "sha256": base_sha256,
            },
            {
                "kind": "active-report",
                "path": Path(active_report_path).as_posix(),
                "sha256": active_sha256,
            },
        ],
        "dataset_path": output_path.as_posix(),
        "dataset_sha256": _sha256_bytes(output_payload),
    }
    _atomic_write(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest


def append_outer_observations(
    *,
    base_dataset_path: Path,
    base_manifest_path: Path,
    outer_report_path: Path,
    outer_verification: Mapping[str, object],
    output_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    """Append independently verified cross-revision median observations.

    Each outer candidate inherits the split of its frozen source schedule. The
    checkpoint revision is bound into a new evaluator identity, preventing the
    same schedule measured on different revisions from becoming a conflicting
    duplicate while keeping lineage leakage impossible.
    """

    base_payload = Path(base_dataset_path).read_bytes()
    base_sha256 = _sha256_bytes(base_payload)
    base_manifest = json.loads(Path(base_manifest_path).read_text(encoding="utf-8"))
    if base_manifest.get("dataset_sha256") != base_sha256:
        raise ValueError("base dataset hash does not match its manifest")
    rows = [
        json.loads(line)
        for line in base_payload.decode("utf-8").splitlines()
        if line.strip()
    ]
    if int(base_manifest.get("records", -1)) != len(rows):
        raise ValueError("base dataset record count does not match its manifest")
    by_fingerprint: dict[str, dict[str, object]] = {}
    for row in rows:
        fingerprint = str(row.get("action", {}).get("schedule_fingerprint") or "")
        if not fingerprint or fingerprint in by_fingerprint:
            raise ValueError("base dataset has a missing or duplicate schedule fingerprint")
        by_fingerprint[fingerprint] = row

    outer_payload = Path(outer_report_path).read_bytes()
    outer_sha256 = _sha256_bytes(outer_payload)
    if outer_verification.get("evidence_valid") is not True:
        raise ValueError("outer evidence must pass independent verification")
    if outer_verification.get("report_sha256") != outer_sha256:
        raise ValueError("outer verification hash differs from the report")
    immutable_sha256 = str(outer_verification.get("immutable_sha256") or "")
    if len(immutable_sha256) != 64:
        raise ValueError("outer verification is missing an immutable evidence hash")

    outer_report = json.loads(outer_payload)
    revisions = outer_report.get("revisions")
    if not isinstance(revisions, list) or not revisions:
        raise ValueError("outer report must contain revisions")
    model_id = str(outer_report.get("model_id") or "")
    probe_sha256 = str(outer_report.get("probe_sha256") or "")
    if not model_id or not probe_sha256:
        raise ValueError("outer report is missing model or probe identity")
    protocol = outer_report.get("protocol")
    if not isinstance(protocol, Mapping):
        protocol = {}

    added: list[dict[str, object]] = []
    for revision_index, revision in enumerate(revisions):
        if not isinstance(revision, Mapping):
            raise ValueError("outer revision must be an object")
        model_revision = str(revision.get("revision") or "")
        candidates = revision.get("candidates")
        source_fp16 = revision.get("source_fp16")
        reference = revision.get("reference")
        if (
            not model_revision
            or not isinstance(candidates, list)
            or not candidates
            or not isinstance(source_fp16, Mapping)
            or not isinstance(reference, Mapping)
        ):
            raise ValueError("outer revision is missing identity or measurements")
        reference_artifact = reference.get("artifact")
        if not isinstance(reference_artifact, Mapping):
            raise ValueError("outer revision is missing its reference artifact")
        reference_files = reference_artifact.get("files")
        if not isinstance(reference_files, list) or not reference_files:
            raise ValueError("outer revision reference artifact has no files")
        reference_hashes = sorted(
            str(item.get("sha256") or "")
            for item in reference_files
            if isinstance(item, Mapping)
        )
        if len(reference_hashes) != len(reference_files) or any(
            len(value) != 64 for value in reference_hashes
        ):
            raise ValueError("outer reference artifact hashes are invalid")
        evaluation_identity = _sha256_json(
            {
                "kind": "cross-revision-outer-evaluator-v1",
                "model_id": model_id,
                "model_revision": model_revision,
                "probe_sha256": probe_sha256,
                "source_fp16_bytes": source_fp16.get("bytes"),
                "reference_artifact_sha256": reference_hashes,
                "protocol": dict(protocol),
            }
        )

        for candidate_index, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                raise ValueError("outer candidate must be an object")
            fingerprint = str(candidate.get("outer_schedule_fingerprint") or "")
            parent_fingerprint = str(candidate.get("source_schedule_fingerprint") or "")
            if not fingerprint or fingerprint in by_fingerprint:
                raise ValueError(f"outer schedule is missing or duplicated: {fingerprint}")
            parent = by_fingerprint.get(parent_fingerprint)
            if parent is None:
                raise ValueError(
                    f"outer source schedule is absent from the base dataset: {parent_fingerprint}"
                )
            parent_lineage = parent.get("lineage")
            if not isinstance(parent_lineage, Mapping):
                raise ValueError("outer source schedule lineage is invalid")
            schedule = candidate.get("outer_schedule")
            summary = candidate.get("summary")
            artifact = candidate.get("artifact")
            if (
                not isinstance(schedule, Mapping)
                or not isinstance(summary, Mapping)
                or not isinstance(artifact, Mapping)
            ):
                raise ValueError("outer candidate is missing schedule, summary, or artifact")
            if str(schedule.get("model_revision") or "") != model_revision:
                raise ValueError("outer candidate schedule revision differs from its evaluator")
            tokens = _action_tokens(candidate)
            outcomes: dict[str, int | float | bool | None | list[str]] = {
                "artifact_bytes": _finite_number(
                    artifact.get("total_bytes"), field="artifact_bytes"
                ),
                "kl_divergence": _finite_number(
                    summary.get("median_kl_divergence"), field="kl_divergence"
                ),
                "tok_per_s": _finite_number(
                    summary.get("median_tok_per_s"), field="tok_per_s"
                ),
                "fitness": _finite_number(
                    summary.get("median_fitness"), field="fitness"
                ),
                "perplexity_degradation_percent": None,
            }
            if any(outcomes[field] is None for field in OUTCOME_FIELDS[:4]):
                raise ValueError("outer candidate median outcomes are incomplete")
            label_mask = {
                field: field != "perplexity_degradation_percent"
                for field in OUTCOME_FIELDS
            }
            capability = candidate.get("capability_audit")
            accepted = bool(
                isinstance(capability, Mapping) and capability.get("accepted") is True
            )
            outcomes["hard_rejected"] = not accepted
            outcomes["rejection_reasons"] = [] if accepted else ["capability-rejected"]
            observation_identity = {
                "evaluation_identity": evaluation_identity,
                "schedule_fingerprint": fingerprint,
                "action_tokens": tokens,
                "outcomes": outcomes,
                "label_mask": label_mask,
            }
            row = {
                "schema_version": SCHEMA_VERSION,
                "example_id": _sha256_json(observation_identity),
                "split_group_id": parent["split_group_id"],
                "split": parent["split"],
                "source": {
                    "path": Path(outer_report_path).as_posix(),
                    "sha256": outer_sha256,
                    "json_pointer": (
                        f"/revisions/{revision_index}/candidates/{candidate_index}"
                    ),
                    "source_commit": str(
                        outer_report.get("provenance", {}).get("git_commit") or ""
                    ),
                    "verification": "independent-outer-verifier",
                    "fidelity": "cross-revision-outer-probe",
                },
                "target": {
                    "model_id": model_id,
                    "model_revision": model_revision,
                    "target_runtime": str(
                        schedule.get("target_runtime") or "onnxruntime-cpu"
                    ),
                    "evaluation_identity": evaluation_identity,
                    "probe_sha256": probe_sha256,
                },
                "lineage": {
                    "arm": str(
                        candidate.get("source_arm")
                        or candidate.get("role")
                        or "unknown"
                    ),
                    "parent_fingerprint": parent_fingerprint,
                    "root_fingerprint": parent_lineage.get("root_fingerprint"),
                },
                "action": {
                    "family": "onnx-node-mixed-precision",
                    "schedule_fingerprint": fingerprint,
                    "operations": schedule.get("blocks", []),
                    "raw_schedule": dict(schedule),
                },
                "action_tokens": list(tokens),
                "outcome": outcomes,
                "label_mask": label_mask,
            }
            added.append(row)
            by_fingerprint[fingerprint] = row

    combined = sorted([*rows, *added], key=lambda row: str(row["example_id"]))
    output_payload = (
        "\n".join(_canonical_json(row) for row in combined) + "\n"
    ).encode("utf-8")
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    _atomic_write(output_path, output_payload)
    split_counts = {name: 0 for name in ("train", "validation", "test")}
    for row in combined:
        split_counts[str(row["split"])] += 1
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "records": len(combined),
        "added_records": len(added),
        "split_strategy": "inherit-source-lineage-split-cross-revision",
        "split_counts": split_counts,
        "sources": [
            {
                "kind": "base-dataset",
                "path": Path(base_dataset_path).as_posix(),
                "sha256": base_sha256,
            },
            {
                "kind": "outer-report",
                "path": Path(outer_report_path).as_posix(),
                "sha256": outer_sha256,
                "verification": dict(outer_verification),
            },
        ],
        "dataset_path": output_path.as_posix(),
        "dataset_sha256": _sha256_bytes(output_payload),
    }
    _atomic_write(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest
