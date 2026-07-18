from __future__ import annotations

import json
from typing import Any
from urllib import request

from squeeze.genome import Schedule
from squeeze.search.tier1 import SPEC_BY_LABEL, replace_assignment, schedule_assignments


def parse_proposal(content: str, schedule: Schedule) -> Schedule:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Local-LLM proposal is not strict JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"target_path", "precision"}:
        raise ValueError("Local-LLM proposal fields must be exactly target_path and precision")
    path = payload["target_path"]
    if path not in schedule_assignments(schedule):
        raise ValueError(f"Local-LLM proposal target is unknown: {path}")
    label = payload["precision"]
    spec = SPEC_BY_LABEL.get(label)
    if spec is None:
        raise ValueError(f"Local-LLM proposal precision is unsupported: {label}")
    return replace_assignment(schedule, path, spec)


class LMStudioProposer:
    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.model_id = f"lm-studio:{model}"
        self.api_calls = 0
        self.accepted_changes = 0
        self.noop_responses = 0
        self.repaired_noops = 0

    def stats(self) -> dict[str, int]:
        return {
            "api_calls": self.api_calls,
            "accepted_changes": self.accepted_changes,
            "noop_responses": self.noop_responses,
            "repaired_noops": self.repaired_noops,
        }

    def checkpoint_state(self) -> dict[str, int]:
        return self.stats()

    def restore_checkpoint_state(self, payload: dict[str, Any]) -> None:
        required = {"api_calls", "accepted_changes", "noop_responses", "repaired_noops"}
        if set(payload) != required or any(
            not isinstance(payload[name], int) or isinstance(payload[name], bool) or payload[name] < 0
            for name in required
        ):
            raise ValueError("LM Studio proposer checkpoint state is invalid")
        if payload["accepted_changes"] > payload["api_calls"]:
            raise ValueError("LM Studio proposer checkpoint accounting is impossible")
        for name in required:
            setattr(self, name, payload[name])

    def health(self) -> dict[str, Any]:
        with request.urlopen(
            f"{self.endpoint}/v1/models",
            timeout=self.timeout_seconds,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        identifiers = [item.get("id") for item in payload.get("data", [])]
        if self.model not in identifiers:
            raise RuntimeError(f"LM Studio does not expose the pinned proposer model: {self.model}")
        return {"endpoint": self.endpoint, "model": self.model, "available_models": identifiers}

    def propose(self, schedule: Schedule, **context: Any) -> Schedule:
        assignments = schedule_assignments(schedule)
        current = {path: spec.label for path, spec in assignments.items()}
        prompt = (
            "You mutate one weight target in a Pythia-160M compression schedule. "
            "Empirical evidence says layer 8, especially its QKV projection, is sensitive. "
            "INT4 block256 saves bytes; INT8 can protect fidelity. Return exactly one JSON object "
            "with target_path and precision. The selected precision MUST differ from that "
            "target's current precision. Do not add prose.\n"
            f"Allowed precision labels: {sorted(SPEC_BY_LABEL)}\n"
            f"Generation context: {json.dumps(context, sort_keys=True)}\n"
            f"Current schedule: {json.dumps(current, sort_keys=True)}"
        )
        schema = {
            "name": "tier1_mutation",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["target_path", "precision"],
                "properties": {
                    "target_path": {"type": "string", "enum": sorted(assignments)},
                    "precision": {"type": "string", "enum": sorted(SPEC_BY_LABEL)},
                },
            },
        }
        messages = [{"role": "user", "content": prompt}]
        for _attempt in range(3):
            body = json.dumps(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 80,
                    "response_format": {"type": "json_schema", "json_schema": schema},
                }
            ).encode("utf-8")
            call = request.Request(
                f"{self.endpoint}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with request.urlopen(call, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            self.api_calls += 1
            try:
                content = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError("LM Studio response did not contain one assistant message") from exc
            proposed = parse_proposal(content, schedule)
            if proposed.fingerprint() != schedule.fingerprint():
                self.accepted_changes += 1
                return proposed
            self.noop_responses += 1
            messages.extend(
                [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "Rejected: that is a no-op because the target already has that precision. "
                            "Return a different valid precision for one target."
                        ),
                    },
                ]
            )
        target_path = json.loads(content)["target_path"]
        current = assignments[target_path]
        repair = next(
            spec
            for label, spec in (
                ("int8-dynamic", SPEC_BY_LABEL["int8-dynamic"]),
                ("int4-block256", SPEC_BY_LABEL["int4-block256"]),
                ("int4-block128", SPEC_BY_LABEL["int4-block128"]),
            )
            if spec != current
        )
        self.repaired_noops += 1
        self.accepted_changes += 1
        return replace_assignment(schedule, target_path, repair)
