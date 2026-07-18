from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


def _json_value(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class Operation:
    op: str
    strength: Any
    order: int
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "strength": _json_value(self.strength),
            "order": self.order,
            "backend": self.backend,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Operation":
        required = {"op", "strength", "order", "backend"}
        if set(payload) != required:
            raise ValueError(f"Operation fields must be exactly {sorted(required)}")
        return cls(
            op=str(payload["op"]),
            strength=_json_value(payload["strength"]),
            order=int(payload["order"]),
            backend=str(payload["backend"]),
        )


@dataclass(frozen=True)
class BlockRecord:
    path: str
    operations: tuple[Operation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "operations": [operation.to_dict() for operation in self.operations],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BlockRecord":
        if set(payload) != {"path", "operations"} or not isinstance(payload["operations"], list):
            raise ValueError("Block fields must be path and operations")
        return cls(
            path=str(payload["path"]),
            operations=tuple(Operation.from_dict(item) for item in payload["operations"]),
        )


@dataclass(frozen=True)
class Schedule:
    schema_version: int
    model_id: str
    model_revision: str
    tokenizer_revision: str
    target_runtime: str
    blocks: tuple[BlockRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "target_runtime": self.target_runtime,
            "blocks": [block.to_dict() for block in self.blocks],
        }

    def canonical_dict(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["blocks"] = sorted(payload["blocks"], key=lambda block: block["path"])
        return payload

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def block(self, path: str) -> BlockRecord:
        matches = [block for block in self.blocks if block.path == path]
        if len(matches) != 1:
            raise ValueError(f"Schedule must contain exactly one block at {path}")
        return matches[0]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Schedule":
        required = {
            "schema_version",
            "model_id",
            "model_revision",
            "tokenizer_revision",
            "target_runtime",
            "blocks",
        }
        if set(payload) != required or not isinstance(payload["blocks"], list):
            raise ValueError(f"Schedule fields must be exactly {sorted(required)}")
        return cls(
            schema_version=int(payload["schema_version"]),
            model_id=str(payload["model_id"]),
            model_revision=str(payload["model_revision"]),
            tokenizer_revision=str(payload["tokenizer_revision"]),
            target_runtime=str(payload["target_runtime"]),
            blocks=tuple(BlockRecord.from_dict(item) for item in payload["blocks"]),
        )


@dataclass(frozen=True)
class ModelLayout:
    block_paths: tuple[str, ...]
    mandatory_paths: tuple[str, ...]
    hidden_size: int

    def __post_init__(self) -> None:
        paths = (*self.block_paths, *self.mandatory_paths)
        if not self.block_paths or len(paths) != len(set(paths)):
            raise ValueError("Model layout paths must be unique and contain transformer blocks")
        if self.hidden_size <= 0:
            raise ValueError("Model layout hidden size must be positive")

    @property
    def all_paths(self) -> tuple[str, ...]:
        return (*self.block_paths, *self.mandatory_paths)


def default_pythia_layout() -> ModelLayout:
    return ModelLayout(
        block_paths=tuple(f"gpt_neox.layers.{index}" for index in range(12)),
        mandatory_paths=("embed_out",),
        hidden_size=768,
    )
