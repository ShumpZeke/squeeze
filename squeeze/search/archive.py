from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class ArchiveEntry:
    fingerprint: str
    fitness: float
    compression_ratio: float
    tok_per_s: float
    payload: dict[str, Any]


class MapElitesArchive:
    def __init__(self, *, compression_bucket_width: float, speed_bucket_width: float) -> None:
        if compression_bucket_width <= 0 or speed_bucket_width <= 0:
            raise ValueError("MAP-Elites bucket widths must be positive")
        self.compression_bucket_width = compression_bucket_width
        self.speed_bucket_width = speed_bucket_width
        self._cells: dict[tuple[int, int], ArchiveEntry] = {}

    def _key(self, entry: ArchiveEntry) -> tuple[int, int]:
        if not all(
            math.isfinite(value)
            for value in (entry.fitness, entry.compression_ratio, entry.tok_per_s)
        ):
            raise ValueError("MAP-Elites entry metrics must be finite")
        return (
            math.floor(entry.compression_ratio / self.compression_bucket_width),
            math.floor(entry.tok_per_s / self.speed_bucket_width),
        )

    def add(self, entry: ArchiveEntry) -> bool:
        key = self._key(entry)
        current = self._cells.get(key)
        if current is not None and (current.fitness, current.fingerprint) >= (
            entry.fitness,
            entry.fingerprint,
        ):
            return False
        self._cells[key] = entry
        return True

    def entries(self) -> tuple[ArchiveEntry, ...]:
        return tuple(self._cells[key] for key in sorted(self._cells))

    def __len__(self) -> int:
        return len(self._cells)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compression_bucket_width": self.compression_bucket_width,
            "speed_bucket_width": self.speed_bucket_width,
            "cells": [
                {"key": list(key), "entry": asdict(self._cells[key])}
                for key in sorted(self._cells)
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MapElitesArchive":
        archive = cls(
            compression_bucket_width=float(payload["compression_bucket_width"]),
            speed_bucket_width=float(payload["speed_bucket_width"]),
        )
        for item in payload["cells"]:
            key = tuple(int(value) for value in item["key"])
            entry = ArchiveEntry(**item["entry"])
            if archive._key(entry) != key:
                raise ValueError("MAP-Elites checkpoint cell key changed")
            archive._cells[key] = entry
        return archive
