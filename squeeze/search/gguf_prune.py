from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GGUF_PY_ROOT = PROJECT_ROOT / "tools" / "llama.cpp" / "b10066" / "source" / "gguf-py"
_BLOCK = re.compile(r"^blk\.(\d+)\.(.+)$")


def remap_pruned_tensor_name(name: str, *, dropped_block: int) -> str | None:
    match = _BLOCK.match(name)
    if match is None:
        return name
    block = int(match.group(1))
    if block == dropped_block:
        return None
    remapped = block - 1 if block > dropped_block else block
    return f"blk.{remapped}.{match.group(2)}"


def _load_gguf() -> Any:
    if not GGUF_PY_ROOT.is_dir():
        raise FileNotFoundError(f"pinned gguf-py source is missing: {GGUF_PY_ROOT}")
    value = str(GGUF_PY_ROOT)
    if value not in sys.path:
        sys.path.insert(0, value)
    import gguf

    return gguf


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_pruned_fp16_gguf(
    source: Path,
    destination: Path,
    *,
    dropped_block: int,
) -> dict[str, Any]:
    """Rewrite a GGUF with one real transformer block removed and later blocks renumbered."""

    source = source.resolve()
    destination = destination.resolve()
    if dropped_block < 0:
        raise ValueError("GGUF dropped block must be nonnegative")
    if not source.is_file():
        raise FileNotFoundError(f"GGUF prune source is missing: {source}")
    gguf = _load_gguf()
    reader = gguf.GGUFReader(source)
    architecture = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    block_key = gguf.Keys.LLM.BLOCK_COUNT.format(arch=architecture)
    block_field = reader.get_field(block_key)
    if block_field is None:
        raise ValueError(f"GGUF source is missing block count metadata: {block_key}")
    block_count = int(block_field.contents())
    if dropped_block >= block_count:
        raise ValueError(
            f"GGUF dropped block {dropped_block} is outside [0, {block_count})"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    writer = gguf.GGUFWriter(temporary, arch=architecture, endianess=reader.endianess)
    alignment_field = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment_field is not None:
        writer.data_alignment = int(alignment_field.contents())

    try:
        for field in reader.fields.values():
            if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
                continue
            value = block_count - 1 if field.name == block_key else field.contents()
            value_type = field.types[0]
            sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, value, value_type, sub_type=sub_type)

        kept: list[tuple[str, Any]] = []
        dropped_tensor_count = 0
        for tensor in reader.tensors:
            name = remap_pruned_tensor_name(tensor.name, dropped_block=dropped_block)
            if name is None:
                dropped_tensor_count += 1
                continue
            kept.append((name, tensor))
            writer.add_tensor_info(
                name,
                tensor.data.shape,
                tensor.data.dtype,
                tensor.data.nbytes,
                tensor.tensor_type,
            )
        if dropped_tensor_count == 0:
            raise ValueError("GGUF prune operation did not remove any tensor")

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for _, tensor in kept:
            writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
        writer.close()
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("GGUF prune operation did not create an artifact")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    check = gguf.GGUFReader(destination)
    check_count = int(check.get_field(block_key).contents())
    if check_count != block_count - 1:
        raise RuntimeError("GGUF pruned block count did not persist")
    names = {tensor.name for tensor in check.tensors}
    if any(name.startswith(f"blk.{block_count - 1}.") for name in names):
        raise RuntimeError("GGUF pruned artifact retained an out-of-range block")
    return {
        "path": destination.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": destination.stat().st_size,
        "sha256": _digest(destination),
        "source_block_count": block_count,
        "output_block_count": check_count,
        "dropped_block": dropped_block,
        "dropped_tensor_count": dropped_tensor_count,
        "retained_tensor_count": len(check.tensors),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove one transformer block from a GGUF")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--drop-block", type=int, required=True)
    args = parser.parse_args(argv)
    receipt = write_pruned_fp16_gguf(
        args.source,
        args.destination,
        dropped_block=args.drop_block,
    )
    import json

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
