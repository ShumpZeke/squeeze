from __future__ import annotations

import argparse
import json
from pathlib import Path

from squeeze.meta_optimizer.dataset import write_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the canonical M6L trajectory dataset")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    manifest = write_dataset(
        source_report=args.source,
        output_path=args.output,
        manifest_path=args.manifest,
        split_seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
