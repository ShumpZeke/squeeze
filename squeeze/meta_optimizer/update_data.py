from __future__ import annotations

import argparse
import json
from pathlib import Path

from squeeze.meta_optimizer.dataset import append_active_observations


def main() -> int:
    parser = argparse.ArgumentParser(description="Append active SQUEEZE measurements")
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--active-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = append_active_observations(
        base_dataset_path=args.base_dataset,
        base_manifest_path=args.base_manifest,
        active_report_path=args.active_report,
        output_path=args.output,
        manifest_path=args.manifest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
