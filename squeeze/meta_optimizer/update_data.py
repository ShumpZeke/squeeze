from __future__ import annotations

import argparse
import json
from pathlib import Path

from squeeze.meta_optimizer.dataset import (
    append_active_observations,
    append_outer_observations,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Append verified SQUEEZE measurements")
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--active-report", type=Path)
    source.add_argument("--outer-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.outer_report is not None:
        from squeeze.verify.meta_optimizer_outer import verify_outer_report

        verification = verify_outer_report(args.outer_report)
        manifest = append_outer_observations(
            base_dataset_path=args.base_dataset,
            base_manifest_path=args.base_manifest,
            outer_report_path=args.outer_report,
            outer_verification=verification,
            output_path=args.output,
            manifest_path=args.manifest,
        )
    else:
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
