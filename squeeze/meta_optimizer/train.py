from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from squeeze.meta_optimizer.training import load_experiment_config, train_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the SQUEEZE learned meta-optimizer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    config, paths = load_experiment_config(args.config)
    if args.seed is not None:
        config = replace(config, training=replace(config.training, seed=args.seed))
    run_dir = args.run_dir.resolve() if args.run_dir else paths["run_dir"]
    report = train_experiment(
        config=config,
        dataset_path=paths["dataset_path"],
        manifest_path=paths["manifest_path"],
        run_dir=run_dir,
        resume=args.resume,
        stop_after=args.stop_after,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "arm": report["arm"],
                "global_step": report["global_step"],
                "resume_count": report["resume_count"],
                "parameter_count": report["parameter_count"],
                "model_tensor_sha256": report["model_tensor_sha256"],
                "evaluation": report["evaluation"],
                "report": (run_dir / "report.json").as_posix(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
