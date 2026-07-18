from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import random
import traceback
import sys
import tempfile
import time
from typing import Any

import psutil
import torch

from squeeze.eval.data import build_fixed_windows, build_ppl_windows, fingerprint_token_tensor
from squeeze.eval.memory import capture_memory_checkpoint, current_process_tree_native_peaks
from squeeze.eval.metrics import causal_nll_sum, mean_kl_divergence, perplexity_from_nll


TIER0_MODEL_ID = "EleutherAI/pythia-160m"
TIER0_MODEL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen SQUEEZE Tier 0 evaluator")
    parser.add_argument("--model", default=TIER0_MODEL_ID)
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    return parser


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _cache_tensor_fingerprint(tensor: torch.Tensor, label: str) -> str:
    return fingerprint_token_tensor(tensor, {"cache_label": label, "cache_schema": 1})


def write_tier0_data_cache(
    path: Path,
    *,
    protocol_fingerprint: str,
    ppl_windows: torch.Tensor,
    probe_windows: torch.Tensor,
    probe_sha256: str,
    wikitext_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "protocol_fingerprint": protocol_fingerprint,
        "ppl_windows": ppl_windows.to(device="cpu", dtype=torch.long).contiguous(),
        "probe_windows": probe_windows.to(device="cpu", dtype=torch.long).contiguous(),
        "probe_sha256": probe_sha256,
        "wikitext_sha256": wikitext_sha256,
        "ppl_cache_sha256": _cache_tensor_fingerprint(ppl_windows, "ppl"),
        "probe_cache_sha256": _cache_tensor_fingerprint(probe_windows, "probe"),
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_tier0_data_cache(
    path: Path, *, expected_protocol_fingerprint: str
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Tier 0 data cache schema is invalid")
    if payload.get("protocol_fingerprint") != expected_protocol_fingerprint:
        raise ValueError("Tier 0 data cache protocol fingerprint does not match")
    for key, label in (("ppl_windows", "ppl"), ("probe_windows", "probe")):
        tensor = payload.get(key)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Tier 0 data cache is missing tensor: {key}")
        expected = payload.get(f"{label}_cache_sha256")
        if expected != _cache_tensor_fingerprint(tensor, label):
            raise ValueError(f"Tier 0 data cache tensor fingerprint failed: {key}")
    for key in ("probe_sha256", "wikitext_sha256"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            raise ValueError(f"Tier 0 data cache is missing report hash: {key}")
    return payload


def tokenize_text_rows(rows: list[str], tokenizer: Any) -> list[int]:
    encoded = tokenizer(
        "\n\n".join(rows),
        add_special_tokens=False,
        return_attention_mask=False,
    )
    token_ids = encoded.get("input_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise ValueError("Tokenized corpus is empty or malformed")
    return [int(token_id) for token_id in token_ids]


def fingerprint_files(root: Path, paths: list[Path]) -> str:
    absolute_root = Path(os.path.abspath(root))
    normalized: list[tuple[str, Path]] = []
    for path in paths:
        absolute_path = Path(os.path.abspath(path))
        try:
            relative = absolute_path.relative_to(absolute_root).as_posix()
        except ValueError as exc:
            raise ValueError(f"Fingerprint path is outside the snapshot: {path}") from exc
        if not absolute_path.is_file():
            raise ValueError(f"Fingerprint path is not a file: {path}")
        normalized.append((relative, absolute_path))

    digest = hashlib.sha256()
    for relative, path in sorted(normalized):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def validate_tier0_request(
    *, model_id: str, device: str, repetitions: int, smoke: bool = False
) -> None:
    if model_id != TIER0_MODEL_ID:
        raise ValueError(f"Tier 0 model must be {TIER0_MODEL_ID}; received {model_id}")
    if device != "cpu":
        raise ValueError("Tier 0 device must be cpu")
    minimum_repetitions = 1 if smoke else 2
    if repetitions < minimum_repetitions:
        raise ValueError(f"Tier 0 requires at least {minimum_repetitions} complete repetitions")


def run_tier0(
    *,
    model_id: str,
    device: str,
    repetitions: int,
    protocol: Tier0Protocol | None = None,
) -> dict[str, Any]:
    protocol = protocol or Tier0Protocol()
    validate_tier0_request(
        model_id=model_id,
        device=device,
        repetitions=repetitions,
        smoke=protocol.smoke,
    )
    data_cache_path = _prepare_tier0_data_cache(protocol)
    for conditioning_index in range(protocol.conditioning_repetitions):
        print(
            "Starting unreported Tier 0 conditioning repetition "
            f"{conditioning_index + 1}/{protocol.conditioning_repetitions}...",
            flush=True,
        )
        conditioning_run = _run_tier0_subprocess(
            protocol=protocol,
            run_index=conditioning_index - protocol.conditioning_repetitions + 1,
            data_cache_path=data_cache_path,
        )
        conditioning_metrics = conditioning_run["metrics"]
        print(
            f"Conditioning repetition {conditioning_index + 1} complete; "
            f"tok/s={conditioning_metrics['tok_per_s']:.4f}, "
            f"peak RAM={conditioning_metrics['peak_ram_bytes']} bytes; "
            "metrics intentionally discarded.",
            flush=True,
        )
    runs = []
    for run_index in range(1, repetitions + 1):
        print(f"Starting Tier 0 repetition {run_index}/{repetitions}...", flush=True)
        run = _run_tier0_subprocess(
            protocol=protocol,
            run_index=run_index,
            data_cache_path=data_cache_path,
        )
        runs.append(run)
        metrics = run["metrics"]
        print(
            f"Repetition {run_index}: ppl={metrics['perplexity']:.6f}, "
            f"KL={metrics['kl_divergence']:.8f}, tok/s={metrics['tok_per_s']:.4f}, "
            f"peak RAM={metrics['peak_ram_bytes']} bytes",
            flush=True,
        )

    package_names = ("datasets", "huggingface_hub", "psutil", "torch", "transformers")
    return {
        "schema_version": 1,
        "tier": 0,
        "mode": "smoke" if protocol.smoke else "full",
        "generated_at_utc": _utc_now(),
        "model": {
            "id": TIER0_MODEL_ID,
            "revision": TIER0_MODEL_REVISION,
            "snapshot_path": runs[0]["details"]["snapshot_path"],
        },
        "dataset": {
            "id": WIKITEXT_ID,
            "config": WIKITEXT_CONFIG,
            "revision": WIKITEXT_REVISION,
        },
        "protocol": asdict(protocol),
        "environment": {
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            "cpu_affinity": runs[0]["details"]["cpu_affinity"],
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "os": platform.platform(),
            "packages": {
                name: importlib_metadata.version(name)
                for name in package_names
            },
            "python": sys.version,
            "torch_threads": torch.get_num_threads(),
        },
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = Tier0Protocol.smoke_test() if args.smoke else Tier0Protocol()
    validate_tier0_request(
        model_id=args.model,
        device=args.device,
        repetitions=args.repetitions,
        smoke=args.smoke,
    )
    report = run_tier0(
        model_id=args.model,
        device=args.device,
        repetitions=args.repetitions,
        protocol=protocol,
    )
    write_json_atomic(args.output, report)
    print(f"Tier 0 report written to {args.output}")
    return 0


@dataclass(frozen=True)
class Tier0Protocol:
    protocol_version: int = 11
    smoke: bool = False
    seed: int = 1729
    torch_threads: int = 6
    cpu_affinity_policy: str = "one-logical-per-physical-core"
    process_priority: str = "high"
    conditioning_repetitions: int = 2
    ppl_target_tokens_per_window: int = 512
    ppl_max_windows: int | None = None
    ppl_batch_size: int = 2
    probe_samples: int = 128
    probe_sequence_length: int = 64
    decode_prompt_tokens: int = 64
    decode_new_tokens: int = 512
    decode_warmups: int = 2
    decode_repetitions: int = 11
    decode_aggregation: str = "total-tokens-over-total-seconds"
    cooldown_seconds: float = 60.0
    memory_metric: str = "windows-native-peak-private-commit-bytes"
    max_background_cpu_percent: float = 20.0
    background_cpu_sample_seconds: float = 1.0
    background_cpu_attempts: int = 3

    @classmethod
    def smoke_test(cls) -> "Tier0Protocol":
        return cls(
            smoke=True,
            conditioning_repetitions=0,
            ppl_target_tokens_per_window=64,
            ppl_max_windows=10,
            ppl_batch_size=2,
            probe_samples=10,
            probe_sequence_length=32,
            decode_prompt_tokens=32,
            decode_new_tokens=50,
            decode_warmups=0,
            decode_repetitions=1,
            cooldown_seconds=0.0,
        )

    def fingerprint(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def select_peak_ram_bytes(
    protocol: Tier0Protocol,
    *,
    peak_working_set_bytes: int,
    peak_private_bytes: int,
) -> int:
    if protocol.memory_metric != "windows-native-peak-private-commit-bytes":
        raise ValueError(f"Unsupported Tier 0 memory metric: {protocol.memory_metric}")
    return int(peak_private_bytes)


def select_cpu_affinity(
    available_logical_cpus: list[int], *, physical_core_count: int
) -> list[int]:
    if physical_core_count <= 0 or not available_logical_cpus:
        raise ValueError("CPU affinity requires available physical and logical processors")
    available = sorted(int(cpu) for cpu in available_logical_cpus)
    if len(available) >= physical_core_count * 2:
        selected = available[::2][:physical_core_count]
    else:
        selected = available[:physical_core_count]
    if len(selected) != physical_core_count:
        raise ValueError("CPU affinity cannot cover every physical core")
    return selected


@dataclass(frozen=True)
class Tier0Assets:
    snapshot_path: Path
    tokenizer: Any
    ppl_windows: torch.Tensor
    probe_windows: torch.Tensor
    model_fingerprint: str
    probe_sha256: str
    wikitext_sha256: str


def _tier0_worker(
    connection: Any,
    protocol: Tier0Protocol,
    run_index: int,
    data_cache_path: Path,
) -> None:
    try:
        cpu_affinity = _configure_cpu_protocol(protocol)
        assets = _prepare_tier0_assets(protocol, data_cache_path=data_cache_path)
        evaluated = _evaluate_tier0_once(
            assets=assets,
            protocol=protocol,
            run_index=run_index,
            cpu_affinity=cpu_affinity,
        )
        evaluated["details"]["snapshot_path"] = str(assets.snapshot_path)
        connection.send(
            {
                "ok": True,
                "run": {
                    "run_index": run_index,
                    "device": "cpu",
                    "model_fingerprint": assets.model_fingerprint,
                    "protocol_fingerprint": protocol.fingerprint(),
                    "probe_sha256": assets.probe_sha256,
                    "wikitext_sha256": assets.wikitext_sha256,
                    **evaluated,
                },
            }
        )
    except BaseException as exc:
        connection.send(
            {
                "ok": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        connection.close()


def _run_tier0_subprocess(
    *, protocol: Tier0Protocol, run_index: int, data_cache_path: Path
) -> dict[str, Any]:
    from multiprocessing import get_context

    context = get_context("spawn")
    receiving_connection, sending_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_tier0_worker,
        args=(sending_connection, protocol, run_index, data_cache_path),
        name=f"squeeze-tier0-run-{run_index}",
    )
    process.start()
    sending_connection.close()
    try:
        message = receiving_connection.recv()
    except EOFError as exc:
        process.join()
        raise RuntimeError(
            f"Tier 0 repetition {run_index} exited without a receipt (exit code {process.exitcode})"
        ) from exc
    finally:
        receiving_connection.close()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(
            f"Tier 0 repetition {run_index} process exited with code {process.exitcode}"
        )
    if not message.get("ok"):
        raise RuntimeError(
            f"Tier 0 repetition {run_index} failed: {message.get('error')}\n"
            f"{message.get('traceback')}"
        )
    return message["run"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _configure_cpu_protocol(protocol: Tier0Protocol) -> list[int]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(protocol.torch_threads)
    os.environ["MKL_NUM_THREADS"] = str(protocol.torch_threads)
    os.environ["OMP_PROC_BIND"] = "TRUE"
    os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
    random.seed(protocol.seed)
    torch.manual_seed(protocol.seed)
    torch.set_num_threads(protocol.torch_threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True

    process = psutil.Process()
    physical_core_count = int(psutil.cpu_count(logical=False) or protocol.torch_threads)
    affinity = select_cpu_affinity(
        process.cpu_affinity(),
        physical_core_count=physical_core_count,
    )
    process.cpu_affinity(affinity)
    if sys.platform == "win32":
        process.nice(psutil.HIGH_PRIORITY_CLASS)
    return affinity


def _resolve_model_snapshot() -> tuple[Path, Any, str]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    print("Resolving pinned Pythia-160M snapshot...", flush=True)
    snapshot_path = Path(
        snapshot_download(
            repo_id=TIER0_MODEL_ID,
            revision=TIER0_MODEL_REVISION,
            allow_patterns=(
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
        )
    )
    selected_files = [
        path
        for path in snapshot_path.iterdir()
        if path.is_file()
        and path.name
        in {
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        }
    ]
    if not any(path.name == "model.safetensors" for path in selected_files):
        raise RuntimeError("Pinned model snapshot is missing model.safetensors")
    model_fingerprint = fingerprint_files(snapshot_path, selected_files)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    return snapshot_path, tokenizer, model_fingerprint


def _tier0_data_cache_path(protocol: Tier0Protocol) -> Path:
    return PROJECT_ROOT / "artifacts" / "tier0" / f"data-{protocol.fingerprint()}.pt"


def _prepare_tier0_data_cache(protocol: Tier0Protocol) -> Path:
    from datasets import load_dataset

    cache_path = _tier0_data_cache_path(protocol)
    if cache_path.exists():
        load_tier0_data_cache(
            cache_path,
            expected_protocol_fingerprint=protocol.fingerprint(),
        )
        return cache_path

    _, tokenizer, _ = _resolve_model_snapshot()

    print("Building pinned WikiText-2 token cache...", flush=True)
    test_split = load_dataset(
        WIKITEXT_ID,
        WIKITEXT_CONFIG,
        revision=WIKITEXT_REVISION,
        split="test",
    )
    train_split = load_dataset(
        WIKITEXT_ID,
        WIKITEXT_CONFIG,
        revision=WIKITEXT_REVISION,
        split="train",
    )
    test_token_ids = tokenize_text_rows(list(test_split["text"]), tokenizer)
    train_token_ids = tokenize_text_rows(list(train_split["text"]), tokenizer)
    ppl_windows = build_ppl_windows(
        test_token_ids,
        target_tokens_per_window=protocol.ppl_target_tokens_per_window,
    )
    if protocol.ppl_max_windows is not None:
        ppl_windows = ppl_windows[: protocol.ppl_max_windows].contiguous()
    probe_windows = build_fixed_windows(
        train_token_ids,
        sample_count=protocol.probe_samples,
        sequence_length=protocol.probe_sequence_length,
        seed=protocol.seed,
    )
    wikitext_sha256 = fingerprint_token_tensor(
        ppl_windows,
        {
            "config": WIKITEXT_CONFIG,
            "dataset": WIKITEXT_ID,
            "revision": WIKITEXT_REVISION,
            "split": "test",
            "target_tokens_per_window": protocol.ppl_target_tokens_per_window,
            "tokenizer_revision": TIER0_MODEL_REVISION,
        },
    )
    probe_sha256 = fingerprint_token_tensor(
        probe_windows,
        {
            "config": WIKITEXT_CONFIG,
            "dataset": WIKITEXT_ID,
            "revision": WIKITEXT_REVISION,
            "sample_count": protocol.probe_samples,
            "seed": protocol.seed,
            "sequence_length": protocol.probe_sequence_length,
            "split": "train",
            "tokenizer_revision": TIER0_MODEL_REVISION,
        },
    )
    write_tier0_data_cache(
        cache_path,
        protocol_fingerprint=protocol.fingerprint(),
        ppl_windows=ppl_windows,
        probe_windows=probe_windows,
        probe_sha256=probe_sha256,
        wikitext_sha256=wikitext_sha256,
    )
    return cache_path


def _prepare_tier0_assets(
    protocol: Tier0Protocol, *, data_cache_path: Path
) -> Tier0Assets:
    snapshot_path, tokenizer, model_fingerprint = _resolve_model_snapshot()
    cached = load_tier0_data_cache(
        data_cache_path,
        expected_protocol_fingerprint=protocol.fingerprint(),
    )
    return Tier0Assets(
        snapshot_path=snapshot_path,
        tokenizer=tokenizer,
        ppl_windows=cached["ppl_windows"],
        probe_windows=cached["probe_windows"],
        model_fingerprint=model_fingerprint,
        probe_sha256=cached["probe_sha256"],
        wikitext_sha256=cached["wikitext_sha256"],
    )


def _wait_for_clean_cpu(protocol: Tier0Protocol) -> list[float]:
    samples = []
    for _ in range(protocol.background_cpu_attempts):
        observed = float(psutil.cpu_percent(interval=protocol.background_cpu_sample_seconds))
        samples.append(observed)
        if observed <= protocol.max_background_cpu_percent:
            return samples
    raise RuntimeError(
        "CPU load remained above "
        f"{protocol.max_background_cpu_percent:.1f}% across samples {samples}; refusing a dirty measurement"
    )


def _evaluate_tier0_once(
    *,
    assets: Tier0Assets,
    protocol: Tier0Protocol,
    run_index: int,
    cpu_affinity: list[int],
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    if protocol.cooldown_seconds > 0:
        print(
            f"Cooling CPU for {protocol.cooldown_seconds:.0f} seconds before repetition {run_index}...",
            flush=True,
        )
        time.sleep(protocol.cooldown_seconds)
    background_cpu_samples = _wait_for_clean_cpu(protocol)
    gc.collect()
    started_at = _utc_now()
    started_clock = time.perf_counter()
    memory_checkpoints = {"before_model_load": capture_memory_checkpoint()}
    with nullcontext():
        model = AutoModelForCausalLM.from_pretrained(
            assets.snapshot_path,
            local_files_only=True,
            dtype=torch.float32,
        )
        model.to("cpu")
        model.eval()
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        memory_checkpoints["after_model_load"] = capture_memory_checkpoint()
        perplexity, ppl_target_tokens = evaluate_perplexity(
            model,
            assets.ppl_windows,
            batch_size=protocol.ppl_batch_size,
        )
        memory_checkpoints["after_perplexity"] = capture_memory_checkpoint()
        kl_divergence = evaluate_kl(
            model,
            model,
            assets.probe_windows,
            batch_size=protocol.ppl_batch_size,
        )
        memory_checkpoints["after_kl"] = capture_memory_checkpoint()
        prompt = assets.probe_windows[:1, : protocol.decode_prompt_tokens]
        tok_per_s, decode_rates = measure_decode_throughput(
            model,
            prompt,
            new_tokens=protocol.decode_new_tokens,
            warmups=protocol.decode_warmups,
            repetitions=protocol.decode_repetitions,
            generation_kwargs={
                "eos_token_id": None,
                "pad_token_id": assets.tokenizer.eos_token_id,
            },
        )
        memory_checkpoints["after_decode"] = capture_memory_checkpoint()
    peak_working_set_bytes, peak_private_bytes = current_process_tree_native_peaks()
    elapsed_seconds = time.perf_counter() - started_clock
    finished_at = _utc_now()
    del model
    gc.collect()
    return {
        "metrics": {
            "perplexity": perplexity,
            "kl_divergence": kl_divergence,
            "tok_per_s": tok_per_s,
            "peak_ram_bytes": select_peak_ram_bytes(
                protocol,
                peak_working_set_bytes=peak_working_set_bytes,
                peak_private_bytes=peak_private_bytes,
            ),
        },
        "details": {
            "background_cpu_samples_percent": background_cpu_samples,
            "cpu_affinity": cpu_affinity,
            "decode_rates_tok_per_s": decode_rates,
            "elapsed_seconds": elapsed_seconds,
            "finished_at_utc": finished_at,
            "memory_checkpoints": memory_checkpoints,
            "parameter_count": parameter_count,
            "peak_private_bytes": peak_private_bytes,
            "peak_working_set_bytes": peak_working_set_bytes,
            "ppl_target_tokens": ppl_target_tokens,
            "started_at_utc": started_at,
        },
    }


def evaluate_perplexity(model: Any, windows: torch.Tensor, *, batch_size: int) -> tuple[float, int]:
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError("Perplexity windows must be a two-dimensional token tensor")
    if batch_size <= 0:
        raise ValueError("Perplexity batch size must be positive")

    total_nll = 0.0
    total_targets = 0
    with torch.inference_mode():
        for start in range(0, windows.shape[0], batch_size):
            input_ids = windows[start : start + batch_size]
            attention_mask = torch.ones_like(input_ids)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            batch_nll, batch_targets = causal_nll_sum(logits, input_ids, attention_mask)
            total_nll += batch_nll
            total_targets += batch_targets
            del logits
    return perplexity_from_nll(total_nll, total_targets), total_targets


def evaluate_kl(
    reference_model: Any,
    candidate_model: Any,
    windows: torch.Tensor,
    *,
    batch_size: int,
) -> float:
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError("KL windows must be a two-dimensional token tensor")
    if batch_size <= 0:
        raise ValueError("KL batch size must be positive")

    weighted_kl = 0.0
    token_count = 0
    with torch.inference_mode():
        for start in range(0, windows.shape[0], batch_size):
            input_ids = windows[start : start + batch_size]
            attention_mask = torch.ones_like(input_ids)
            reference = reference_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits[:, :-1, :]
            candidate = candidate_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits[:, :-1, :]
            token_mask = attention_mask[:, 1:].bool()
            batch_tokens = int(token_mask.sum().item())
            weighted_kl += mean_kl_divergence(reference, candidate, token_mask) * batch_tokens
            token_count += batch_tokens
            del reference, candidate
    if token_count == 0:
        raise ValueError("KL probe has no target tokens")
    return max(0.0, weighted_kl / token_count)


def measure_decode_throughput(
    model: Any,
    prompt: torch.Tensor,
    *,
    new_tokens: int,
    warmups: int,
    repetitions: int,
    clock: Any = time.perf_counter,
    generation_kwargs: dict[str, Any] | None = None,
) -> tuple[float, list[float]]:
    if prompt.ndim != 2 or prompt.shape[0] != 1:
        raise ValueError("Decode prompt must have shape [1, tokens]")
    if new_tokens <= 0 or warmups < 0 or repetitions <= 0:
        raise ValueError("Decode benchmark counts are invalid")

    kwargs = dict(generation_kwargs or {})
    attention_mask = torch.ones_like(prompt)

    def generate_once() -> torch.Tensor:
        output = model.generate(
            input_ids=prompt,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            do_sample=False,
            use_cache=True,
            **kwargs,
        )
        if output.shape[1] - prompt.shape[1] != new_tokens:
            raise RuntimeError("Decode benchmark stopped before producing the fixed token count")
        return output

    rates = []
    total_elapsed = 0.0
    with torch.inference_mode():
        for _ in range(warmups):
            generate_once()
        for _ in range(repetitions):
            started = clock()
            generate_once()
            elapsed = clock() - started
            if elapsed <= 0:
                raise RuntimeError("Decode benchmark clock did not advance")
            total_elapsed += elapsed
            rates.append(new_tokens / elapsed)
    return float((new_tokens * repetitions) / total_elapsed), rates


if __name__ == "__main__":
    raise SystemExit(main())
