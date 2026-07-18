from dataclasses import replace
import json
from types import SimpleNamespace
import weakref

import pytest
import torch

import squeeze.eval.tier0 as tier0_module
from squeeze.eval.tier0 import (
    Tier0Protocol,
    build_parser,
    fingerprint_files,
    load_tier0_data_cache,
    evaluate_kl,
    evaluate_perplexity,
    measure_decode_throughput,
    select_cpu_affinity,
    select_peak_ram_bytes,
    tokenize_text_rows,
    validate_tier0_request,
    write_json_atomic,
    write_tier0_data_cache,
)


def test_protocol_fingerprint_changes_with_thread_count() -> None:
    protocol = Tier0Protocol()

    assert protocol.fingerprint() != replace(protocol, torch_threads=protocol.torch_threads + 1).fingerprint()


def test_windows_peak_ram_uses_private_commit_not_working_set() -> None:
    protocol = Tier0Protocol()

    assert protocol.memory_metric == "windows-native-peak-private-commit-bytes"
    assert select_peak_ram_bytes(
        protocol,
        peak_working_set_bytes=1_500,
        peak_private_bytes=2_500,
    ) == 2_500


def test_affinity_uses_one_logical_cpu_per_physical_core() -> None:
    assert select_cpu_affinity(list(range(12)), physical_core_count=6) == [0, 2, 4, 6, 8, 10]
    assert select_cpu_affinity([0, 1, 2, 3], physical_core_count=4) == [0, 1, 2, 3]


def test_smoke_protocol_bounds_the_real_entry_point() -> None:
    protocol = Tier0Protocol.smoke_test()

    assert protocol.smoke is True
    assert protocol.ppl_max_windows == 10
    assert protocol.probe_samples == 10
    assert protocol.decode_new_tokens == 50


def test_full_protocol_uses_steady_state_decode_sample() -> None:
    protocol = Tier0Protocol()

    assert protocol.conditioning_repetitions >= 2
    assert protocol.decode_new_tokens >= 512
    assert protocol.decode_warmups >= 2
    assert protocol.decode_repetitions >= 11
    assert protocol.decode_aggregation == "total-tokens-over-total-seconds"
    assert protocol.cooldown_seconds >= 60.0
    assert Tier0Protocol.smoke_test().conditioning_repetitions == 0
    assert Tier0Protocol.smoke_test().cooldown_seconds == 0.0


def test_perplexity_evaluator_aggregates_all_target_tokens() -> None:
    class UniformModel:
        def __call__(self, *, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 2)))

    windows = torch.tensor([[0, 1, 0], [1, 0, 1]])

    assert evaluate_perplexity(UniformModel(), windows, batch_size=1) == pytest.approx((2.0, 4))


def test_perplexity_releases_batch_logits_before_next_forward() -> None:
    class LifetimeCheckingModel:
        def __init__(self) -> None:
            self.previous_logits = None

        def __call__(self, *, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
            if self.previous_logits is not None:
                assert self.previous_logits() is None
            logits = torch.zeros((*input_ids.shape, 2))
            self.previous_logits = weakref.ref(logits)
            return SimpleNamespace(logits=logits)

    evaluate_perplexity(
        LifetimeCheckingModel(),
        torch.tensor([[0, 1, 0], [1, 0, 1]]),
        batch_size=1,
    )


def test_kl_evaluator_is_batch_size_invariant() -> None:
    class ConstantModel:
        def __init__(self, logits: tuple[float, float]) -> None:
            self.logits = torch.tensor(logits)

        def __call__(self, *, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
            return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, 2))

    windows = torch.tensor([[0, 1, 0], [1, 0, 1]])
    reference = ConstantModel((0.0, 0.0))
    candidate = ConstantModel((1.0, -1.0))

    assert evaluate_kl(reference, candidate, windows, batch_size=1) == pytest.approx(
        evaluate_kl(reference, candidate, windows, batch_size=2)
    )


def test_kl_releases_batch_logits_before_next_forward() -> None:
    class LifetimeCheckingModel:
        def __init__(self) -> None:
            self.previous_logits = None

        def __call__(self, *, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
            if self.previous_logits is not None:
                assert self.previous_logits() is None
            logits = torch.zeros((*input_ids.shape, 2))
            self.previous_logits = weakref.ref(logits)
            return SimpleNamespace(logits=logits)

    evaluate_kl(
        LifetimeCheckingModel(),
        LifetimeCheckingModel(),
        torch.tensor([[0, 1, 0], [1, 0, 1]]),
        batch_size=1,
    )


def test_decode_throughput_uses_total_tokens_over_total_timed_seconds() -> None:
    class FakeGenerator:
        def generate(self, *, input_ids: torch.Tensor, max_new_tokens: int, **_: object) -> torch.Tensor:
            return torch.zeros((1, input_ids.shape[1] + max_new_tokens), dtype=torch.long)

    times = iter((0.0, 2.0, 2.0, 3.0, 3.0, 7.0))

    assert measure_decode_throughput(
        FakeGenerator(),
        torch.tensor([[1, 2]]),
        new_tokens=10,
        warmups=1,
        repetitions=3,
        clock=lambda: next(times),
    )[0] == pytest.approx(30.0 / 7.0)


def test_tier0_rejects_unapproved_model_before_loading() -> None:
    with pytest.raises(ValueError, match="Tier 0 model"):
        validate_tier0_request(model_id="meta-llama/Llama-3.2-3B", device="cpu", repetitions=2)


def test_cli_parser_preserves_frozen_tier0_contract() -> None:
    args = build_parser().parse_args(
        [
            "--model",
            "EleutherAI/pythia-160m",
            "--device",
            "cpu",
            "--repetitions",
            "2",
            "--output",
            "reports/tier0.json",
        ]
    )

    assert args.model == "EleutherAI/pythia-160m"
    assert args.device == "cpu"
    assert args.repetitions == 2
    assert args.output.as_posix() == "reports/tier0.json"


def test_report_writer_atomically_creates_parent(tmp_path) -> None:
    output = tmp_path / "nested" / "tier0.json"

    write_json_atomic(output, {"schema_version": 1, "runs": [{"run_index": 1}]})

    assert json.loads(output.read_text(encoding="utf-8"))["runs"][0]["run_index"] == 1
    assert list(output.parent.glob("*.tmp")) == []


def test_text_rows_are_tokenized_without_implicit_special_tokens() -> None:
    calls = []

    class RecordingTokenizer:
        def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
            calls.append((text, kwargs))
            return {"input_ids": [4, 5, 6]}

    assert tokenize_text_rows(["alpha", "", "beta"], RecordingTokenizer()) == [4, 5, 6]
    assert calls == [
        (
            "alpha\n\n\n\nbeta",
            {"add_special_tokens": False, "return_attention_mask": False},
        )
    ]


def test_file_fingerprint_is_order_invariant_and_content_sensitive(tmp_path) -> None:
    (tmp_path / "a.bin").write_bytes(b"first")
    (tmp_path / "b.bin").write_bytes(b"second")

    original = fingerprint_files(tmp_path, [tmp_path / "b.bin", tmp_path / "a.bin"])
    assert original == fingerprint_files(tmp_path, [tmp_path / "a.bin", tmp_path / "b.bin"])

    (tmp_path / "b.bin").write_bytes(b"changed")
    assert original != fingerprint_files(tmp_path, [tmp_path / "a.bin", tmp_path / "b.bin"])


def test_tier0_data_cache_round_trips_only_for_matching_protocol(tmp_path) -> None:
    path = tmp_path / "data.pt"
    ppl_windows = torch.tensor([[1, 2, 3], [3, 4, 5]])
    probe_windows = torch.tensor([[8, 9]])
    write_tier0_data_cache(
        path,
        protocol_fingerprint="protocol-a",
        ppl_windows=ppl_windows,
        probe_windows=probe_windows,
        probe_sha256="probe-report-sha",
        wikitext_sha256="wiki-report-sha",
    )

    cached = load_tier0_data_cache(path, expected_protocol_fingerprint="protocol-a")
    assert torch.equal(cached["ppl_windows"], ppl_windows)
    assert torch.equal(cached["probe_windows"], probe_windows)
    assert list(tmp_path.glob("*.tmp")) == []

    with pytest.raises(ValueError, match="protocol fingerprint"):
        load_tier0_data_cache(path, expected_protocol_fingerprint="protocol-b")


def test_main_writes_the_runner_report(monkeypatch, tmp_path) -> None:
    output = tmp_path / "tier0.json"
    expected = {"schema_version": 1, "tier": 0, "runs": [{"run_index": 1}]}
    monkeypatch.setattr(tier0_module, "run_tier0", lambda **_: expected)

    exit_code = tier0_module.main(
        [
            "--model",
            "EleutherAI/pythia-160m",
            "--device",
            "cpu",
            "--repetitions",
            "2",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8")) == expected


def test_runner_builds_two_complete_identity_bound_runs(monkeypatch) -> None:
    calls = []

    def isolated_run(
        *, protocol: Tier0Protocol, run_index: int, data_cache_path
    ) -> dict:
        calls.append((protocol.fingerprint(), run_index, str(data_cache_path)))
        return {
            "run_index": run_index,
            "device": "cpu",
            "model_fingerprint": "model-sha",
            "protocol_fingerprint": protocol.fingerprint(),
            "probe_sha256": "probe-sha",
            "wikitext_sha256": "wikitext-sha",
            "metrics": {
                "perplexity": 10.0,
                "kl_divergence": 0.0,
                "tok_per_s": 20.0,
                "peak_ram_bytes": 1_000_000,
            },
            "details": {
                "cpu_affinity": [0, 1],
                "run_index_seen": run_index,
                "snapshot_path": "model-cache",
            },
        }

    monkeypatch.setattr(tier0_module, "_run_tier0_subprocess", isolated_run, raising=False)
    monkeypatch.setattr(
        tier0_module,
        "_prepare_tier0_data_cache",
        lambda _: "protocol-cache.pt",
        raising=False,
    )
    monkeypatch.setattr(
        tier0_module,
        "_prepare_tier0_assets",
        lambda _: pytest.fail("parent process must not retain evaluator assets"),
    )

    report = tier0_module.run_tier0(
        model_id="EleutherAI/pythia-160m",
        device="cpu",
        repetitions=2,
    )

    assert report["schema_version"] == 1
    assert report["tier"] == 0
    assert [run["run_index"] for run in report["runs"]] == [1, 2]
    assert {run["model_fingerprint"] for run in report["runs"]} == {"model-sha"}
    assert {run["protocol_fingerprint"] for run in report["runs"]} == {
        Tier0Protocol().fingerprint()
    }
    assert report["runs"][1]["details"]["run_index_seen"] == 2
    assert [run_index for _, run_index, _ in calls] == [-1, 0, 1, 2]
    assert {cache for _, _, cache in calls} == {"protocol-cache.pt"}
