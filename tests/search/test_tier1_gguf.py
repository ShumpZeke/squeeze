import json

import pytest

from squeeze.search.tier1_gguf import (
    GGUFSchedule,
    build_protection_schedules,
    compute_candidate_fitness,
    parse_bench_output,
    parse_perplexity_output,
)


def test_protection_search_is_deterministic_and_non_uniform() -> None:
    schedules = build_protection_schedules(block_count=12)

    assert len(schedules) == 12
    assert len({schedule.fingerprint() for schedule in schedules}) == 12
    assert schedules[8].protected_block == 8
    assert all(schedule.is_non_uniform for schedule in schedules)
    assert schedules[8].quantize_arguments() == (
        "--output-tensor-type",
        "q8_0",
        "--tensor-type",
        r"^blk\.8\.=q8_0",
        "Q5_K_M",
    )


def test_schedule_rejects_a_uniform_override() -> None:
    with pytest.raises(ValueError, match="non-uniform"):
        GGUFSchedule(
            base_quant="Q5_K",
            output_quant="q5_k",
            protected_block=8,
            protected_quant="q5_k",
        )


def test_parse_perplexity_output_extracts_hard_gate_metrics() -> None:
    output = """
Mean PPL(Q)                   :  95.919484 +/-   5.043752
Mean PPL(base)                :  90.636109 +/-   4.771118
Mean PPL(Q)/PPL(base)         :   1.058292 +/-   0.006380
Mean PPL(Q)-PPL(base)         :   5.283375 +/-   0.624709
Mean    KLD:   0.055342 +/-   0.000669
Maximum KLD:   0.641728
Same top p: 83.088 +/- 0.587 %
"""

    parsed = parse_perplexity_output(output)

    assert parsed == {
        "perplexity": 95.919484,
        "reference_perplexity": 90.636109,
        "perplexity_ratio": 1.058292,
        "perplexity_degradation_percent": pytest.approx(5.8292),
        "kl_divergence": 0.055342,
        "maximum_kl_divergence": 0.641728,
        "same_top_probability_percent": 83.088,
    }


def test_parse_perplexity_output_fails_closed_when_semantics_are_missing() -> None:
    with pytest.raises(ValueError, match="missing"):
        parse_perplexity_output("Mean PPL(Q): 95.0")


def test_parse_bench_output_selects_decode_record() -> None:
    output = json.dumps(
        [
            {"n_prompt": 128, "n_gen": 0, "avg_ts": 500.0},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 348.745457},
        ]
    )

    assert parse_bench_output(output) == {
        "decode_tok_per_s": 348.745457,
        "decode_tokens": 128,
    }


def test_candidate_fitness_enforces_perplexity_runtime_and_ram_hard_gates() -> None:
    accepted = compute_candidate_fitness(
        source_bytes=326_665_632,
        artifact_bytes=133_659_584,
        candidate_tok_per_s=348.7,
        reference_tok_per_s=250.0,
        kl_divergence=0.055342,
        candidate_perplexity=95.919484,
        reference_perplexity=90.636109,
        peak_ram_bytes=800_000_000,
        max_peak_ram_bytes=8_589_934_592,
        runtime_valid=True,
    )
    rejected = compute_candidate_fitness(
        source_bytes=326_665_632,
        artifact_bytes=100_000_000,
        candidate_tok_per_s=400.0,
        reference_tok_per_s=250.0,
        kl_divergence=0.01,
        candidate_perplexity=101.0,
        reference_perplexity=90.0,
        peak_ram_bytes=9_000_000_000,
        max_peak_ram_bytes=8_589_934_592,
        runtime_valid=False,
    )

    assert accepted["hard_rejected"] is False
    assert accepted["fitness"] != "-inf"
    assert rejected["fitness"] == "-inf"
    assert rejected["hard_rejected"] is True
    assert rejected["rejection_reasons"] == [
        "runtime-validation-failed",
        "peak-ram-budget-exceeded",
        "perplexity-degradation-over-10-percent",
    ]
