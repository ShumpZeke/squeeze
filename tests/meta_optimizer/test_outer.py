import json
from pathlib import Path

import pytest

from squeeze.search.tier1 import INT4_128, INT4_256, build_schedule, pythia_weight_layout
from squeeze.meta_optimizer.outer import (
    TokenizerContract,
    _fp16_equivalent_source_receipt,
    _verify_shared_tokenizer,
    compare_outer_results,
    load_outer_config,
    select_collection_schedules,
    select_frozen_schedules,
    summarize_outer_collection,
)


def _schedule(spec):
    return build_schedule({path: spec for path in pythia_weight_layout()})


def _evaluation(arm: str, fitness: float, schedule) -> dict:
    return {
        "arm": arm,
        "schedule_fingerprint": schedule.fingerprint(),
        "schedule": schedule.canonical_dict(),
        "metrics": {"fitness": fitness},
    }


def test_fp16_equivalent_source_receipt_normalizes_float_storage(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    source = snapshot / "model.safetensors"
    save_file(
        {
            "float_weights": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "byte_metadata": torch.tensor([1, 2, 3], dtype=torch.uint8),
        },
        source,
    )

    receipt = _fp16_equivalent_source_receipt(snapshot, project_root=tmp_path)

    assert receipt["size_reference"] == "fp16-equivalent-tensor-bytes"
    assert receipt["bytes"] == (6 * 2) + (3 * 1)
    assert receipt["tensor_count"] == 2
    assert receipt["elements_by_dtype"] == {"F32": 6, "U8": 3}
    assert receipt["normalized_bytes_by_dtype"] == {"F32": 12, "U8": 3}
    assert receipt["actual_file"]["path"] == "snapshot/model.safetensors"
    assert receipt["actual_file"]["bytes"] == source.stat().st_size
    assert len(receipt["actual_file"]["sha256"]) == 64


def test_outer_config_requires_two_pinned_unseen_revisions(tmp_path: Path) -> None:
    path = tmp_path / "outer.toml"
    path.write_text(
        """
schema_version = 1
tier1_config_path = "tier1.toml"
active_report_path = "active.json"
output_path = "outer.json"
repeats = 3

[tokenizer]
tokenizer_json_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
special_tokens_map_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
tokenizer_config_semantic_sha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
ignored_config_fields = ["special_tokens_map_file"]

[[outer_models]]
label = "step50000"
branch = "step50000"
revision = "3085a4c2797db9241b08d20aafc033f9aede42dd"

[[outer_models]]
label = "step100000"
branch = "step100000"
revision = "c507d0e63f5a7a833b1b1866116a04cc3e74dc70"
""".strip(),
        encoding="utf-8",
    )

    config = load_outer_config(path)

    assert config.repeats == 3
    assert [model.label for model in config.outer_models] == ["step50000", "step100000"]
    assert config.outer_models[0].revision == "3085a4c2797db9241b08d20aafc033f9aede42dd"
    assert config.tokenizer.ignored_config_fields == ("special_tokens_map_file",)


def test_outer_config_rejects_mutable_or_duplicate_revisions(tmp_path: Path) -> None:
    path = tmp_path / "outer.toml"
    path.write_text(
        """
schema_version = 1
tier1_config_path = "tier1.toml"
active_report_path = "active.json"
output_path = "outer.json"
repeats = 3

[tokenizer]
tokenizer_json_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
special_tokens_map_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
tokenizer_config_semantic_sha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
ignored_config_fields = ["special_tokens_map_file"]

[[outer_models]]
label = "one"
branch = "step50000"
revision = "main"

[[outer_models]]
label = "two"
branch = "step100000"
revision = "main"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="immutable"):
        load_outer_config(path)


def test_shared_tokenizer_accepts_only_pinned_metadata_path_drift(tmp_path: Path) -> None:
    source = tmp_path / "source"
    outer = tmp_path / "outer"
    source.mkdir()
    outer.mkdir()
    tokenizer_bytes = b'{"model":{"vocab":{"hello":0}}}'
    special_bytes = b'{"eos_token":"<|endoftext|>"}'
    source_config = {"tokenizer_class": "GPTNeoXTokenizer", "special_tokens_map_file": "/old/path"}
    outer_config = {"tokenizer_class": "GPTNeoXTokenizer", "special_tokens_map_file": "/new/path"}
    for root, config in ((source, source_config), (outer, outer_config)):
        (root / "tokenizer.json").write_bytes(tokenizer_bytes)
        (root / "special_tokens_map.json").write_bytes(special_bytes)
        (root / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")

    from squeeze.baselines.manifest import content_sha256
    from squeeze.baselines.onnx_artifacts import sha256_file

    contract = TokenizerContract(
        tokenizer_json_sha256=sha256_file(source / "tokenizer.json"),
        special_tokens_map_sha256=sha256_file(source / "special_tokens_map.json"),
        tokenizer_config_semantic_sha256=content_sha256(
            {"tokenizer_class": "GPTNeoXTokenizer"}
        ),
        ignored_config_fields=("special_tokens_map_file",),
    )

    receipt = _verify_shared_tokenizer(outer, source, contract)

    assert receipt["semantic_match"] is True
    assert receipt["ignored_config_fields"] == ["special_tokens_map_file"]

    (outer / "tokenizer.json").write_bytes(b"different")
    with pytest.raises(ValueError, match="tokenizer.json"):
        _verify_shared_tokenizer(outer, source, contract)


def test_outer_schedule_selection_is_frozen_from_inner_reports() -> None:
    learned_low = _schedule(INT4_128)
    learned_best = _schedule(INT4_256)
    random_best = build_schedule(
        {
            path: (INT4_128 if index == 0 else INT4_256)
            for index, path in enumerate(pythia_weight_layout())
        }
    )
    llm_best = build_schedule(
        {
            path: (INT4_128 if index == 1 else INT4_256)
            for index, path in enumerate(pythia_weight_layout())
        }
    )
    active = {
        "evaluations": [
            _evaluation("learned", 0.7, learned_low),
            _evaluation("learned", 0.9, learned_best),
            _evaluation("matched-random", 0.8, random_best),
        ]
    }
    source = {"evaluations": [_evaluation("local-llm", 0.75, llm_best)]}

    selected = select_frozen_schedules(active, source)

    assert [item["role"] for item in selected] == ["learned", "matched-random", "local-llm"]
    assert selected[0]["source_schedule_fingerprint"] == learned_best.fingerprint()
    assert selected[1]["source_schedule_fingerprint"] == random_best.fingerprint()
    assert selected[2]["source_schedule_fingerprint"] == llm_best.fingerprint()


def test_outer_collection_freezes_every_active_evaluation_with_unique_roles() -> None:
    first = _schedule(INT4_128)
    second = _schedule(INT4_256)
    third = build_schedule(
        {
            path: (INT4_128 if index == 0 else INT4_256)
            for index, path in enumerate(pythia_weight_layout())
        }
    )
    active = {
        "evaluations": [
            _evaluation("learned", 0.9, first),
            _evaluation("learned", 0.8, second),
            _evaluation("matched-random", 0.7, third),
        ]
    }

    selected = select_collection_schedules(active)

    assert len(selected) == 3
    assert len({item["role"] for item in selected}) == 3
    assert [item["source_arm"] for item in selected] == [
        "learned",
        "learned",
        "matched-random",
    ]
    assert selected[0]["source_schedule_fingerprint"] == first.fingerprint()


def test_outer_collection_summary_requires_same_candidates_on_every_revision() -> None:
    revisions = [
        {
            "label": label,
            "candidates": [
                {"role": "candidate-00", "summary": {"median_fitness": 0.9}},
                {"role": "candidate-01", "summary": {"median_fitness": 0.8}},
            ],
        }
        for label in ("step50000", "step100000")
    ]

    summary = summarize_outer_collection(revisions)

    assert summary == {
        "accepted": False,
        "status": "outer-collection-complete",
        "revisions_tested": 2,
        "candidates_per_revision": 2,
        "candidate_revision_observations": 4,
    }

    revisions[1]["candidates"].pop()
    with pytest.raises(ValueError, match="same candidates"):
        summarize_outer_collection(revisions)


def test_outer_comparison_requires_strict_win_on_every_revision() -> None:
    revisions = (
            {
                "label": "step50000",
                "candidates": [
                    {"role": "learned", "summary": {"median_fitness": 0.9}},
                    {"role": "matched-random", "summary": {"median_fitness": 0.8}},
                    {"role": "local-llm", "summary": {"median_fitness": 0.7}},
                ],
            },
            {
                "label": "step100000",
                "candidates": [
                    {"role": "learned", "summary": {"median_fitness": 1.0}},
                    {"role": "matched-random", "summary": {"median_fitness": 0.95}},
                    {"role": "local-llm", "summary": {"median_fitness": 0.85}},
                ],
            },
        )
    passing = compare_outer_results(revisions)
    assert passing["accepted"] is True
    assert passing["revisions_won"] == 2
    assert passing["minimum_margin"] == pytest.approx(0.05)

    failing_revision = {
        "label": "step100000",
        "candidates": [
            {"role": "learned", "summary": {"median_fitness": 0.95}},
            {"role": "matched-random", "summary": {"median_fitness": 0.95}},
            {"role": "local-llm", "summary": {"median_fitness": 0.85}},
        ],
    }
    failed = compare_outer_results((revisions[0], failing_revision))
    assert failed["accepted"] is False
    assert failed["status"] == "outer-transfer-not-proven"
