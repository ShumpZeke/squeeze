from squeeze.verify.tier0 import verify_tier0_report


def stable_report() -> dict:
    common = {
        "device": "cpu",
        "model_fingerprint": "model-sha",
        "protocol_fingerprint": "protocol-sha",
        "probe_sha256": "probe-sha",
        "wikitext_sha256": "wikitext-sha",
    }
    return {
        "schema_version": 1,
        "tier": 0,
        "runs": [
            {
                **common,
                "metrics": {
                    "perplexity": 10.0,
                    "kl_divergence": 0.0,
                    "tok_per_s": 20.0,
                    "peak_ram_bytes": 1_000_000_000,
                },
            },
            {
                **common,
                "metrics": {
                    "perplexity": 10.1,
                    "kl_divergence": 0.0,
                    "tok_per_s": 20.2,
                    "peak_ram_bytes": 1_005_000_000,
                },
            },
        ],
    }


def test_stable_cpu_report_passes() -> None:
    assert verify_tier0_report(stable_report(), max_relative_drift=0.02)["passed"] is True
