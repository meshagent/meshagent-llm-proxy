from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from meshagent.llm_proxy.pricing import is_pricing_available, pricing, preprocess


@pytest.mark.parametrize(
    "model,input_price,cached_price,output_price",
    [
        ("gpt-6.3-astra", 8.00, 0.40, 40.00),
        ("gpt-6.2-astra", 8.00, 0.40, 40.00),
        ("gpt-6.2-sol", 2.00, 0.10, 10.00),
        ("gpt-6.1-sol", 2.00, 0.10, 10.00),
        ("gpt-6.1-terra", 1.00, 0.05, 5.00),
        ("gpt-6-astra", 10.00, 1.00, 50.00),
        ("gpt-6-sol", 2.00, 0.20, 10.00),
        ("gpt-6-luna", 0.10, 0.01, 0.50),
    ],
)
@pytest.mark.parametrize("tier,multiplier", [(None, 1), ("flex", 0.5), ("fast", 2)])
@pytest.mark.parametrize("total_input", [272_000, 272_001])
def test_gpt_6_billing_tiers(
    model, input_price, cached_price, output_price, tier, multiplier, total_input
):
    # Source: https://developers.openai.com/api/docs/pricing
    if model.startswith(("gpt-6.2-", "gpt-6.3-")) and tier == "flex":
        assert not is_pricing_available(
            provider="openai", model=model, service_tier=tier
        )
        return

    tokens = preprocess(
        provider="openai",
        model=model,
        service_tier=tier,
        usage={
            "input_tokens": total_input,
            "input_tokens_details": {
                "cached_tokens": 100_000,
                "cache_write_tokens": 50_000,
            },
            "output_tokens": 1_000,
        },
    )
    assert tokens is not None
    assert is_pricing_available(provider="openai", model=model, service_tier=tier)
    input_multiplier = 2 if total_input > 272_000 else 1
    output_multiplier = 1.5 if total_input > 272_000 else 1
    expected = (
        (
            (total_input - 150_000) * input_price * input_multiplier
            + 100_000 * cached_price * input_multiplier
            + 50_000 * input_price * 1.25 * input_multiplier
            + 1_000 * output_price * output_multiplier
        )
        * multiplier
        / 1_000_000
    )
    assert sum(
        quantity * pricing["openai"][model][key] for key, quantity in tokens.items()
    ) == pytest.approx(expected)


@pytest.mark.parametrize("tier", ["fast", "priority"])
def test_gpt_6_3_astra_prices_cache_lifetimes_without_double_counting(tier):
    model = "gpt-6.3-astra"
    assert not is_pricing_available(
        provider="openai", model=model, service_tier="ultrafast"
    )
    tokens = preprocess(
        provider="openai",
        model=model,
        service_tier=tier,
        usage={
            "input_tokens": 300_000,
            "input_tokens_details": {
                "cached_tokens": 200_000,
                "cache_write_tokens": 100_000,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 60_000,
                    "ttl_12h_tokens": 40_000,
                },
            },
            "output_tokens": 1_000,
        },
    )
    assert tokens == {
        "cached_tokens_priority_long": 200_000,
        "cache_write_tokens_priority_long": 60_000,
        "cache_write_tokens_12h_priority_long": 40_000,
        "output_tokens_priority_long": 1_000,
    }
    assert sum(
        qty * pricing["openai"][model][key] for key, qty in tokens.items()
    ) == pytest.approx(6.04)


def test_gpt_6_3_astra_audio_counts_toward_long_context_at_input_rates():
    model = "gpt-6.3-astra"
    tokens = preprocess(
        provider="openai",
        model=model,
        usage={
            "input_tokens": 273_000,
            "input_tokens_details": {
                "text_tokens": 270_000,
                "audio_tokens": 3_000,
                "cached_tokens": 1_000,
                "cached_tokens_details": {"audio_tokens": 1_000},
            },
            "output_tokens": 100,
        },
    )
    assert tokens == {
        "input_tokens_long": 270_000,
        "audio_input_tokens_long": 2_000,
        "audio_cached_tokens_long": 1_000,
        "output_tokens_long": 100,
    }
    assert sum(
        qty * pricing["openai"][model][key] for key, qty in tokens.items()
    ) == pytest.approx(4.3588)


@pytest.mark.parametrize("cache_details", [{}, {"audio_tokens": 4_000}])
def test_astra_cache_reads_and_writes_can_span_audio(cache_details):
    model = "gpt-6.3-astra"
    tokens = preprocess(
        provider="openai",
        model=model,
        usage={
            "input_tokens": 10_000,
            "input_tokens_details": {
                "audio_tokens": 9_000,
                "cached_tokens": 4_000,
                "cached_tokens_details": cache_details,
                "cache_write_tokens": 5_000,
                "cache_write_tokens_details": {"ttl_12h_tokens": 5_000},
            },
        },
    )
    assert tokens is not None
    assert sum(tokens.values()) == 10_000
    assert tokens["audio_input_tokens"] == 1_000
    assert tokens["cache_write_tokens_12h"] == 5_000
    assert sum(
        qty * pricing["openai"][model][key] for key, qty in tokens.items()
    ) == pytest.approx(0.1096)


@pytest.mark.parametrize(
    "model,input_price,cached_price,output_price,writes",
    [
        ("gpt-6.3-astra-healthcare", 8, 0.4, 40, True),
        ("gpt-6.2-astra-healthcare", 8, 0.4, 40, True),
        ("gpt-6.2-sol-healthcare", 2, 0.1, 10, True),
        ("gpt-6.1-sol-healthcare", 2, 0.1, 10, False),
        ("gpt-6.1-terra-healthcare", 1, 0.05, 5, True),
        ("gpt-6-astra-healthcare", 10, 1, 50, False),
        ("gpt-6-luna-healthcare", 0.1, 0.01, 0.5, True),
        ("gpt-6.2-astra-law", 8, 0.4, 40, True),
        ("gpt-6-astra-law", 10, 1, 50, False),
        ("gpt-6-rosalind", 10, 1, 50, True),
        ("gpt-6-cyber", 20, 2, 100, True),
    ],
)
def test_specialized_openai_models(
    model, input_price, cached_price, output_price, writes
):
    rates = pricing["openai"][model]
    assert is_pricing_available(
        provider="openai", model=model, service_tier="fast"
    ) == model.endswith("-healthcare")
    for tier in ("flex", "ultrafast"):
        assert not is_pricing_available(
            provider="openai", model=model, service_tier=tier
        )
    assert ("cache_write_tokens" in rates) == writes
    if writes:
        assert rates["cache_write_tokens_12h"] == pytest.approx(
            2.5 * input_price / 1_000_000
        )
    tokens = preprocess(
        provider="openai",
        model=model,
        usage={
            "input_tokens": 300_000,
            "input_tokens_details": {"cached_tokens": 100_000},
            "output_tokens": 1_000,
        },
    )
    assert tokens == {
        "input_tokens_long": 200_000,
        "cached_tokens_long": 100_000,
        "output_tokens_long": 1_000,
    }
    assert sum(qty * rates[key] for key, qty in tokens.items()) == pytest.approx(
        (400_000 * input_price + 200_000 * cached_price + 1_500 * output_price)
        / 1_000_000
    )


@pytest.mark.parametrize(
    "model,input_price,cached_price,output_price",
    [
        ("gpt-rosalind-research", 5, 0.5, 25),
        ("gpt-rosalind-discovery", 5, 0.5, 25),
        ("gpt-5.5-cyber-preview", 12.5, 1.25, 75),
        ("chat-latest", 5, 0.5, 30),
        ("gpt-5-search-api", 1.25, 0.125, 10),
    ],
)
def test_standard_only_openai_prices(model, input_price, cached_price, output_price):
    assert pricing["openai"][model] == pytest.approx(
        {
            "input_tokens": input_price / 1_000_000,
            "cached_tokens": cached_price / 1_000_000,
            "output_tokens": output_price / 1_000_000,
        }
    )


@pytest.mark.parametrize("model", ["gpt-5.2-pro", "gpt-5.2-pro-2025-12-11"])
def test_gpt_5_2_pro_has_only_standard_input_and_output_rates(model):
    assert pricing["openai"][model] == {
        "input_tokens": 21 / 1_000_000,
        "output_tokens": 168 / 1_000_000,
    }


def test_astra_ultrafast_bills_long_context_and_cache_writes():
    tokens = preprocess(
        provider="openai",
        model="gpt-6-astra",
        service_tier="ultrafast",
        usage={
            "input_tokens": 300_000,
            "input_tokens_details": {
                "cached_tokens": 100_000,
                "cache_write_tokens": 50_000,
            },
            "output_tokens": 1_000,
        },
    )
    assert tokens == {
        "input_tokens_ultrafast_long": 150_000,
        "cached_tokens_ultrafast_long": 100_000,
        "cache_write_tokens_ultrafast_long": 50_000,
        "output_tokens_ultrafast_long": 1_000,
    }
    assert is_pricing_available(
        provider="openai", model="gpt-6-astra", service_tier="ultrafast"
    )
    assert is_pricing_available(
        provider="openai", model="gpt-6.1-sol", service_tier="ultrafast"
    )
    assert sum(
        quantity * pricing["openai"]["gpt-6-astra"][key]
        for key, quantity in tokens.items()
    ) == pytest.approx(27.15)


@pytest.mark.parametrize(
    "model,standard_cost", [("gpt-6.2-astra", 3.54), ("gpt-6.2-sol", 0.885)]
)
@pytest.mark.parametrize(
    "now,multiplier",
    [
        (datetime(2027, 3, 1, 7, 59, 59, tzinfo=UTC), 3),
        (datetime(2027, 3, 1, 8, tzinfo=UTC), 6),
    ],
)
def test_gpt_6_2_ultrafast_promotion(model, standard_cost, now, multiplier):
    assert is_pricing_available(
        provider="openai", model=model, service_tier="ultrafast"
    )
    with patch("meshagent.llm_proxy.pricing.datetime") as clock:
        clock.now.return_value = now
        tokens = preprocess(
            provider="openai",
            model=model,
            service_tier="ultrafast",
            usage={
                "input_tokens": 300_000,
                "input_tokens_details": {
                    "cached_tokens": 100_000,
                    "cache_write_tokens": 50_000,
                },
                "output_tokens": 1_000,
            },
        )
    assert tokens is not None
    assert sum(
        quantity * pricing["openai"][model][key] for key, quantity in tokens.items()
    ) == pytest.approx(standard_cost * multiplier)


@pytest.mark.parametrize(
    "model,input_price,cached_price,output_price",
    [
        ("claude-opus-5", 5.00, 0.50, 25.00),
        ("claude-opus-5-5", 4.00, 0.20, 20.00),
        ("claude-sonnet-5-5", 2.00, 0.10, 10.00),
        ("claude-fable-5", 10.00, 1.00, 50.00),
        ("claude-mythos-5", 10.00, 1.00, 50.00),
        ("claude-fable-5-1", 10.00, 0.25, 50.00),
        ("claude-mythos-5-1", 10.00, 0.25, 50.00),
        ("claude-fable-5-2", 8.00, 0.20, 40.00),
        ("claude-mythos-5-2", 8.00, 0.20, 40.00),
    ],
)
def test_new_claude_models_bill_standard_rates_across_full_context(
    model, input_price, cached_price, output_price
):
    # Source: https://platform.claude.com/docs/en/about-claude/pricing
    tokens = preprocess(
        provider="anthropic",
        model=model,
        usage={
            "input_tokens": 700_000,
            "cache_creation_input_tokens": 50_000,
            "cache_read_input_tokens": 100_000,
            "output_tokens": 1_000,
        },
    )
    assert tokens is not None
    expected = (
        700_000 * input_price
        + 50_000 * input_price * 1.25
        + 100_000 * cached_price
        + 1_000 * output_price
    ) / 1_000_000
    assert sum(
        quantity * pricing["anthropic"][model][key] for key, quantity in tokens.items()
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "model,base,read,output",
    [
        ("claude-fable-5-2", 8, 0.20, 40),
        ("claude-mythos-5-2", 8, 0.20, 40),
        ("claude-opus-5-5", 4, 0.20, 20),
        ("claude-opus-5", 5, 0.50, 25),
    ],
)
@pytest.mark.parametrize("speed", ["standard", "fast"])
def test_claude_speed_and_mixed_cache_write_rates(model, base, read, output, speed):
    tokens = preprocess(
        provider="anthropic",
        model=model,
        usage={
            "input_tokens": 100,
            "output_tokens": 5,
            "speed": speed,
            "cache_creation_input_tokens": 1000,
            "cache_read_input_tokens": 900,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 700,
                "ephemeral_5m_input_tokens": 300,
            },
            "server_tool_use": {"web_search_requests": 2},
        },
    )
    assert tokens is not None
    assert tokens.pop("web_search_calls") == 2
    assert sum(tokens.values()) == 2005
    expected = (
        (100 + 300 * 1.25 + 700 * 2) * base + 900 * read + 5 * output
    ) / 1_000_000
    assert sum(
        quantity * pricing["anthropic"][model][key] for key, quantity in tokens.items()
    ) == pytest.approx(expected * (2 if speed == "fast" else 1))


@pytest.mark.parametrize(
    "inputs,suffix,rate", [(99_000, "", 0.20), (99_001, "_long", 1.00)]
)
def test_claude_haiku_hourly_cache_writes_count_once_toward_threshold(
    inputs, suffix, rate
):
    tokens = preprocess(
        provider="anthropic",
        model="claude-haiku-5-5",
        usage={
            "input_tokens": inputs,
            "cache_creation_input_tokens": 1000,
            "cache_creation": {"ephemeral_1h_input_tokens": 1000},
        },
    )
    key = f"cache_creation_input_tokens_1h{suffix}"
    assert tokens == {f"input_tokens{suffix}": inputs, key: 1000}
    assert pricing["anthropic"]["claude-haiku-5-5"][key] == pytest.approx(
        rate / 1_000_000
    )


def test_claude_ignores_invalid_cache_breakdown_and_unsupported_speed():
    assert preprocess(
        provider="anthropic",
        model="claude-sonnet-5-5",
        usage={
            "speed": "fast",
            "cache_creation_input_tokens": 100,
            "cache_creation": {"ephemeral_1h_input_tokens": 101},
        },
    ) == {"cache_creation_input_tokens": 100}


@pytest.mark.parametrize(
    "input_tokens,suffix,multiplier", [(50_000, "", 1), (50_001, "_long", 5)]
)
def test_claude_haiku_5_5_counts_cache_tokens_toward_long_context(
    input_tokens, suffix, multiplier
):
    model = "claude-haiku-5-5"
    tokens = preprocess(
        provider="anthropic",
        model=model,
        usage={
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": 10_000,
            "cache_read_input_tokens": 40_000,
            "output_tokens": 1_000,
        },
    )
    assert tokens == {
        f"input_tokens{suffix}": input_tokens,
        f"cache_creation_input_tokens{suffix}": 10_000,
        f"cache_read_input_tokens{suffix}": 40_000,
        f"output_tokens{suffix}": 1_000,
    }
    assert sum(
        quantity * pricing["anthropic"][model][key] for key, quantity in tokens.items()
    ) == pytest.approx(
        (input_tokens * 0.10 + 10_000 * 0.125 + 40_000 * 0.01 + 1_000 * 0.50)
        * multiplier
        / 1_000_000
    )


@pytest.mark.parametrize(
    "model,rate",
    [
        ("gpt-live-transcribe", 0.017),
        ("gpt-transcribe", 0.0045),
        ("gpt-live-1", 0.05),
        ("gpt-live-1.1", 0.05),
    ],
)
def test_new_audio_models_bill_fractional_minutes(model, rate):
    tokens = preprocess(provider="openai", model=model, usage={"duration_seconds": 30})
    assert tokens == {"audio_minutes": 0.5}
    assert pricing["openai"][model]["audio_minutes"] * tokens[
        "audio_minutes"
    ] == pytest.approx(rate / 2)


@pytest.mark.parametrize("model", ["gpt-live-1", "gpt-live-1.1"])
def test_live_audio_counts_active_and_standby_seconds_once(model):
    tokens = preprocess(
        provider="openai",
        model=model,
        usage={"seconds": 90, "active_seconds": 60, "paused_seconds": 30},
    )
    assert tokens == {"audio_minutes": 1, "standby_minutes": 0.5}
    assert sum(
        qty * pricing["openai"][model][key] for key, qty in tokens.items()
    ) == pytest.approx(0.06)
    assert preprocess(provider="openai", model=model, usage={"seconds": 15}) == {
        "audio_minutes": 0.25
    }


def test_audio_1_5_splits_chat_completions_text_and_audio():
    model = "gpt-audio-1.5"
    tokens = preprocess(
        provider="openai",
        model=model,
        usage={
            "prompt_tokens": 1_000,
            "prompt_tokens_details": {"audio_tokens": 900},
            "completion_tokens": 500,
            "completion_tokens_details": {"audio_tokens": 300},
        },
    )
    assert tokens == {
        "input_tokens": 100,
        "audio_input_tokens": 900,
        "output_tokens": 200,
        "audio_output_tokens": 300,
    }
    assert sum(
        qty * pricing["openai"][model][key] for key, qty in tokens.items()
    ) == pytest.approx(0.05025)


@pytest.mark.parametrize(
    "model",
    [
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
    ],
)
def test_new_image_model_prices(model):
    assert pricing["openai"][model] == pytest.approx(
        {
            "input_tokens": 5.00 / 1_000_000,
            "cached_tokens": 1.25 / 1_000_000,
            "image_input_tokens": 8.00 / 1_000_000,
            "image_cached_tokens": 2.00 / 1_000_000,
            "image_output_tokens": 30.00 / 1_000_000,
        }
    )


def test_new_realtime_mini_model_prices():
    assert (
        pricing["openai"]["gpt-realtime-2.1-mini"]
        == pricing["openai"]["gpt-realtime-mini"]
    )


def test_cyber_model_prices():
    assert pricing["openai"]["gpt-5.6-cyber"] == pytest.approx(
        {
            "input_tokens": 12.50 / 1_000_000,
            "cached_tokens": 1.25 / 1_000_000,
            "cache_write_tokens": 15.625 / 1_000_000,
            "cache_write_tokens_12h": 31.25 / 1_000_000,
            "output_tokens": 75.00 / 1_000_000,
        }
    )
