import pytest
from meshagent.llm_proxy.local_proxy import build_local_proxy_env
from meshagent.llm_proxy.pricing import (
    build_usage_pricing_line_items,
    preprocess,
    pricing,
)
from meshagent.llm_proxy.providers import (
    is_grok_path_allowed,
    is_openai_path_allowed,
    is_openai_websocket_path_allowed,
)
from meshagent.llm_proxy.usage import (
    UsageCollector,
    extract_anthropic_compatible_completion_usage,
    extract_anthropic_completion_usage,
    extract_openai_compatible_completion_usage,
    extract_openai_compatible_completion_usages,
    extract_openai_completion_usage,
    extract_openai_transcription_model_from_session,
    merge_cumulative_message_usage,
)


@pytest.mark.parametrize("model", ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"])
def test_openai_responses_prices_image_tool_usage_separately(model: str) -> None:
    request = {"model": "gpt-5.5", "service_tier": "priority"}
    response = {
        "status": "completed",
        "model": "gpt-5.5",
        "usage": {"input_tokens": 55, "output_tokens": 8},
        "tools": [{"type": "image_generation", "model": model}],
        "tool_usage": {
            "image_gen": {
                "input_tokens": 120,
                "input_tokens_details": {"text_tokens": 40, "image_tokens": 80},
                "cached_tokens": 50,
                "cached_tokens_details": {
                    "cached_text_tokens": 10,
                    "cached_image_tokens": 40,
                },
                "output_tokens": 824,
            },
        },
    }
    base, image = extract_openai_compatible_completion_usages(
        provider="openai",
        model="gpt-5.5",
        request=request,
        response=response,
        api_path="/v1/responses",
    )
    assert base.model == "gpt-5.5"
    assert "image_output_tokens" not in base.tokens
    assert image.model == model
    assert image.tokens == {
        "input_tokens": 30,
        "cached_tokens": 10,
        "image_input_tokens": 40,
        "image_cached_tokens": 40,
        "image_output_tokens": 824,
    }
    assert sum(
        item.amount
        for item in build_usage_pricing_line_items(
            provider="openai",
            model=image.model,
            usage=image.tokens,
        )
        if not item.is_surcharge
    ) == pytest.approx(0.0252825)

    del response["tool_usage"]["image_gen"]["cached_tokens_details"]
    _, image = extract_openai_compatible_completion_usages(
        provider="openai",
        model="gpt-5.5",
        request=request,
        response=response,
        api_path="/v1/responses",
    )
    assert image.tokens == {
        "input_tokens": 40,
        "image_input_tokens": 30,
        "image_cached_tokens": 50,
        "image_output_tokens": 824,
    }


@pytest.mark.parametrize(
    ("model", "tool", "reported", "usage_type", "unit_price"),
    [
        ("gpt-5.5", "web_search", 2, "web_search_calls", 0.01),
        ("gpt-5.5", "web_search", 0, None, 0),
        ("gpt-5.5", "web_search_preview", None, "web_search_calls", 0.01),
        ("gpt-4.1", "web_search_preview", None, "web_search_preview_calls", 0.025),
    ],
)
def test_openai_web_search_billing(
    model: str,
    tool: str,
    reported: int | None,
    usage_type: str | None,
    unit_price: float,
) -> None:
    response = {
        "model": model,
        "usage": {"input_tokens": 10},
        "output": [
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search"},
            },
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "open_page"},
            },
            {
                "type": "web_search_call",
                "status": "failed",
                "action": {"type": "search"},
            },
        ],
    }
    if reported is not None:
        response["tool_usage"] = {"web_search": {"num_requests": reported}}
    usage = extract_openai_completion_usage(
        model=model,
        request={"model": model, "tools": [{"type": tool}]},
        response=response,
    )
    assert usage is not None
    assert usage.tokens["input_tokens"] == 10
    line_items = build_usage_pricing_line_items(
        provider="openai", model=model, usage=usage.tokens
    )
    search_items = [item for item in line_items if item.type.startswith("web_search")]
    if usage_type is None:
        assert search_items == []
    else:
        assert [
            (item.type, item.quantity, item.unit_price) for item in search_items
        ] == [(usage_type, reported if reported is not None else 1, unit_price)]


@pytest.mark.parametrize("speed,suffix", [("fast", "_fast"), ("standard", "")])
def test_anthropic_stream_prices_reported_speed_and_preserves_cache_ttl(speed, suffix):
    stream_usage = {}
    merge_cumulative_message_usage(
        stream_usage,
        {
            "speed": speed,
            "cache_creation_input_tokens": 300,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 100,
                "ephemeral_5m_input_tokens": 200,
            },
        },
    )
    for count in (1, 4, 4):
        merge_cumulative_message_usage(stream_usage, {"output_tokens": count})
    usage = extract_anthropic_completion_usage(
        model="claude-fable-5-2",
        request={"speed": "fast"},
        response={"usage": stream_usage},
    )
    assert usage is not None
    assert usage.tokens == {
        f"cache_creation_input_tokens{suffix}": 200,
        f"cache_creation_input_tokens_1h{suffix}": 100,
        f"output_tokens{suffix}": 4,
    }


def test_anthropic_web_search_cumulative_usage_keeps_the_final_search_count() -> None:
    stream_usage = {}
    for count in (0, 2, 2, 1):
        merge_cumulative_message_usage(
            stream_usage,
            {
                "input_tokens": 210_000,
                "server_tool_use": {"web_search_requests": count},
            },
        )
    usage = extract_anthropic_completion_usage(
        model="claude-sonnet-4-5", request={}, response={"usage": stream_usage}
    )
    assert usage is not None
    assert usage.tokens == {"input_tokens_long": 210_000, "web_search_calls": 2}
    items = build_usage_pricing_line_items(
        provider=usage.provider, model=usage.model, usage=usage.tokens
    )
    assert (
        next(item.amount for item in items if item.type == "web_search_calls") == 0.02
    )


def test_grok_search_uses_reported_items_and_flat_tool_rates() -> None:
    usage = extract_openai_compatible_completion_usage(
        provider="grok",
        model="grok-4.6",
        request={"service_tier": "priority"},
        response={
            "usage": {
                "input_tokens": 200_000,
                "server_side_tool_usage_details": {
                    "web_search_calls": 2,
                    "x_search_calls": 4,
                    "x_posts_fetched": 12,
                    "x_users_fetched": 3,
                    "file_search_calls": 2,
                    "document_search_calls": 1,
                },
            }
        },
    )
    assert usage is not None
    assert usage.tokens["input_tokens_priority_long"] == 200_000
    items = build_usage_pricing_line_items(
        provider=usage.provider, model=usage.model, usage=usage.tokens
    )
    assert {
        item.type: item.amount
        for item in items
        if item.type != "input_tokens_priority_long" and not item.is_surcharge
    } == pytest.approx(
        {
            "web_search_calls": 0.01,
            "x_posts_fetched": 0.06,
            "x_users_fetched": 0.03,
            "file_search_calls": 0.005,
            "document_search_calls": 0.005,
        }
    )


def test_extract_openai_completion_usage_prefers_priced_response_model() -> None:
    usage = extract_openai_completion_usage(
        model="gpt-5.4-2026-03-05",
        request={"model": "gpt-5.4"},
        response={
            "model": "gpt-5.4-2026-03-05",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
    )

    assert usage is not None
    assert usage.provider == "openai"
    assert usage.model == "gpt-5.4-2026-03-05"
    assert usage.tokens == {"input_tokens": 10.0, "output_tokens": 2.0}


@pytest.mark.parametrize("input_tokens", [42, 272_000, 272_001, 1_000_000])
@pytest.mark.parametrize("service_tier", [None, "flex", "fast"])
def test_decisions_usage_bills_only_input_with_endpoint_pricing(
    input_tokens: int, service_tier: str | None
) -> None:
    usage = extract_openai_compatible_completion_usage(
        provider="openai",
        api_path="/v1/decisions",
        model="gpt-6-luna",
        request={"model": "gpt-6-luna", "service_tier": service_tier},
        response={
            "model": "gpt-6-luna",
            "answers": [{"type": "refusal", "name": "damaged"}],
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 5},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 7},
                "total_tokens": input_tokens + 7,
                "compute_units": 3,
            },
        },
    )
    assert usage is not None
    key = "input_tokens_decisions"
    rate = 0.10 / 1_000_000
    if input_tokens > 272_000:
        key += "_long"
        rate *= 2
    assert usage.tokens == {
        key: float(input_tokens),
        "total_tokens": float(input_tokens + 7),
        "compute_units": 3.0,
    }
    assert usage.provider == "openai"
    assert usage.model == "gpt-6-luna"
    line_items = build_usage_pricing_line_items(
        provider=usage.provider, model=usage.model, usage=usage.tokens
    )
    assert [item.type for item in line_items] == [key, "llm_proxy_surcharge"]
    assert line_items[0].unit_price == pytest.approx(rate)
    assert sum(item.amount for item in line_items) == pytest.approx(
        input_tokens * rate * 1.05
    )
    custom_items = build_usage_pricing_line_items(
        provider=usage.provider,
        model=usage.model,
        usage={f"custom_{key}": value for key, value in usage.tokens.items()},
    )
    assert [item.type for item in custom_items] == ["llm_proxy_surcharge"]
    assert custom_items[0].amount == pytest.approx(input_tokens * rate * 0.05)


def test_decisions_paths_and_missing_usage() -> None:
    assert is_openai_path_allowed("/v1/decisions")
    assert not is_openai_path_allowed("/v1/decisions/unknown")
    assert not is_grok_path_allowed("/v1/decisions")
    assert not is_openai_websocket_path_allowed("/v1/decisions")
    for response in ({"answers": []}, {"usage": {"output_tokens": 1}}):
        assert (
            extract_openai_compatible_completion_usage(
                provider="openai",
                api_path="/v1/decisions",
                model="gpt-6-luna",
                request={"model": "gpt-6-luna"},
                response=response,
            )
            is None
        )


@pytest.mark.asyncio
async def test_decisions_and_responses_aggregate_without_mixing_rates() -> None:
    collector = UsageCollector()
    response = {
        "model": "gpt-6-luna",
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 20},
            "output_tokens": 10,
        },
    }
    for api_path in ("/v1/decisions", "/v1/responses"):
        usage = extract_openai_compatible_completion_usage(
            provider="openai",
            api_path=api_path,
            model="gpt-6-luna",
            request={"model": "gpt-6-luna", "service_tier": "flex"},
            response=response,
        )
        assert usage is not None
        await collector.record_model_usage(usage)
    snapshot = await collector.snapshot()
    assert snapshot.total_requests == 2
    assert len(snapshot.summaries) == 1
    assert snapshot.summaries[0].tokens == {
        "input_tokens_decisions": 100.0,
        "input_tokens_flex": 40.0,
        "cached_tokens_flex": 40.0,
        "cache_write_tokens_flex": 20.0,
        "output_tokens_flex": 10.0,
    }
    assert snapshot.subtotal == pytest.approx(0.00001595)
    assert snapshot.total == pytest.approx(snapshot.subtotal * 1.05)


def test_grok_responses_and_messages_usage_use_grok_pricing() -> None:
    responses_usage = extract_openai_compatible_completion_usage(
        provider="grok",
        model="grok-4.6",
        request={"model": "grok-4.6"},
        response={
            "model": "grok-4.6",
            "usage": {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 2,
            },
        },
    )
    messages_usage = extract_anthropic_compatible_completion_usage(
        provider="grok",
        model="grok-4.6",
        request={"model": "grok-4.6"},
        response={
            "model": "grok-4.6",
            "usage": {
                "input_tokens": 6,
                "cache_read_input_tokens": 4,
                "output_tokens": 2,
            },
        },
    )

    assert responses_usage is not None
    assert responses_usage.provider == "grok"
    assert responses_usage.tokens == {
        "input_tokens": 6.0,
        "cached_tokens": 4.0,
        "output_tokens": 2.0,
    }
    assert messages_usage is not None
    assert messages_usage.provider == "grok"
    assert messages_usage.tokens == {
        "input_tokens": 6.0,
        "cached_tokens": 4.0,
        "output_tokens": 2.0,
    }


def test_grok_current_models_and_paths_are_exposed() -> None:
    assert set(pricing["grok"]) == {
        "grok-4.7",
        "grok-4.6",
        "grok-build-0.1",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-multi-agent-0309",
        "grok-4.20-0309-reasoning",
        "grok-4.20-0309-non-reasoning",
    }
    assert pricing["grok"]["grok-4.7"] == pricing["grok"]["grok-4.6"]
    assert pricing["grok"]["grok-4.6"]["input_tokens"] == pytest.approx(2e-6)
    assert pricing["grok"]["grok-4.6"]["cached_tokens"] == pytest.approx(0.5e-6)
    assert pricing["grok"]["grok-4.6"]["output_tokens"] == pytest.approx(6e-6)
    assert is_grok_path_allowed("/v1/messages")
    assert is_grok_path_allowed("/v1/responses")
    assert is_grok_path_allowed("/v1/responses/resp_123")
    assert not is_grok_path_allowed("/v1/chat/completions")


@pytest.mark.parametrize(
    "response_usage",
    [
        {
            "prompt_tokens": 5084,
            "prompt_tokens_details": {"cached_tokens": 4864},
            "completion_tokens": 2,
            "total_tokens": 5086,
        },
        {
            "input_tokens": 5084,
            "input_tokens_details": {"cached_tokens": 4864},
            "output_tokens": 2,
            "total_tokens": 5086,
        },
    ],
)
def test_extract_openai_completion_usage_splits_cached_aggregate_input_tokens(
    response_usage: dict,
) -> None:
    usage = extract_openai_completion_usage(
        model="gpt-4.1",
        request={"model": "gpt-4.1"},
        response={"model": "gpt-4.1", "usage": response_usage},
    )

    assert usage is not None
    assert usage.provider == "openai"
    assert usage.model == "gpt-4.1"
    assert usage.tokens == {
        "cached_tokens": 4864.0,
        "input_tokens": 220.0,
        "output_tokens": 2.0,
        "total_tokens": 5086.0,
    }


@pytest.mark.parametrize(
    "response_usage",
    [
        {
            "input_tokens": 10,
            "output_tokens": 12,
            "output_tokens_details": {"reasoning_tokens": 7},
        },
        {
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 7},
        },
    ],
)
def test_extract_openai_completion_usage_does_not_double_count_reasoning_tokens(
    response_usage: dict,
) -> None:
    usage = extract_openai_completion_usage(
        model="gpt-5.4-2026-03-05",
        request={"model": "gpt-5.4"},
        response={
            "model": "gpt-5.4-2026-03-05",
            "usage": response_usage,
        },
    )

    assert usage is not None
    assert usage.provider == "openai"
    assert usage.model == "gpt-5.4-2026-03-05"
    assert usage.tokens == {"input_tokens": 10.0, "output_tokens": 12.0}


def test_extract_openai_completion_usage_falls_back_to_request_model() -> None:
    usage = extract_openai_completion_usage(
        model="gpt-5.4-2099-01-01",
        request={"model": "gpt-5.4", "service_tier": "flex"},
        response={
            "model": "gpt-5.4-2099-01-01",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
    )

    assert usage is not None
    assert usage.provider == "openai"
    assert usage.model == "gpt-5.4"
    assert usage.tokens == {"input_tokens_flex": 10.0, "output_tokens_flex": 2.0}


@pytest.mark.parametrize(
    ("response_model", "request_model"),
    [
        ("claude-opus-4-6-20990101", "claude-opus-4-6"),
        ("claude-opus-4-7-20990416", "claude-opus-4-7"),
        ("claude-opus-4-8-20990528", "claude-opus-4-8"),
    ],
)
def test_extract_anthropic_completion_usage_falls_back_to_request_model(
    response_model: str, request_model: str
) -> None:
    usage = extract_anthropic_completion_usage(
        model=response_model,
        request={"model": request_model},
        response={
            "model": response_model,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    )

    assert usage is not None
    assert usage.provider == "anthropic"
    assert usage.model == request_model
    assert usage.tokens == {
        "input_tokens": 10.0,
        "output_tokens": 2.0,
    }


def test_extract_anthropic_completion_usage_keeps_prompt_cache_tokens_separate() -> (
    None
):
    usage = extract_anthropic_completion_usage(
        model="claude-sonnet-4-6",
        request={"model": "claude-sonnet-4-6"},
        response={
            "model": "claude-sonnet-4-6",
            "usage": {
                "input_tokens": 100,
                "cache_creation_input_tokens": 1000,
                "cache_read_input_tokens": 900,
                "output_tokens": 5,
            },
        },
    )

    assert usage is not None
    assert usage.provider == "anthropic"
    assert usage.model == "claude-sonnet-4-6"
    assert usage.tokens == {
        "input_tokens": 100.0,
        "cache_creation_input_tokens": 1000.0,
        "cache_read_input_tokens": 900.0,
        "output_tokens": 5.0,
    }


def test_extract_openai_completion_usage_drops_zero_reasoning_tokens() -> None:
    usage = extract_openai_completion_usage(
        model="gpt-5.4-2026-03-05",
        request={"model": "gpt-5.4"},
        response={
            "model": "gpt-5.4-2026-03-05",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "reasoning_tokens": 0,
            },
        },
    )

    assert usage is not None
    assert usage.provider == "openai"
    assert usage.model == "gpt-5.4-2026-03-05"
    assert usage.tokens == {"input_tokens": 10.0, "output_tokens": 2.0}


def test_extract_openai_transcription_model_from_nested_realtime_session() -> None:
    assert (
        extract_openai_transcription_model_from_session(
            {"audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}}}
        )
        == "gpt-realtime-whisper"
    )


@pytest.mark.asyncio
async def test_usage_collector_prices_realtime_whisper_audio_minutes() -> None:
    collector = UsageCollector()

    await collector.record_usage(
        provider="openai",
        model="gpt-realtime-whisper",
        tokens={"audio_minutes": 2.0},
        request_id="req-transcribe",
    )

    snapshot = await collector.snapshot()

    assert snapshot.subtotal == pytest.approx(0.034)
    assert snapshot.surcharge == pytest.approx(0.0017)


def test_pricing_preprocesses_whisper_audio_duration() -> None:
    tokens = preprocess(
        provider="openai",
        model="whisper-1",
        usage={"duration_seconds": 90},
    )

    assert tokens == {"audio_minutes": 1.5}

    line_items = build_usage_pricing_line_items(
        provider="openai",
        model="whisper-1",
        usage=tokens or {},
        surcharge_rate=0.0,
    )

    audio_items = [item for item in line_items if item.type == "audio_minutes"]
    assert len(audio_items) == 1
    assert audio_items[0].amount == pytest.approx(0.009)


def test_extract_anthropic_completion_usage_returns_none_for_zero_only_usage() -> None:
    usage = extract_anthropic_completion_usage(
        model="claude-sonnet-4-6",
        request={"model": "claude-sonnet-4-6"},
        response={
            "model": "claude-sonnet-4-6",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    )

    assert usage is None


@pytest.mark.asyncio
async def test_usage_collector_tracks_llm_proxy_surcharge() -> None:
    collector = UsageCollector()

    await collector.record_usage(
        provider="openai",
        model="gpt-4.1",
        tokens={"input_tokens": 1_000.0, "output_tokens": 500.0},
        request_id="req-1",
    )

    snapshot = await collector.snapshot()

    assert snapshot.total_requests == 1
    assert snapshot.subtotal == pytest.approx(0.006)
    assert snapshot.surcharge == pytest.approx(0.0003)
    assert snapshot.total == pytest.approx(0.0063)
    assert len(snapshot.recent_events) == 1
    assert snapshot.recent_events[0].request_id == "req-1"
    assert snapshot.recent_events[0].surcharge == pytest.approx(0.0003)


@pytest.mark.asyncio
async def test_usage_collector_tracks_request_activity_with_aggregated_total() -> None:
    collector = UsageCollector()

    await collector.record_usage(
        provider="openai",
        model="gpt-4.1",
        tokens={"input_tokens": 1_000.0, "output_tokens": 500.0},
        request_id="req-2",
    )
    await collector.record_request_activity(
        provider="openai",
        transport="http",
        method="POST",
        path="/openai/v1/chat/completions",
        status=200,
        result="ok",
        request_id="req-2",
    )

    snapshot = await collector.snapshot()

    assert len(snapshot.recent_requests) == 1
    assert snapshot.recent_requests[0].request_id == "req-2"
    assert snapshot.recent_requests[0].status == 200
    assert snapshot.recent_requests[0].result == "ok"
    assert snapshot.recent_requests[0].total == pytest.approx(0.0063)


def test_build_local_proxy_env_uses_expected_base_urls() -> None:
    env = build_local_proxy_env(
        base_url="http://127.0.0.1:8766",
        bearer_token="local-token",
        insecure=False,
    )

    assert env == {
        "OPENAI_BASE_URL": "http://127.0.0.1:8766/openai/v1",
        "OPENAI_API_KEY": "local-token",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:8766/anthropic",
        "ANTHROPIC_API_KEY": "local-token",
        "GROK_BASE_URL": "http://127.0.0.1:8766/grok/v1",
        "GROK_API_KEY": "local-token",
        "XAI_BASE_URL": "http://127.0.0.1:8766/grok/v1",
        "XAI_API_KEY": "local-token",
    }
