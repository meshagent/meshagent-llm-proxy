from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

from meshagent.llm_proxy.pricing import (
    UsagePricingLineItem,
    build_usage_pricing_line_items,
    is_pricing_available,
    preprocess,
    pricing,
)


@dataclass(frozen=True)
class ModelUsage:
    provider: str
    model: str
    tokens: dict[str, float]


@dataclass(frozen=True)
class UsageEvent:
    provider: str
    model: str
    request_id: str | None
    tokens: dict[str, float]
    line_items: tuple[UsagePricingLineItem, ...]
    subtotal: float
    surcharge: float
    total: float
    timestamp: datetime


@dataclass(frozen=True)
class RequestActivityEvent:
    provider: str
    transport: Literal["http", "websocket"]
    method: str
    path: str
    status: int | None
    result: str
    request_id: str | None
    total: float | None
    timestamp: datetime


@dataclass(frozen=True)
class UsageSummary:
    provider: str
    model: str
    request_count: int
    tokens: dict[str, float]
    subtotal: float
    surcharge: float
    total: float
    last_seen: datetime


@dataclass(frozen=True)
class UsageSnapshot:
    total_requests: int
    subtotal: float
    surcharge: float
    total: float
    summaries: tuple[UsageSummary, ...]
    recent_events: tuple[UsageEvent, ...]
    recent_requests: tuple[RequestActivityEvent, ...]


@dataclass(slots=True)
class _MutableUsageSummary:
    provider: str
    model: str
    request_count: int = 0
    tokens: dict[str, float] = field(default_factory=dict)
    subtotal: float = 0.0
    surcharge: float = 0.0
    total: float = 0.0
    last_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def resolve_usage_model(
    *,
    provider: str,
    response_model: str | None,
    request_model: str | None,
    service_tier: str | None = None,
) -> str | None:
    normalized_response_model = (
        response_model.strip() if isinstance(response_model, str) else ""
    )
    normalized_request_model = (
        request_model.strip() if isinstance(request_model, str) else ""
    )

    if normalized_response_model != "" and is_pricing_available(
        provider=provider,
        model=normalized_response_model,
        service_tier=service_tier,
    ):
        return normalized_response_model

    if normalized_request_model != "":
        return normalized_request_model

    if normalized_response_model != "":
        return normalized_response_model

    return None


def extract_openai_completion_usage(
    *,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
) -> ModelUsage | None:
    return extract_openai_compatible_completion_usage(
        provider="openai", model=model, request=request, response=response
    )


def extract_openai_compatible_completion_usage(
    *,
    provider: str,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
    api_path: str | None = None,
) -> ModelUsage | None:
    request_model = request.get("model")
    response_model = response.get("model")
    if not isinstance(response_model, str) or response_model.strip() == "":
        response_model = model

    usage = response.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    service_tier = request.get("service_tier")
    if not isinstance(service_tier, str) or api_path == "/v1/decisions":
        service_tier = None

    resolved_model = resolve_usage_model(
        provider=provider,
        response_model=response_model,
        request_model=request_model if isinstance(request_model, str) else None,
        service_tier=service_tier,
    )
    if not isinstance(resolved_model, str):
        return None

    tokens = (
        preprocess(
            provider=provider,
            model=resolved_model,
            usage=usage,
            service_tier=service_tier,
            api_path=api_path,
        )
        or {}
    )
    if provider == "openai" and api_path != "/v1/decisions":
        tokens.pop("web_search_calls", None)
        tokens.pop("web_search_preview_calls", None)
        _add_openai_web_search_usage(
            tokens, model=resolved_model, request=request, response=response
        )
        if (
            api_path is not None
            and api_path.startswith("/v1/images/")
            and resolved_model.startswith("gpt-image-2")
        ):
            output_tokens = tokens.pop("output_tokens", None)
            if output_tokens is not None and "image_tokens" not in _object_field(
                usage, "output_tokens_details"
            ):
                tokens.setdefault("image_output_tokens", output_tokens)
    if not tokens:
        return None

    return ModelUsage(provider=provider, model=resolved_model, tokens=tokens)


def extract_openai_compatible_completion_usages(
    *,
    provider: str,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
    api_path: str | None = None,
) -> list[ModelUsage]:
    base_usage = extract_openai_compatible_completion_usage(
        provider=provider,
        model=model,
        request=request,
        response=response,
        api_path=api_path,
    )
    usages = [base_usage] if base_usage is not None else []
    if provider == "openai" and api_path == "/v1/responses":
        image_usage = _extract_openai_responses_image_usage(request, response)
        if image_usage is not None:
            usages.append(image_usage)
    return usages


def openai_compatible_sse_usage_payload(
    *, provider: str, api_path: str, event: str, payload: dict[str, Any]
) -> dict[str, Any] | None:
    if event in {"response.completed", "response.incomplete"}:
        response = payload.get("response")
        return response if isinstance(response, dict) else payload
    image_completed = (
        provider == "openai"
        and api_path.startswith("/v1/images/")
        and event in {"image_generation.completed", "image_edit.completed"}
    )
    if (api_path == "/v1/chat/completions" or image_completed) and "usage" in payload:
        return payload
    return None


def _object_field(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    return value if isinstance(value, dict) else {}


def _image_token_count(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


def _extract_openai_responses_image_usage(
    request: dict[str, Any], response: dict[str, Any]
) -> ModelUsage | None:
    if response.get("status") in ("queued", "in_progress"):
        return None
    usage = _object_field(_object_field(response, "tool_usage"), "image_gen")
    input_total = _image_token_count(usage, "input_tokens")
    output_total = _image_token_count(usage, "output_tokens")
    if input_total is None or output_total is None:
        return None

    # Hosted tool usage is separate from the base model's usage and service tier.
    # https://developers.openai.com/api/reference/resources/responses/methods/create
    model = next(
        (
            tool["model"]
            for payload in (response, request)
            if isinstance(tools := payload.get("tools"), list)
            for tool in tools
            if isinstance(tool, dict)
            and tool.get("type") == "image_generation"
            and isinstance(tool.get("model"), str)
        ),
        "gpt-image-2.6-sunburst",
    )
    model_pricing = pricing["openai"].get(model)
    if model_pricing is None:
        return None

    details = _object_field(usage, "input_tokens_details")
    text = _image_token_count(details, "text_tokens")
    image = _image_token_count(details, "image_tokens")
    if text is None:
        text = max(0, input_total - (image or 0))
    if image is None:
        image = max(0, input_total - text)

    cache = _object_field(usage, "cached_tokens_details")
    cached_text = _image_token_count(cache, "cached_text_tokens")
    cached_image = _image_token_count(cache, "cached_image_tokens")
    cached_total = _image_token_count(usage, "cached_tokens") or 0
    # With an aggregate cache count and no split, apply the larger image discount first.
    if cached_image is None:
        cached_image = max(0, cached_total - (cached_text or 0))
    cached_image = min(image, cached_image)
    if cached_text is None:
        cached_text = max(0, cached_total - cached_image)
    cached_text = min(text, cached_text)

    output = _object_field(usage, "output_tokens_details")
    output_text = _image_token_count(output, "text_tokens") or 0
    output_image = _image_token_count(output, "image_tokens")
    if output_image is None:
        output_image = max(0, output_total - output_text)
    tokens = {
        key: float(count)
        for key, count in {
            "input_tokens": text - cached_text,
            "cached_tokens": cached_text,
            "image_input_tokens": image - cached_image,
            "image_cached_tokens": cached_image,
            "image_output_tokens": output_image,
            "output_tokens": output_text,
        }.items()
        if count > 0 and key in model_pricing
    }
    return ModelUsage(provider="openai", model=model, tokens=tokens) if tokens else None


def _add_openai_web_search_usage(
    tokens: dict[str, float],
    *,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
) -> None:
    if response.get("status") in ("queued", "in_progress"):
        return

    tool_usage = response.get("tool_usage")
    search_usage = (
        tool_usage.get("web_search") if isinstance(tool_usage, dict) else None
    )
    calls = search_usage.get("num_requests") if isinstance(search_usage, dict) else None
    if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
        output = response.get("output")
        if not isinstance(output, list):
            return
        calls = 0
        for item in output:
            if (
                not isinstance(item, dict)
                or item.get("type") != "web_search_call"
                or item.get("status") != "completed"
            ):
                continue
            action = item.get("action")
            if isinstance(action, dict) and action.get("type") not in (None, "search"):
                continue
            calls += 1
    if not calls:
        return

    tools = response.get("tools") or request.get("tools")
    tool_types = (
        {
            tool["type"]
            for tool in tools
            if isinstance(tool, dict) and isinstance(tool.get("type"), str)
        }
        if isinstance(tools, list)
        else set()
    )
    preview_only = bool(
        tool_types & {"web_search_preview", "web_search_preview_2025_03_11"}
    ) and not tool_types & {"web_search", "web_search_2025_08_26"}
    reasoning_model = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    usage_type = (
        "web_search_preview_calls"
        if preview_only and not reasoning_model
        else "web_search_calls"
    )
    tokens[usage_type] = float(calls)


def extract_anthropic_completion_usage(
    *,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
) -> ModelUsage | None:
    return extract_anthropic_compatible_completion_usage(
        provider="anthropic", model=model, request=request, response=response
    )


def extract_anthropic_compatible_completion_usage(
    *,
    provider: str,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
) -> ModelUsage | None:
    request_model = request.get("model")
    response_model = response.get("model")
    if not isinstance(response_model, str) or response_model.strip() == "":
        response_model = model

    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None

    resolved_model = resolve_usage_model(
        provider=provider,
        response_model=response_model,
        request_model=request_model if isinstance(request_model, str) else None,
    )
    if not isinstance(resolved_model, str):
        return None

    tokens = preprocess(
        provider=provider,
        model=resolved_model,
        usage=usage,
    )
    if tokens is None:
        return None

    return ModelUsage(provider=provider, model=resolved_model, tokens=tokens)


def extract_openai_transcription_model_from_session(session_obj: object) -> str | None:
    if not isinstance(session_obj, dict):
        return None

    transcription = session_obj.get("input_audio_transcription")
    if not isinstance(transcription, dict):
        audio_options = session_obj.get("audio")
        if isinstance(audio_options, dict):
            input_options = audio_options.get("input")
            if isinstance(input_options, dict):
                nested_transcription = input_options.get("transcription")
                if isinstance(nested_transcription, dict):
                    transcription = nested_transcription

    if not isinstance(transcription, dict):
        return None

    model = transcription.get("model")
    if not isinstance(model, str):
        return None
    normalized = model.strip()
    return normalized or None


def extract_openai_realtime_usage(
    *,
    default_model: str | None,
    transcription_model: str | None,
    event: dict[str, Any],
) -> ModelUsage | None:
    event_type = event.get("type")
    if not isinstance(event_type, str):
        return None

    if event_type == "response.done":
        response = event.get("response")
        if not isinstance(response, dict):
            return None

        response_model = response.get("model")
        if not isinstance(response_model, str) or response_model.strip() == "":
            response_model = default_model
        if not isinstance(response_model, str) or response_model.strip() == "":
            return None

        request_model = default_model
        if not isinstance(request_model, str) or request_model.strip() == "":
            request_model = response_model

        return extract_openai_completion_usage(
            model=response_model,
            request={"model": request_model},
            response=response,
        )

    if event_type != "conversation.item.input_audio_transcription.completed":
        return None

    usage = event.get("usage")
    if not isinstance(usage, dict):
        return None

    response_model = event.get("model")
    if not isinstance(response_model, str) or response_model.strip() == "":
        response_model = transcription_model
    if not isinstance(response_model, str) or response_model.strip() == "":
        return None

    request_model = transcription_model
    if not isinstance(request_model, str) or request_model.strip() == "":
        request_model = response_model

    return extract_openai_completion_usage(
        model=response_model,
        request={"model": request_model},
        response={"model": response_model, "usage": usage},
    )


def merge_cumulative_usage(
    totals: dict[str, float], usage: Mapping[str, object]
) -> dict[str, float]:
    for key, value in usage.items():
        if not isinstance(value, int | float):
            continue
        totals[key] = max(totals.get(key, 0.0), float(value))
    return totals


def merge_cumulative_message_usage(
    totals: dict[str, Any], usage: Mapping[str, object]
) -> None:
    for key, value in usage.items():
        if key == "speed" and value in ("standard", "fast"):
            totals[key] = value
        elif isinstance(value, int | float):
            previous = totals.get(key)
            if not isinstance(previous, int | float) or value > previous:
                totals[key] = value
        elif isinstance(value, dict):
            nested = totals.setdefault(key, {})
            if isinstance(nested, dict):
                merge_cumulative_message_usage(nested, value)


def resolve_openai_image_pricing_key(
    *,
    model: str,
    size: str | None,
    quality: str | None,
) -> str | None:
    normalized_size = size.strip() if isinstance(size, str) and size.strip() else None
    normalized_quality = (
        quality.strip() if isinstance(quality, str) and quality.strip() else None
    )

    if model in {"gpt-image-1.5", "chatgpt-image-latest"}:
        resolved_size = normalized_size or "1024x1024"
        resolved_quality = (normalized_quality or "medium").lower()
        return f"images_{resolved_quality}_{resolved_size}"

    if model in {"gpt-image-1", "gpt-image-1-mini"}:
        resolved_size = normalized_size or "1024x1024"
        resolved_quality = (normalized_quality or "medium").lower()
        return f"images_{resolved_quality}_{resolved_size}"

    if model == "dall-e-3":
        resolved_size = normalized_size or "1024x1024"
        resolved_quality = (normalized_quality or "standard").lower()
        return f"images_{resolved_quality}_{resolved_size}"

    if model == "dall-e-2":
        resolved_size = normalized_size or "1024x1024"
        return f"images_{resolved_size}"

    return None


def extract_openai_image_usage(
    *,
    model: str,
    request: dict[str, Any],
    response: dict[str, Any],
) -> ModelUsage | None:
    data_items = response.get("data")
    if not isinstance(data_items, list):
        return None

    image_count = len(data_items)
    if image_count <= 0:
        return None

    pricing_key = resolve_openai_image_pricing_key(
        model=model,
        size=request.get("size") if isinstance(request.get("size"), str) else None,
        quality=request.get("quality")
        if isinstance(request.get("quality"), str)
        else None,
    )
    if pricing_key is None:
        return None

    model_pricing = pricing.get("openai", {}).get(model)
    if not isinstance(model_pricing, dict) or pricing_key not in model_pricing:
        return None

    return ModelUsage(
        provider="openai",
        model=model,
        tokens={pricing_key: float(image_count)},
    )


def extract_openai_audio_speech_usage(
    *,
    model: str,
    request: dict[str, Any],
) -> ModelUsage | None:
    input_text = request.get("input")
    if not isinstance(input_text, str):
        return None

    model_pricing = pricing.get("openai", {}).get(model)
    if not isinstance(model_pricing, dict) or "input_characters" not in model_pricing:
        return None

    return ModelUsage(
        provider="openai",
        model=model,
        tokens={"input_characters": float(len(input_text))},
    )


class UsageCollector:
    def __init__(
        self,
        *,
        max_recent_events: int = 50,
        max_recent_requests: int = 100,
    ) -> None:
        self._lock = asyncio.Lock()
        self._events: deque[UsageEvent] = deque(maxlen=max_recent_events)
        self._request_activity: deque[RequestActivityEvent] = deque(
            maxlen=max_recent_requests
        )
        self._summaries: dict[tuple[str, str], _MutableUsageSummary] = {}
        self._request_totals: dict[str, float] = {}
        self._total_requests = 0
        self._subtotal = 0.0
        self._surcharge = 0.0
        self._total = 0.0

    async def record_usage(
        self,
        *,
        provider: str,
        model: str,
        tokens: dict[str, float],
        request_id: str | None = None,
    ) -> UsageEvent:
        line_items = tuple(
            build_usage_pricing_line_items(
                provider=provider,
                model=model,
                usage=tokens,
            )
        )
        subtotal = sum(item.amount for item in line_items if not item.is_surcharge)
        surcharge = sum(item.amount for item in line_items if item.is_surcharge)
        total = subtotal + surcharge
        timestamp = datetime.now(timezone.utc)

        event = UsageEvent(
            provider=provider,
            model=model,
            request_id=request_id,
            tokens=dict(tokens),
            line_items=line_items,
            subtotal=subtotal,
            surcharge=surcharge,
            total=total,
            timestamp=timestamp,
        )

        async with self._lock:
            self._events.append(event)
            self._total_requests += 1
            self._subtotal += subtotal
            self._surcharge += surcharge
            self._total += total
            if isinstance(request_id, str):
                self._request_totals[request_id] = (
                    self._request_totals.get(request_id, 0.0) + total
                )

            key = (provider, model)
            summary = self._summaries.get(key)
            if summary is None:
                summary = _MutableUsageSummary(provider=provider, model=model)
                self._summaries[key] = summary

            summary.request_count += 1
            summary.subtotal += subtotal
            summary.surcharge += surcharge
            summary.total += total
            summary.last_seen = timestamp
            for usage_type, quantity in tokens.items():
                summary.tokens[usage_type] = summary.tokens.get(
                    usage_type, 0.0
                ) + float(quantity)

        return event

    async def record_model_usage(
        self,
        usage: ModelUsage,
        *,
        request_id: str | None = None,
    ) -> UsageEvent:
        return await self.record_usage(
            provider=usage.provider,
            model=usage.model,
            tokens=usage.tokens,
            request_id=request_id,
        )

    async def record_request_activity(
        self,
        *,
        provider: str,
        transport: Literal["http", "websocket"],
        method: str,
        path: str,
        result: str,
        request_id: str | None = None,
        status: int | None = None,
        total: float | None = None,
    ) -> RequestActivityEvent:
        timestamp = datetime.now(timezone.utc)

        async with self._lock:
            resolved_total = total
            if isinstance(request_id, str):
                tracked_total = self._request_totals.pop(request_id, None)
                if resolved_total is None:
                    resolved_total = tracked_total

            event = RequestActivityEvent(
                provider=provider,
                transport=transport,
                method=method,
                path=path,
                status=status,
                result=result,
                request_id=request_id,
                total=resolved_total,
                timestamp=timestamp,
            )
            self._request_activity.append(event)

        return event

    async def snapshot(self) -> UsageSnapshot:
        async with self._lock:
            summaries = tuple(
                UsageSummary(
                    provider=summary.provider,
                    model=summary.model,
                    request_count=summary.request_count,
                    tokens=dict(summary.tokens),
                    subtotal=summary.subtotal,
                    surcharge=summary.surcharge,
                    total=summary.total,
                    last_seen=summary.last_seen,
                )
                for summary in sorted(
                    self._summaries.values(),
                    key=lambda summary: (
                        -summary.total,
                        summary.provider,
                        summary.model,
                    ),
                )
            )
            recent_events = tuple(reversed(self._events))
            recent_requests = tuple(reversed(self._request_activity))

            return UsageSnapshot(
                total_requests=self._total_requests,
                subtotal=self._subtotal,
                surcharge=self._surcharge,
                total=self._total,
                summaries=summaries,
                recent_events=recent_events,
                recent_requests=recent_requests,
            )
