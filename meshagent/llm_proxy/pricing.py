from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
import os

from meshagent.anthropic.usage import ANTHROPIC_FAST_MODELS, preprocess_anthropic_usage
from meshagent.openai.tools.usage import preprocess_openai_usage


def per_million(n):
    return n / 1000000


def per_thousand(n):
    return n / 1000


LLM_PROXY_SURCHARGE_RATE = 0.05
LLM_PROXY_SURCHARGED_PROVIDERS = frozenset({"openai", "anthropic", "grok"})


@dataclass(frozen=True)
class UsagePricingLineItem:
    type: str
    quantity: float
    unit_price: float
    amount: float
    description: str
    is_surcharge: bool = False


@dataclass(frozen=True)
class ChargeSpec:
    amount: float
    description: str


# Midnight Pacific time on March 1, 2027.
GPT_6_2_ULTRAFAST_PROMOTION_END = datetime(2027, 3, 1, 8, tzinfo=UTC)

GROK_LONG_CONTEXT_THRESHOLD = 200_000
_GROK_SEARCH_USAGE_TYPES = (
    "web_search_calls",
    "x_posts_fetched",
    "x_users_fetched",
    "file_search_calls",
    "document_search_calls",
)


def _openai_input_tokens_for_context_pricing(tokens: dict[str, float]) -> float:
    total = 0.0
    for key, value in tokens.items():
        if (
            key.startswith("input_tokens")
            or key.startswith("cached_tokens")
            or key.startswith("cache_write_tokens")
            or key.startswith("audio_input_tokens")
            or key.startswith("audio_cached_tokens")
        ):
            total += float(value)
    return total


def _apply_openai_context_length_tier(
    *,
    model: str,
    tokens: dict[str, float],
) -> dict[str, float]:
    threshold = OPENAI_LONG_CONTEXT_THRESHOLDS.get(model)
    if threshold is None:
        return tokens

    total_input_tokens = _openai_input_tokens_for_context_pricing(tokens)
    if total_input_tokens <= threshold:
        return tokens

    model_pricing = pricing.get("openai", {}).get(model)
    if not isinstance(model_pricing, dict):
        return tokens

    out = dict(tokens)
    for key, value in list(out.items()):
        long_key = f"{key}_long"
        if long_key in model_pricing:
            out.pop(key)
            out[long_key] = value

    return out


def _apply_openai_service_tier(
    *,
    model: str,
    tokens: dict[str, float],
    service_tier: str | None,
) -> dict[str, float]:
    """Map OpenAI usage into tier-specific token keys.

    OpenAI supports different service tiers with different pricing (e.g. `flex`,
    `fast`). We encode the tier into token type keys so aggregated reporting
    remains correct. `fast` and the legacy `priority` name use the same pricing.

    Source: https://developers.openai.com/api/docs/pricing
    """

    if service_tier is None:
        return tokens

    tier = str(service_tier).lower()
    if tier in {"standard", "default", ""}:
        return tokens

    if tier == "fast":
        tier = "priority"
    elif tier not in {"flex", "priority", "ultrafast"}:
        return tokens

    model_pricing = pricing.get("openai", {}).get(model)
    if not isinstance(model_pricing, dict):
        return tokens

    if (
        tier == "ultrafast"
        and "input_tokens_ultrafast_promo" in model_pricing
        and datetime.now(UTC) < GPT_6_2_ULTRAFAST_PROMOTION_END
    ):
        tier = "ultrafast_promo"

    out = dict(tokens)

    for k, v in list(out.items()):
        tier_key = f"{k}_{tier}"
        if tier_key in model_pricing:
            out.pop(k)
            out[tier_key] = v

    return out


def _apply_grok_service_tier(
    *, tokens: dict[str, float], service_tier: str | None
) -> dict[str, float]:
    if str(service_tier or "").lower() not in {"priority", "fast"}:
        return tokens
    return {f"{key}_priority": value for key, value in tokens.items()}


def _apply_grok_context_length_tier(tokens: dict[str, float]) -> dict[str, float]:
    total_input = sum(
        value
        for key, value in tokens.items()
        if key.startswith(("input_tokens", "cached_tokens"))
    )
    if total_input < GROK_LONG_CONTEXT_THRESHOLD:
        return tokens
    return {f"{key}_long": value for key, value in tokens.items()}


# Preprocessors are keyed by provider then model.
# Use "*" for a provider/model default.
def _to_float(value) -> float | None:
    if value is None:
        return None

    try:
        return float(value)
    except Exception:
        return None


def preprocess_openai_audio_minutes_usage(
    *, model: str, usage: dict
) -> dict[str, float] | None:
    if not isinstance(usage, dict):
        return None

    if model in {"gpt-live-1", "gpt-live-1.1"}:
        # Live's cumulative seconds include both active and paused inference.
        # https://developers.openai.com/api/reference/resources/live/
        total = _to_float(usage.get("seconds"))
        active = _to_float(usage.get("active_seconds"))
        paused = _to_float(usage.get("paused_seconds"))
        if total is not None or active is not None or paused is not None:
            if active is None:
                active = max(0.0, (total or 0.0) - (paused or 0.0))
            if paused is None:
                paused = max(0.0, (total or 0.0) - active)
            return {"audio_minutes": active / 60.0, "standby_minutes": paused / 60.0}

    audio_minutes = _to_float(usage.get("audio_minutes"))
    if audio_minutes is not None:
        return {"audio_minutes": audio_minutes}

    audio_seconds = _to_float(usage.get("audio_seconds"))
    if audio_seconds is None:
        audio_seconds = _to_float(usage.get("duration_seconds"))
    if audio_seconds is None:
        audio_seconds = _to_float(usage.get("audio_duration_seconds"))

    if audio_seconds is not None:
        return {"audio_minutes": audio_seconds / 60.0}

    audio_ms = _to_float(usage.get("audio_ms"))
    if audio_ms is None:
        audio_ms = _to_float(usage.get("duration_ms"))
    if audio_ms is None:
        audio_ms = _to_float(usage.get("audio_duration_ms"))

    if audio_ms is not None:
        return {"audio_minutes": audio_ms / 60000.0}

    return preprocess_openai_usage(model="", usage=usage)


def preprocess_grok_usage(*, model: str, usage: dict) -> dict[str, float] | None:
    """Normalize both xAI Responses and Anthropic-compatible Messages usage."""
    if not isinstance(usage, dict):
        return None

    if (
        "cache_read_input_tokens" not in usage
        and "cache_creation_input_tokens" not in usage
    ):
        return preprocess_openai_usage(model=model, usage=usage)

    input_tokens = _to_float(usage.get("input_tokens")) or 0.0
    cache_write_tokens = _to_float(usage.get("cache_creation_input_tokens")) or 0.0
    cached_tokens = _to_float(usage.get("cache_read_input_tokens")) or 0.0
    output_tokens = _to_float(usage.get("output_tokens")) or 0.0
    return {
        "input_tokens": input_tokens + cache_write_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
    }


preprocessors = {
    "openai": {
        "*": preprocess_openai_usage,
        "gpt-realtime-translate": preprocess_openai_audio_minutes_usage,
        "gpt-realtime-whisper": preprocess_openai_audio_minutes_usage,
        "gpt-live-transcribe": preprocess_openai_audio_minutes_usage,
        "gpt-transcribe": preprocess_openai_audio_minutes_usage,
        "gpt-live-1": preprocess_openai_audio_minutes_usage,
        "gpt-live-1.1": preprocess_openai_audio_minutes_usage,
        "whisper-1": preprocess_openai_audio_minutes_usage,
    },
    "anthropic": {
        "*": preprocess_anthropic_usage,
    },
    "grok": {
        "*": preprocess_grok_usage,
    },
}


def _drop_zero_usage_values(tokens: dict[str, float]) -> dict[str, float]:
    return {key: float(value) for key, value in tokens.items() if float(value) != 0.0}


def is_pricing_available(
    *, provider: str, model: str, service_tier: str | None = None
) -> bool:
    provider_table = pricing.get(provider)
    if not isinstance(provider_table, dict):
        return False

    model_table = provider_table.get(model)
    if not isinstance(model_table, dict):
        return False

    if provider not in {"openai", "grok"}:
        return True

    if service_tier is None:
        return True

    tier = str(service_tier).lower()
    if tier in {"standard", "default", ""}:
        return True

    if tier == "fast":
        tier = "priority"
    elif tier not in (
        {"priority"} if provider == "grok" else {"flex", "priority", "ultrafast"}
    ):
        return False

    # Tier is specified: require tier-specific base token pricing.
    return (
        f"input_tokens_{tier}" in model_table and f"output_tokens_{tier}" in model_table
    )


def preprocess(
    *,
    provider: str,
    model: str,
    usage: dict,
    service_tier: str | None = None,
    api_path: str | None = None,
) -> dict[str, float] | None:
    """Normalize/flatten usage to a pricing-compatible token dict.

    This is designed to work for:
    - non-streaming responses (`response["usage"]`)
    - streaming / SSE style usage where usage is tracked incrementally

    Callers should pass only the `usage` object.
    """

    if provider == "openai" and api_path == "/v1/decisions":
        # Decisions bills all input tokens at its endpoint-specific rate, without
        # separate cache or output charges or processing-tier discounts.
        # Source: https://developers.openai.com/api/docs/guides/decisions
        input_tokens = _to_float(usage.get("input_tokens"))
        if input_tokens is None:
            return None
        tokens = {"input_tokens_decisions": input_tokens}
        for key in ("total_tokens", "compute_units"):
            value = _to_float(usage.get(key))
            if value is not None:
                tokens[key] = value
        return (
            _drop_zero_usage_values(
                _apply_openai_context_length_tier(model=model, tokens=tokens)
            )
            or None
        )

    provider_table = preprocessors.get(provider)
    if provider_table is None:
        return None

    pre = provider_table.get(model) or provider_table.get("*")
    if pre is None:
        return None

    tokens = pre(model=model, usage=usage)
    if tokens is None:
        return None

    if provider == "grok":
        # Only the documented provider counters are priced. The generic
        # OpenAI-compatible token parser also flattens numeric detail fields.
        for usage_type in _GROK_SEARCH_USAGE_TYPES:
            tokens.pop(usage_type, None)

    if provider == "openai":
        tier_tokens = _apply_openai_service_tier(
            model=model,
            tokens=tokens,
            service_tier=service_tier,
        )
        tokens = _apply_openai_context_length_tier(
            model=model,
            tokens=tier_tokens,
        )
    elif provider == "grok":
        tokens = _apply_grok_context_length_tier(
            _apply_grok_service_tier(tokens=tokens, service_tier=service_tier)
        )

    details = (
        usage.get("server_side_tool_usage_details") if provider == "grok" else None
    )
    if isinstance(details, dict):
        for usage_type in _GROK_SEARCH_USAGE_TYPES:
            _add_tool_usage(tokens, details.get(usage_type), usage_type)

    if provider in {"anthropic", "grok"} and not (
        isinstance(details, dict) and "web_search_calls" in details
    ):
        server_tools = usage.get("server_tool_use")
        if isinstance(server_tools, dict):
            _add_tool_usage(
                tokens, server_tools.get("web_search_requests"), "web_search_calls"
            )

    filtered_tokens = _drop_zero_usage_values(tokens)
    if len(filtered_tokens) == 0:
        return None

    return filtered_tokens


def _add_tool_usage(tokens: dict[str, float], count: object, usage_type: str) -> None:
    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
        tokens[usage_type] = float(count)


gpt_4_1_pricing = {
    "input_tokens": per_million(2.00),
    "cached_tokens": per_million(0.50),
    "output_tokens": per_million(8.00),
    # Priority
    "input_tokens_priority": per_million(3.50),
    "cached_tokens_priority": per_million(0.875),
    "output_tokens_priority": per_million(14.00),
}

gpt_4_1_mini_pricing = {
    "input_tokens": per_million(0.40),
    "cached_tokens": per_million(0.10),
    "output_tokens": per_million(1.60),
    # Priority
    "input_tokens_priority": per_million(0.70),
    "cached_tokens_priority": per_million(0.175),
    "output_tokens_priority": per_million(2.80),
}

gpt_4_1_nano_pricing = {
    "input_tokens": per_million(0.10),
    "cached_tokens": per_million(0.025),
    "output_tokens": per_million(0.40),
    # Priority
    "input_tokens_priority": per_million(0.20),
    "cached_tokens_priority": per_million(0.05),
    "output_tokens_priority": per_million(0.80),
}


o1_pricing = {
    # Standard
    "input_tokens": per_million(15.00),
    "cached_tokens": per_million(7.50),
    "output_tokens": per_million(60.00),
    "reasoning_tokens": per_million(60.00),
}

o1_mini_pricing = {
    "input_tokens": per_million(1.10),
    "cached_tokens": per_million(0.55),
    "output_tokens": per_million(4.40),
    "reasoning_tokens": per_million(4.40),
}

# o3 standard pricing.
# Source: https://platform.openai.com/docs/pricing
o3_pricing = {
    # Standard
    "input_tokens": per_million(2.00),
    "cached_tokens": per_million(0.50),
    "output_tokens": per_million(8.00),
    "reasoning_tokens": per_million(8.00),
    # Flex
    "input_tokens_flex": per_million(1.00),
    "cached_tokens_flex": per_million(0.25),
    "output_tokens_flex": per_million(4.00),
    "reasoning_tokens_flex": per_million(4.00),
    # Priority
    "input_tokens_priority": per_million(3.50),
    "cached_tokens_priority": per_million(0.875),
    "output_tokens_priority": per_million(14.00),
    "reasoning_tokens_priority": per_million(14.00),
}

# o3-deep-research pricing.
# Source: https://platform.openai.com/docs/pricing
o3_deep_research_pricing = {
    "input_tokens": per_million(10.00),
    "cached_tokens": per_million(2.50),
    "output_tokens": per_million(40.00),
    "reasoning_tokens": per_million(40.00),
}

o3_mini_pricing = {
    "input_tokens": per_million(1.10),
    "cached_tokens": per_million(0.55),
    "output_tokens": per_million(4.40),
    "reasoning_tokens": per_million(4.40),
}

o4_mini_pricing = {
    # Standard
    "input_tokens": per_million(1.10),
    "cached_tokens": per_million(0.275),
    "output_tokens": per_million(4.40),
    "reasoning_tokens": per_million(4.40),
    # Flex
    "input_tokens_flex": per_million(0.55),
    "cached_tokens_flex": per_million(0.138),
    "output_tokens_flex": per_million(2.20),
    "reasoning_tokens_flex": per_million(2.20),
    # Priority
    "input_tokens_priority": per_million(2.00),
    "cached_tokens_priority": per_million(0.50),
    "output_tokens_priority": per_million(8.00),
    "reasoning_tokens_priority": per_million(8.00),
}

gpt_5_pricing = {
    # Standard
    "input_tokens": per_million(1.25),
    "cached_tokens": per_million(0.125),
    "output_tokens": per_million(10.00),
    # Flex
    "input_tokens_flex": per_million(0.625),
    "cached_tokens_flex": per_million(0.0625),
    "output_tokens_flex": per_million(5.00),
    # Priority
    "input_tokens_priority": per_million(2.50),
    "cached_tokens_priority": per_million(0.25),
    "output_tokens_priority": per_million(20.00),
}

gpt_5_1_pricing = {
    # Standard
    "input_tokens": per_million(1.25),
    "cached_tokens": per_million(0.125),
    "output_tokens": per_million(10.00),
    # Flex
    "input_tokens_flex": per_million(0.625),
    "cached_tokens_flex": per_million(0.0625),
    "output_tokens_flex": per_million(5.00),
    # Priority
    "input_tokens_priority": per_million(2.50),
    "cached_tokens_priority": per_million(0.25),
    "output_tokens_priority": per_million(20.00),
}

gpt_5_2_pricing = {
    # Standard
    "input_tokens": per_million(1.75),
    "cached_tokens": per_million(0.175),
    "output_tokens": per_million(14.00),
    # Flex
    "input_tokens_flex": per_million(0.875),
    "cached_tokens_flex": per_million(0.0875),
    "output_tokens_flex": per_million(7.00),
    # Priority
    "input_tokens_priority": per_million(3.50),
    "cached_tokens_priority": per_million(0.35),
    "output_tokens_priority": per_million(28.00),
}

# https://developers.openai.com/api/docs/models/gpt-5.2-pro
gpt_5_2_pro_pricing = {
    "input_tokens": per_million(21.00),
    "output_tokens": per_million(168.00),
}

gpt_5_3_pricing = {
    # Standard
    "input_tokens": per_million(1.75),
    "cached_tokens": per_million(0.175),
    "output_tokens": per_million(14.00),
    # Flex
    "input_tokens_flex": per_million(0.875),
    "cached_tokens_flex": per_million(0.0875),
    "output_tokens_flex": per_million(7.00),
    # Priority
    "input_tokens_priority": per_million(3.50),
    "cached_tokens_priority": per_million(0.35),
    "output_tokens_priority": per_million(28.00),
}

gpt_5_4_pricing = {
    # Standard
    "input_tokens": per_million(2.50),
    "cached_tokens": per_million(0.25),
    "output_tokens": per_million(15.00),
    # Flex
    "input_tokens_flex": per_million(1.25),
    "cached_tokens_flex": per_million(0.125),
    "output_tokens_flex": per_million(7.50),
    # Priority
    "input_tokens_priority": per_million(5.00),
    "cached_tokens_priority": per_million(0.50),
    "output_tokens_priority": per_million(30.00),
    # Context-length pricing (>272K input tokens in session)
    "input_tokens_long": per_million(5.00),
    "cached_tokens_long": per_million(0.50),
    "output_tokens_long": per_million(22.50),
    "input_tokens_flex_long": per_million(2.50),
    "cached_tokens_flex_long": per_million(0.25),
    "output_tokens_flex_long": per_million(11.25),
}

gpt_5_4_mini_pricing = {
    # Standard
    "input_tokens": per_million(0.75),
    "cached_tokens": per_million(0.075),
    "output_tokens": per_million(4.50),
    # Flex
    "input_tokens_flex": per_million(0.375),
    "cached_tokens_flex": per_million(0.0375),
    "output_tokens_flex": per_million(2.25),
    # Priority
    "input_tokens_priority": per_million(1.50),
    "cached_tokens_priority": per_million(0.15),
    "output_tokens_priority": per_million(9.00),
}

gpt_5_4_nano_pricing = {
    # Standard
    "input_tokens": per_million(0.20),
    "cached_tokens": per_million(0.02),
    "output_tokens": per_million(1.25),
    # Flex
    "input_tokens_flex": per_million(0.10),
    "cached_tokens_flex": per_million(0.01),
    "output_tokens_flex": per_million(0.625),
}

gpt_5_4_pro_pricing = {
    # Standard
    "input_tokens": per_million(30.00),
    "output_tokens": per_million(180.00),
    # Flex
    "input_tokens_flex": per_million(15.00),
    "output_tokens_flex": per_million(90.00),
    # Standard long context
    "input_tokens_long": per_million(60.00),
    "output_tokens_long": per_million(270.00),
    # Flex long context
    "input_tokens_flex_long": per_million(30.00),
    "output_tokens_flex_long": per_million(135.00),
}

# Source: https://openai.com/index/introducing-gpt-5-5/
# The release announcement publishes input/output pricing and tier multipliers.
# Cached-input pricing follows the existing GPT-5 family pricing pattern.
gpt_5_5_pricing = {
    # Standard
    "input_tokens": per_million(5.00),
    "cached_tokens": per_million(0.50),
    "output_tokens": per_million(30.00),
    # Image generation tool tokens use the default GPT Image 2 pricing.
    "image_input_tokens": per_million(8.00),
    "image_cached_tokens": per_million(2.00),
    "image_output_tokens": per_million(30.00),
    # Flex
    "input_tokens_flex": per_million(2.50),
    "cached_tokens_flex": per_million(0.25),
    "output_tokens_flex": per_million(15.00),
    # Priority
    "input_tokens_priority": per_million(12.50),
    "cached_tokens_priority": per_million(1.25),
    "output_tokens_priority": per_million(75.00),
    # Context-length pricing (>272K input tokens in session)
    "input_tokens_long": per_million(10.00),
    "cached_tokens_long": per_million(1.00),
    "output_tokens_long": per_million(45.00),
    "input_tokens_flex_long": per_million(5.00),
    "cached_tokens_flex_long": per_million(0.50),
    "output_tokens_flex_long": per_million(22.50),
}

gpt_5_5_pro_pricing = {
    # GPT-5.5 Pro does not offer a cached-input discount.
    "input_tokens": per_million(30.00),
    "output_tokens": per_million(180.00),
    # Flex is available for short-context requests.
    "input_tokens_flex": per_million(15.00),
    "output_tokens_flex": per_million(90.00),
    # Standard long context
    "input_tokens_long": per_million(60.00),
    "output_tokens_long": per_million(270.00),
}


# https://developers.openai.com/api/docs/pricing
# Fast mode uses the legacy Priority token keys for historical usage reports.
_OPENAI_TIER_MULTIPLIERS = {
    "flex": 0.5,
    "priority": 2,
    "ultrafast": 6,
    "ultrafast_promo": 3,
}


def openai_cached_text_pricing(
    *,
    input_price: float,
    output_price: float,
    cache_read_multiplier: float = 0.10,
    tiers: tuple[str, ...] = ("flex", "priority"),
    cache_writes: bool = True,
    audio_input: bool = False,
    image_generation: bool = True,
) -> dict[str, float]:
    rates = {}
    for context, input_factor, output_factor in (("", 1, 1), ("_long", 2, 1.5)):
        for tier in ("", *tiers):
            multiplier = _OPENAI_TIER_MULTIPLIERS[tier] if tier else 1
            suffix = f"_{tier}{context}" if tier else context
            input_rate = per_million(input_price * input_factor) * multiplier
            cached_rate = (
                per_million(input_price * cache_read_multiplier * input_factor)
                * multiplier
            )
            rates[f"input_tokens{suffix}"] = input_rate
            rates[f"cached_tokens{suffix}"] = cached_rate
            if cache_writes:
                rates[f"cache_write_tokens{suffix}"] = (
                    per_million(input_price * input_factor * 1.25) * multiplier
                )
                rates[f"cache_write_tokens_12h{suffix}"] = (
                    per_million(input_price * input_factor * 2.5) * multiplier
                )
            if audio_input:
                # OpenAI's reported billable audio tokens already include the audio multiplier.
                rates[f"audio_input_tokens{suffix}"] = input_rate
                rates[f"audio_cached_tokens{suffix}"] = cached_rate
            rates[f"output_tokens{suffix}"] = (
                per_million(output_price * output_factor) * multiplier
            )

    if image_generation:
        # Image generation is billed separately from the text model's service tier.
        rates.update(
            image_input_tokens=per_million(8.00),
            image_cached_tokens=per_million(2.00),
            image_output_tokens=per_million(30.00),
        )
    return rates


gpt_5_6_sol_pricing = openai_cached_text_pricing(input_price=4.00, output_price=20.00)
gpt_5_6_terra_pricing = openai_cached_text_pricing(input_price=2.00, output_price=12.00)
gpt_5_6_luna_pricing = openai_cached_text_pricing(input_price=0.20, output_price=1.20)

gpt_6_astra_pricing = openai_cached_text_pricing(
    input_price=10.00, output_price=50.00, tiers=("flex", "priority", "ultrafast")
)
gpt_6_sol_pricing = openai_cached_text_pricing(input_price=2.00, output_price=10.00)
gpt_6_1_sol_pricing = openai_cached_text_pricing(
    input_price=2.00,
    output_price=10.00,
    cache_read_multiplier=0.05,
    tiers=("flex", "priority", "ultrafast"),
)
gpt_6_1_terra_pricing = openai_cached_text_pricing(
    input_price=1.00, output_price=5.00, cache_read_multiplier=0.05
)
gpt_6_luna_pricing = openai_cached_text_pricing(input_price=0.10, output_price=0.50)

# GPT-6.2 and 6.3 have no Flex tier. Only GPT-6.2 offers promotional Ultrafast.
gpt_6_2_astra_pricing = openai_cached_text_pricing(
    input_price=8.00,
    output_price=40.00,
    cache_read_multiplier=0.05,
    tiers=("priority", "ultrafast", "ultrafast_promo"),
)
gpt_6_2_sol_pricing = openai_cached_text_pricing(
    input_price=2.00,
    output_price=10.00,
    cache_read_multiplier=0.05,
    tiers=("priority", "ultrafast", "ultrafast_promo"),
)
gpt_6_3_astra_pricing = openai_cached_text_pricing(
    input_price=8.00,
    output_price=40.00,
    cache_read_multiplier=0.05,
    tiers=("priority",),
    audio_input=True,
)


# Specialized configurations have their own tier and cache-write availability.
# https://developers.openai.com/api/docs/pricing#specialized-models
def openai_specialized_pricing(
    input_price: float,
    output_price: float,
    cache_read_multiplier: float,
    *,
    fast: bool = False,
    cache_writes: bool = True,
) -> dict[str, float]:
    return openai_cached_text_pricing(
        input_price=input_price,
        output_price=output_price,
        cache_read_multiplier=cache_read_multiplier,
        tiers=("priority",) if fast else (),
        cache_writes=cache_writes,
        image_generation=False,
    )


gpt_6_2_astra_healthcare_pricing = openai_specialized_pricing(
    8.00, 40.00, 0.05, fast=True
)
gpt_rosalind_pricing = {
    "input_tokens": per_million(5.00),
    "cached_tokens": per_million(0.50),
    "output_tokens": per_million(25.00),
}


# Codex mini pricing.
# Source: https://platform.openai.com/docs/pricing
codex_mini_pricing = {
    "input_tokens": per_million(1.50),
    "cached_tokens": per_million(0.375),
    "output_tokens": per_million(6.00),
}

gpt_mini_pricing = {
    # Standard
    "input_tokens": per_million(0.25),
    "cached_tokens": per_million(0.025),
    "output_tokens": per_million(2.00),
    # Flex
    "input_tokens_flex": per_million(0.125),
    "cached_tokens_flex": per_million(0.0125),
    "output_tokens_flex": per_million(1.00),
    # Priority
    "input_tokens_priority": per_million(0.45),
    "cached_tokens_priority": per_million(0.045),
    "output_tokens_priority": per_million(3.60),
}

gpt_nano_pricing = {
    # Standard
    "input_tokens": per_million(0.05),
    "cached_tokens": per_million(0.005),
    "output_tokens": per_million(0.40),
    # Flex
    "input_tokens_flex": per_million(0.025),
    "cached_tokens_flex": per_million(0.0025),
    "output_tokens_flex": per_million(0.20),
}

gpt_realtime_pricing = {
    "input_tokens": per_million(4.00),
    "cached_tokens": per_million(0.40),
    "output_tokens": per_million(16.00),
    "audio_input_tokens": per_million(32.00),
    "audio_cached_tokens": per_million(0.40),
    "audio_output_tokens": per_million(64.00),
    "image_input_tokens": per_million(5.00),
    "image_cached_tokens": per_million(0.50),
}

gpt_realtime_2_pricing = {
    # Text tokens
    "input_tokens": per_million(4.00),
    "cached_tokens": per_million(0.40),
    "output_tokens": per_million(24.00),
    "reasoning_tokens": per_million(24.00),
    # Audio tokens
    "audio_input_tokens": per_million(32.00),
    "audio_cached_tokens": per_million(0.40),
    "audio_output_tokens": per_million(64.00),
    # Image tokens
    "image_input_tokens": per_million(5.00),
    "image_cached_tokens": per_million(0.50),
}


# Anthropic pricing (Claude API).
# Source: https://platform.claude.com/docs/en/about-claude/pricing
# Notes:
# - `cache_creation_input_tokens` == prompt cache writes (default 5m TTL).
# - `cache_read_input_tokens` == prompt cache reads/hits.
# - One-hour writes cost 2x input. Fast mode doubles all token rates, including cache.
def _anthropic_rates(model: str, base: dict[str, float]) -> dict[str, float]:
    rates = {**base, "cache_creation_input_tokens_1h": 2 * base["input_tokens"]}
    if "input_tokens_long" in base:
        rates["cache_creation_input_tokens_1h_long"] = 2 * base["input_tokens_long"]
    if model in ANTHROPIC_FAST_MODELS:
        rates.update({f"{key}_fast": 2 * price for key, price in rates.items()})
    return rates


claude_opus_4_6_pricing = {
    "input_tokens": per_million(5.00),
    "cache_creation_input_tokens": per_million(6.25),
    "cache_read_input_tokens": per_million(0.50),
    "output_tokens": per_million(25.00),
}

claude_opus_4_7_pricing = claude_opus_4_6_pricing

claude_opus_4_8_pricing = claude_opus_4_6_pricing

claude_opus_4_5_pricing = {
    "input_tokens": per_million(5.00),
    "cache_creation_input_tokens": per_million(6.25),
    "cache_read_input_tokens": per_million(0.50),
    "output_tokens": per_million(25.00),
}

claude_sonnet_4_5_pricing = {
    # Standard pricing (<= 200K total input tokens)
    "input_tokens": per_million(3.00),
    "cache_creation_input_tokens": per_million(3.75),
    "cache_read_input_tokens": per_million(0.30),
    "output_tokens": per_million(15.00),
    # Long-context pricing (> 200K total input tokens)
    "input_tokens_long": per_million(6.00),
    "cache_creation_input_tokens_long": per_million(7.50),
    "cache_read_input_tokens_long": per_million(0.60),
    "output_tokens_long": per_million(22.50),
}

claude_sonnet_4_6_pricing = {
    "input_tokens": per_million(3.00),
    "cache_creation_input_tokens": per_million(3.75),
    "cache_read_input_tokens": per_million(0.30),
    "output_tokens": per_million(15.00),
}

# The launch pricing became permanent on August 10, 2026.
claude_sonnet_5_pricing = {
    "input_tokens": per_million(2.00),
    "cache_creation_input_tokens": per_million(2.50),
    "cache_read_input_tokens": per_million(0.20),
    "output_tokens": per_million(10.00),
}

claude_sonnet_5_5_pricing = {
    **claude_sonnet_5_pricing,
    "cache_read_input_tokens": per_million(0.10),
}
claude_opus_5_pricing = claude_opus_4_8_pricing
claude_opus_5_5_pricing = {
    "input_tokens": per_million(4.00),
    "cache_creation_input_tokens": per_million(5.00),
    "cache_read_input_tokens": per_million(0.20),
    "output_tokens": per_million(20.00),
}
claude_fable_5_pricing = {
    "input_tokens": per_million(10.00),
    "cache_creation_input_tokens": per_million(12.50),
    "cache_read_input_tokens": per_million(1.00),
    "output_tokens": per_million(50.00),
}
claude_fable_5_1_pricing = {
    **claude_fable_5_pricing,
    "cache_read_input_tokens": per_million(0.25),
}
claude_fable_5_2_pricing = {
    "input_tokens": per_million(8.00),
    "cache_creation_input_tokens": per_million(10.00),
    "cache_read_input_tokens": per_million(0.20),
    "output_tokens": per_million(40.00),
}

claude_haiku_5_5_pricing = {
    "input_tokens": per_million(0.10),
    "cache_creation_input_tokens": per_million(0.125),
    "cache_read_input_tokens": per_million(0.01),
    "output_tokens": per_million(0.50),
    # Anthropic applies these rates to the full request above 100K prompt tokens.
    "input_tokens_long": per_million(0.50),
    "cache_creation_input_tokens_long": per_million(0.625),
    "cache_read_input_tokens_long": per_million(0.05),
    "output_tokens_long": per_million(2.50),
}
claude_haiku_4_5_pricing = {
    "input_tokens": per_million(1.00),
    "cache_creation_input_tokens": per_million(1.25),
    "cache_read_input_tokens": per_million(0.10),
    "output_tokens": per_million(5.00),
}

claude_opus_4_pricing = {
    "input_tokens": per_million(15.00),
    "cache_creation_input_tokens": per_million(18.75),
    "cache_read_input_tokens": per_million(1.50),
    "output_tokens": per_million(75.00),
}

claude_sonnet_4_pricing = {
    # Standard pricing (<= 200K total input tokens)
    "input_tokens": per_million(3.00),
    "cache_creation_input_tokens": per_million(3.75),
    "cache_read_input_tokens": per_million(0.30),
    "output_tokens": per_million(15.00),
    # Long-context pricing (> 200K total input tokens)
    "input_tokens_long": per_million(6.00),
    "cache_creation_input_tokens_long": per_million(7.50),
    "cache_read_input_tokens_long": per_million(0.60),
    "output_tokens_long": per_million(22.50),
}

claude_haiku_3_5_pricing = {
    "input_tokens": per_million(0.80),
    "cache_creation_input_tokens": per_million(1.00),
    "cache_read_input_tokens": per_million(0.08),
    "output_tokens": per_million(4.00),
}

claude_haiku_3_pricing = {
    "input_tokens": per_million(0.25),
    "cache_creation_input_tokens": per_million(0.30),
    "cache_read_input_tokens": per_million(0.03),
    "output_tokens": per_million(1.25),
}

computer_use_preview_pricing = {
    "input_tokens": per_million(3.0),
    "output_tokens": per_million(12.0),
}


def grok_text_pricing(
    *, input_price: float, cached_price: float, output_price: float
) -> dict[str, float]:
    """xAI standard, priority (2x), and >=200K long-context token rates."""
    return {
        "input_tokens": per_million(input_price),
        "cached_tokens": per_million(cached_price),
        "output_tokens": per_million(output_price),
        "input_tokens_priority": per_million(input_price * 2),
        "cached_tokens_priority": per_million(cached_price * 2),
        "output_tokens_priority": per_million(output_price * 2),
        "input_tokens_long": per_million(input_price * 2),
        "cached_tokens_long": per_million(cached_price * 2),
        "output_tokens_long": per_million(output_price * 2),
        "input_tokens_priority_long": per_million(input_price * 4),
        "cached_tokens_priority_long": per_million(cached_price * 4),
        "output_tokens_priority_long": per_million(output_price * 4),
    }


gpt_image_2_pricing = {
    # Text tokens
    "input_tokens": per_million(5.00),
    "cached_tokens": per_million(1.25),
    # Image tokens
    "image_input_tokens": per_million(8.00),
    "image_cached_tokens": per_million(2.00),
    "image_output_tokens": per_million(30.00),
}

gpt_audio_pricing = {
    "input_tokens": per_million(2.50),
    "output_tokens": per_million(10.00),
    "audio_input_tokens": per_million(32.00),
    "audio_output_tokens": per_million(64.00),
}

gpt_live_pricing = {"audio_minutes": 0.05, "standby_minutes": 0.02}

gpt_realtime_mini_pricing = {
    "input_tokens": per_million(0.60),
    "cached_tokens": per_million(0.06),
    "output_tokens": per_million(2.40),
    "audio_input_tokens": per_million(10.00),
    "audio_cached_tokens": per_million(0.30),
    "audio_output_tokens": per_million(20.00),
    "image_input_tokens": per_million(0.80),
    "image_cached_tokens": per_million(0.08),
}

pricing = {
    "openai": {
        # Image models
        # Source: https://developers.openai.com/api/docs/pricing
        "gpt-image-2": gpt_image_2_pricing,
        "gpt-image-2.5-sunburst": gpt_image_2_pricing,
        "gpt-image-2.5-flare": gpt_image_2_pricing,
        "gpt-image-2.6-sunburst": gpt_image_2_pricing,
        "gpt-image-2.6-flare": gpt_image_2_pricing,
        "gpt-image-1.5": {
            # Text tokens
            "input_tokens": per_million(5.00),
            "cached_tokens": per_million(1.25),
            "output_tokens": per_million(10.00),
            # Image tokens
            "image_input_tokens": per_million(8.00),
            "image_cached_tokens": per_million(2.00),
            "image_output_tokens": per_million(32.00),
        },
        "chatgpt-image-latest": {
            "input_tokens": per_million(5.00),
            "cached_tokens": per_million(1.25),
            "output_tokens": per_million(10.00),
            "image_input_tokens": per_million(8.00),
            "image_cached_tokens": per_million(2.00),
            "image_output_tokens": per_million(32.00),
        },
        "gpt-image-1": {
            "input_tokens": per_million(5.00),
            "cached_tokens": per_million(1.25),
            # Image token rates
            "image_input_tokens": per_million(10.00),
            "image_cached_tokens": per_million(2.50),
            "image_output_tokens": per_million(40.00),
        },
        "gpt-image-1-mini": {
            "input_tokens": per_million(2.00),
            "cached_tokens": per_million(0.20),
            "image_input_tokens": per_million(2.50),
            "image_cached_tokens": per_million(0.25),
            "image_output_tokens": per_million(8.00),
        },
        # Embeddings
        "text-embedding-3-small": {
            "input_tokens": per_million(0.02),
        },
        "text-embedding-3-large": {
            "input_tokens": per_million(0.13),
        },
        "text-embedding-ada-002": {
            "input_tokens": per_million(0.10),
        },
        # Video (Sora)
        "sora-2": {
            "video_seconds_720p": 0.10,
        },
        "sora-2-pro": {
            "video_seconds_720p": 0.30,
            "video_seconds_1024": 0.50,
        },
        # Audio
        "gpt-audio-1.5": gpt_audio_pricing,
        "gpt-audio": gpt_audio_pricing,
        "gpt-audio-mini": {
            "input_tokens": per_million(0.60),
            "output_tokens": per_million(2.40),
            "audio_input_tokens": per_million(10.00),
            "audio_output_tokens": per_million(20.00),
        },
        "gpt-realtime": gpt_realtime_pricing,
        "gpt-realtime-1.5": gpt_realtime_pricing,
        "gpt-realtime-2.1-mini": gpt_realtime_mini_pricing,
        "gpt-realtime-mini": gpt_realtime_mini_pricing,
        # Realtime 2
        # Source: https://openai.com/api/pricing/
        "gpt-realtime-2.1": gpt_realtime_2_pricing,
        "gpt-realtime-2": gpt_realtime_2_pricing,
        "gpt-realtime-translate": {
            "audio_minutes": 0.034,
        },
        "gpt-realtime-whisper": {
            "audio_minutes": 0.017,
        },
        "gpt-live-transcribe": {"audio_minutes": 0.017},
        "gpt-transcribe": {"audio_minutes": 0.0045},
        "gpt-live-1.1": gpt_live_pricing,
        "gpt-live-1": gpt_live_pricing,
        # Speech / transcription (STT + TTS)
        # Source: https://platform.openai.com/docs/pricing
        "gpt-4o-mini-tts": {
            "input_tokens": per_million(0.60),
            "audio_output_tokens": per_million(12.00),
        },
        "gpt-4o-transcribe": {
            "input_tokens": per_million(2.50),
            "output_tokens": per_million(10.00),
            "audio_input_tokens": per_million(2.50),
        },
        "gpt-4o-transcribe-diarize": {
            "input_tokens": per_million(2.50),
            "output_tokens": per_million(10.00),
            "audio_input_tokens": per_million(2.50),
        },
        "gpt-4o-mini-transcribe": {
            "input_tokens": per_million(1.25),
            "output_tokens": per_million(5.00),
            "audio_input_tokens": per_million(1.25),
        },
        # Legacy speech models
        "whisper-1": {
            "audio_minutes": 0.006,
        },
        "tts-1": {
            "input_characters": per_million(15.00),
        },
        "tts-1-hd": {
            "input_characters": per_million(30.00),
        },
        "gpt-5": gpt_5_pricing,
        "gpt-6.3-astra": gpt_6_3_astra_pricing,
        "gpt-6.2-astra": gpt_6_2_astra_pricing,
        "gpt-6.2-sol": gpt_6_2_sol_pricing,
        "gpt-6.1-sol": gpt_6_1_sol_pricing,
        "gpt-6.1-terra": gpt_6_1_terra_pricing,
        "gpt-6-astra": gpt_6_astra_pricing,
        "gpt-6-sol": gpt_6_sol_pricing,
        "gpt-6-luna": {
            **gpt_6_luna_pricing,
            # Decisions has input-only pricing, including the long-context 2x rate.
            # Source: https://developers.openai.com/api/docs/guides/decisions
            "input_tokens_decisions": per_million(0.10),
            "input_tokens_decisions_long": per_million(0.20),
        },
        "gpt-6.3-astra-healthcare": gpt_6_2_astra_healthcare_pricing,
        "gpt-6.2-astra-healthcare": gpt_6_2_astra_healthcare_pricing,
        "gpt-6.2-sol-healthcare": openai_specialized_pricing(
            2.00, 10.00, 0.05, fast=True
        ),
        "gpt-6.1-sol-healthcare": openai_specialized_pricing(
            2.00, 10.00, 0.05, fast=True, cache_writes=False
        ),
        "gpt-6.1-terra-healthcare": openai_specialized_pricing(
            1.00, 5.00, 0.05, fast=True
        ),
        "gpt-6-astra-healthcare": openai_specialized_pricing(
            10.00, 50.00, 0.10, fast=True, cache_writes=False
        ),
        "gpt-6-luna-healthcare": openai_specialized_pricing(
            0.10, 0.50, 0.10, fast=True
        ),
        "gpt-6.2-astra-law": openai_specialized_pricing(8.00, 40.00, 0.05),
        "gpt-6-astra-law": openai_specialized_pricing(
            10.00, 50.00, 0.10, cache_writes=False
        ),
        "gpt-6-rosalind": openai_specialized_pricing(10.00, 50.00, 0.10),
        "gpt-rosalind-research": gpt_rosalind_pricing,
        "gpt-rosalind-discovery": gpt_rosalind_pricing,
        "gpt-6-cyber": openai_specialized_pricing(20.00, 100.00, 0.10),
        "gpt-5.5-cyber-preview": {
            "input_tokens": per_million(12.50),
            "cached_tokens": per_million(1.25),
            "output_tokens": per_million(75.00),
        },
        "chat-latest": {
            "input_tokens": per_million(5.00),
            "cached_tokens": per_million(0.50),
            "output_tokens": per_million(30.00),
        },
        "gpt-5-search-api": {
            "input_tokens": per_million(1.25),
            "cached_tokens": per_million(0.125),
            "output_tokens": per_million(10.00),
        },
        "gpt-5.6-cyber": {
            "input_tokens": per_million(12.50),
            "cached_tokens": per_million(1.25),
            "cache_write_tokens": per_million(15.625),
            "cache_write_tokens_12h": per_million(31.25),
            "output_tokens": per_million(75.00),
        },
        "gpt-5.6": gpt_5_6_sol_pricing,
        "gpt-5.6-sol": gpt_5_6_sol_pricing,
        "gpt-5.6-terra": gpt_5_6_terra_pricing,
        "gpt-5.6-luna": gpt_5_6_luna_pricing,
        "gpt-5.5": gpt_5_5_pricing,
        "gpt-5.5-2026-04-23": gpt_5_5_pricing,
        "gpt-5.5-pro": gpt_5_5_pro_pricing,
        "gpt-5.5-pro-2026-04-23": gpt_5_5_pro_pricing,
        "gpt-5.4": gpt_5_4_pricing,
        "gpt-5.4-2026-03-05": gpt_5_4_pricing,
        "gpt-5.4-pro": gpt_5_4_pro_pricing,
        "gpt-5.4-pro-2026-03-05": gpt_5_4_pro_pricing,
        "gpt-5.4-mini": gpt_5_4_mini_pricing,
        "gpt-5.4-mini-2026-03-17": gpt_5_4_mini_pricing,
        "gpt-5.2": gpt_5_2_pricing,
        "gpt-5.2-pro": gpt_5_2_pro_pricing,
        "gpt-5.2-pro-2025-12-11": gpt_5_2_pro_pricing,
        "computer-use-preview": computer_use_preview_pricing,
        "gpt-5.3-codex": gpt_5_3_pricing,
        "gpt-5.2-codex": gpt_5_2_pricing,
        "gpt-5.2-chat-latest": gpt_5_2_pricing,
        "gpt-5.2-2025-12-11": gpt_5_2_pricing,
        "gpt-5.1": gpt_5_1_pricing,
        "gpt-5.1-2025-11-13": gpt_5_1_pricing,
        "gpt-5.1-codex": gpt_5_1_pricing,
        "gpt-5.1-codex-max": gpt_5_1_pricing,
        "gpt-5.1-codex-mini": gpt_mini_pricing,
        "gpt-5.1-mini": gpt_mini_pricing,
        "gpt-5-2025-08-07": gpt_5_pricing,
        "gpt-5-codex": gpt_5_pricing,
        "gpt-5-mini": gpt_mini_pricing,
        "gpt-5-mini-2025-08-07": gpt_mini_pricing,
        "gpt-5.4-nano": gpt_5_4_nano_pricing,
        "gpt-5.4-nano-2026-03-17": gpt_5_4_nano_pricing,
        "gpt-5-nano": gpt_nano_pricing,
        "gpt-5-nano-2025-08-07": gpt_nano_pricing,
        "gpt-4.5-preview": {
            "input_tokens": per_million(75.00),
            "cached_tokens": per_million(37.50),
            "output_tokens": per_million(150.00),
        },
        "gpt-4o": {
            # Standard
            "input_tokens": per_million(2.50),
            "cached_tokens": per_million(1.25),
            "output_tokens": per_million(10.00),
            # Priority
            "input_tokens_priority": per_million(4.25),
            "cached_tokens_priority": per_million(2.125),
            "output_tokens_priority": per_million(17.00),
        },
        # Older snapshot had different rates.
        # Source: https://platform.openai.com/docs/pricing
        "gpt-4o-2024-05-13": {
            # Standard
            "input_tokens": per_million(5.00),
            "output_tokens": per_million(15.00),
            # Priority
            "input_tokens_priority": per_million(8.75),
            "output_tokens_priority": per_million(26.25),
        },
        "gpt-4.1": gpt_4_1_pricing,
        "gpt-4.1-2025-04-14": gpt_4_1_pricing,
        "gpt-4.1-mini": gpt_4_1_mini_pricing,
        "gpt-4.1-mini-2025-04-14": gpt_4_1_mini_pricing,
        "gpt-4.1-nano": gpt_4_1_nano_pricing,
        "gpt-4.1-nano-2025-04-14": gpt_4_1_nano_pricing,
        "gpt-4o-audio-preview": {
            # Text tokens (cached input is not offered for this model)
            "input_tokens": per_million(2.50),
            "output_tokens": per_million(10.00),
            # Audio tokens (cached input is not offered for this model)
            "audio_input_tokens": per_million(40.00),
            "audio_output_tokens": per_million(80.00),
        },
        "gpt-4o-realtime-preview": {
            # Text tokens
            "input_tokens": per_million(5.00),
            "cached_tokens": per_million(2.50),
            "output_tokens": per_million(20.00),
            # Audio tokens
            "audio_input_tokens": per_million(40.00),
            "audio_cached_tokens": per_million(2.50),
            "audio_output_tokens": per_million(80.00),
        },
        "gpt-4o-mini": {
            # Standard
            "input_tokens": per_million(0.15),
            "cached_tokens": per_million(0.075),
            "output_tokens": per_million(0.60),
            # Priority
            "input_tokens_priority": per_million(0.25),
            "cached_tokens_priority": per_million(0.125),
            "output_tokens_priority": per_million(1.00),
        },
        "gpt-4o-mini-audio-preview": {
            # Text tokens (cached input is not offered for this model)
            "input_tokens": per_million(0.15),
            "output_tokens": per_million(0.60),
            # Audio tokens (cached input is not offered for this model)
            "audio_input_tokens": per_million(10.00),
            "audio_output_tokens": per_million(20.00),
        },
        "gpt-4o-mini-realtime-preview": {
            # Text tokens
            "input_tokens": per_million(0.60),
            "cached_tokens": per_million(0.30),
            "output_tokens": per_million(2.40),
            # Audio tokens
            "audio_input_tokens": per_million(10.00),
            "audio_cached_tokens": per_million(0.30),
            "audio_output_tokens": per_million(20.00),
        },
        # Codex
        # Source: https://platform.openai.com/docs/pricing
        "codex-mini-latest": codex_mini_pricing,
        "o1": o1_pricing,
        "o1-2024-12-17": o1_pricing,
        "o1-preview": o1_pricing,
        "o1-preview-2024-09-12": o1_pricing,
        "o1-mini": o1_mini_pricing,
        "o1-mini-2024-09-12": o1_mini_pricing,
        "o3": o3_pricing,
        "o3-2025-04-16": o3_pricing,
        "o3-deep-research": o3_deep_research_pricing,
        "o3-mini": o3_mini_pricing,
        "o3-mini-2025-01-31": o3_mini_pricing,
        "o4-mini": o4_mini_pricing,
        "o4-mini-2025-01-31": o4_mini_pricing,
    },
    "anthropic": {
        "claude-fable-5-2": claude_fable_5_2_pricing,
        "claude-mythos-5-2": claude_fable_5_2_pricing,
        "claude-fable-5-1": claude_fable_5_1_pricing,
        "claude-mythos-5-1": claude_fable_5_1_pricing,
        "claude-fable-5": claude_fable_5_pricing,
        "claude-mythos-5": claude_fable_5_pricing,
        "claude-opus-5-5": claude_opus_5_5_pricing,
        "claude-opus-5": claude_opus_5_pricing,
        "claude-sonnet-5-5": claude_sonnet_5_5_pricing,
        "claude-haiku-5-5": claude_haiku_5_5_pricing,
        # Latest model aliases
        "claude-opus-4-8": claude_opus_4_8_pricing,
        "claude-opus-4-7": claude_opus_4_7_pricing,
        "claude-opus-4-6": claude_opus_4_6_pricing,
        "claude-opus-4-5": claude_opus_4_5_pricing,
        "claude-sonnet-5": claude_sonnet_5_pricing,
        "claude-sonnet-4-6": claude_sonnet_4_6_pricing,
        "claude-sonnet-4-5": claude_sonnet_4_5_pricing,
        "claude-haiku-4-5": claude_haiku_4_5_pricing,
        # Latest model snapshots (from models overview)
        "claude-opus-4-5-20251101": claude_opus_4_5_pricing,
        "claude-sonnet-4-5-20250929": claude_sonnet_4_5_pricing,
        "claude-haiku-4-5-20251001": claude_haiku_4_5_pricing,
        # Legacy models / aliases
        "claude-opus-4-1": claude_opus_4_pricing,
        "claude-opus-4-1-20250805": claude_opus_4_pricing,
        "claude-opus-4-0": claude_opus_4_pricing,
        "claude-opus-4": claude_opus_4_pricing,
        "claude-opus-4-20250514": claude_opus_4_pricing,
        "claude-sonnet-4-0": claude_sonnet_4_pricing,
        "claude-sonnet-4": claude_sonnet_4_pricing,
        "claude-sonnet-4-20250514": claude_sonnet_4_pricing,
        "claude-3-7-sonnet-latest": claude_sonnet_4_5_pricing,
        "claude-3-7-sonnet-20250219": claude_sonnet_4_5_pricing,
        # Back-compat for old SDK defaults
        "claude-3-5-sonnet-latest": claude_sonnet_4_5_pricing,
        "claude-3-5-haiku-latest": claude_haiku_3_5_pricing,
        # Claude 3 era
        "claude-3-opus-20240229": claude_opus_4_pricing,
        "claude-3-opus": claude_opus_4_pricing,
        "claude-3-sonnet-20240229": claude_sonnet_4_pricing,
        "claude-3-sonnet": claude_sonnet_4_pricing,
        "claude-3-haiku-20240307": claude_haiku_3_pricing,
        "claude-3-haiku": claude_haiku_3_pricing,
        "claude-haiku-3": claude_haiku_3_pricing,
    },
    "grok": {
        # Source: https://docs.grok.com/developers/pricing
        "grok-4.7": grok_text_pricing(
            input_price=2.00, cached_price=0.50, output_price=6.00
        ),
        "grok-4.6": grok_text_pricing(
            input_price=2.00, cached_price=0.50, output_price=6.00
        ),
        "grok-build-0.1": grok_text_pricing(
            input_price=1.00, cached_price=0.20, output_price=2.00
        ),
        "grok-4.5": grok_text_pricing(
            input_price=2.00, cached_price=0.30, output_price=6.00
        ),
        "grok-4.3": grok_text_pricing(
            input_price=1.25, cached_price=0.20, output_price=2.50
        ),
        "grok-4.20-multi-agent-0309": grok_text_pricing(
            input_price=1.25, cached_price=0.20, output_price=2.50
        ),
        "grok-4.20-0309-reasoning": grok_text_pricing(
            input_price=1.25, cached_price=0.20, output_price=2.50
        ),
        "grok-4.20-0309-non-reasoning": grok_text_pricing(
            input_price=1.25, cached_price=0.20, output_price=2.50
        ),
    },
    "meshagent.fal": {
        "fal-ai/flux/dev": {"megapixels": 0.025},
        "fal-ai/flux/dev/image-to-image": {"megapixels": 0.03},
        "fal-ai/flux/dev/redux": {"megapixels": 0.025},
        "fal-ai/flux/schnell": {"megapixels": 0.003},
        "fal-ai/flux/schnell/redux": {"megapixels": 0.025},
        "fal-ai/flux-pro/new": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1.1": {"megapixels": 0.04},
        "fal-ai/flux-pro/v1.1-ultra": {"images": 0.06},
        # "fal-ai/flux-pro/v1.1-ultra-finetuned" : {
        #   "images": 0.07
        # },
        "fal-ai/flux-pro/v1.1-ultra/redux": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1.1/redux": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1/canny": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1/canny-finetuned": {"megapixels": 0.06},
        "fal-ai/flux-pro/v1/depth": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1/depth-finetuned": {"megapixels": 0.06},
        "fal-ai/flux-pro/v1/fill": {"megapixels": 0.05},
        "fal-ai/flux-pro/v1/fill-finetuned": {"megapixels": 0.06},
        "fal-ai/flux-pro/v1/redux": {"megapixels": 0.05},
        "fal-ai/stable-video": {"videos": 0.075},
        "fal-ai/hunyuan-video": {"videos": 0.4},
        "fal-ai/hunyuan-video-img2vid-lora": {"videos": 0.3},
        "fal-ai/minimax/video-01-live": {"videos": 0.5},
        "fal-ai/minimax/video-01-live/image-to-video": {"videos": 0.5},
        "fal-ai/minimax/video-01-director": {"videos": 0.5},
        "fal-ai/minimax/video-01-director/image-to-video": {"videos": 0.5},
        "fal-ai/minimax/video-01-subject-reference": {"videos": 0.5},
        "fal-ai/veo2": {"video-seconds": 0.5},
        "fal-ai/veo2/image-to-video": {"video-seconds": 0.5},
        "fal-ai/kling-video/v1.5/pro/effects": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.5/pro/image-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.5/pro/text-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.6/pro/effects": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.6/pro/image-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.6/pro/text-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1.6/standard/effects": {"video-seconds": 0.03},
        "fal-ai/kling-video/v1.6/standard/image-to-video": {"video-seconds": 0.03},
        "fal-ai/kling-video/v1.6/standard/text-to-video": {"video-seconds": 0.03},
        "fal-ai/kling-video/v1/pro/effects": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1/pro/image-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1/pro/text-to-video": {"video-seconds": 0.1},
        "fal-ai/kling-video/v1/standard/effects": {"video-seconds": 0.03},
        "fal-ai/kling-video/v1/standard/image-to-video": {"video-seconds": 0.03},
        "fal-ai/kling-video/v1/standard/text-to-video": {"video-seconds": 0.03},
        "fal-ai/wan-i2v": {
            "videos": 0.4,
        },
        "fal-ai/wan-t2v": {
            "videos": 0.4,
        },
        "fal-ai/wan-pro/image-to-video": {
            "videos": 0.8,
        },
        "fal-ai/wan-pro/text-to-video": {
            "videos": 0.8,
        },
        "fal-ai/wan/v2.1/1.3b/text-to-video": {
            "videos": 0.2,
        },
    },
    "meshagent.firecrawl": {
        "firecrawl": {"firecrawl_credits": 0.01},
        "firecrawl_queue": {"firecrawl_credits": 0.01},
    },
    "meshagent": {
        "room": {"minutes": 0.01},
        # $0.05 per GiB-month, prorated daily using a 30-day billing month.
        "daily-storage": {"gibibyte_days": 0.05 / 30},
        # US Standard multi-region, hierarchical namespace, plus 10%.
        "daily-storage-operations": {
            "class_a_operations": per_thousand(0.0143),
            "class_b_operations": per_thousand(0.00055),
        },
    },
    "meshagent.perplexity": {
        "sonar-deep-research": {
            "input_tokens": per_million(2),
            "output_tokens": per_million(8),
            "reasoning_tokens": per_million(3),
            "invocations": per_thousand(5),
        },
        "sonar-reasoning-pro": {
            "input_tokens": per_million(2),
            "output_tokens": per_million(8),
            "reasoning_tokens": 0,
            "invocations": per_thousand(5),
        },
        "sonar-reasoning": {
            "input_tokens": per_million(1),
            "output_tokens": per_million(5),
            "reasoning_tokens": 0,
            "invocations": per_thousand(5),
        },
        "sonar-pro": {
            "input_tokens": per_million(3),
            "output_tokens": per_million(15),
            "reasoning_tokens": 0,
            "invocations": per_thousand(5),
        },
        "sonar": {
            "input_tokens": per_million(1),
            "output_tokens": per_million(1),
            "reasoning_tokens": 0,
            "invocations": per_thousand(5),
        },
        "r1-1776": {
            "input_tokens": per_million(2),
            "output_tokens": per_million(8),
        },
    },
}


pricing["anthropic"] = {
    model: _anthropic_rates(model, base) for model, base in pricing["anthropic"].items()
}


# All current OpenAI long-context rates start above 272K input tokens.
# Derive the model list from the rates so new variants cannot miss the cutoff.
OPENAI_LONG_CONTEXT_THRESHOLDS = {
    model: 272_000
    for model, rates in pricing["openai"].items()
    if "input_tokens_long" in rates
}


# Provider-wide search rates apply independently of the model's token tier.
_TOOL_USAGE_PRICING = {
    # https://developers.openai.com/api/docs/pricing
    "openai": {
        "web_search_calls": per_thousand(10),
        "web_search_preview_calls": per_thousand(25),
    },
    # https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
    "anthropic": {"web_search_calls": per_thousand(10)},
    # https://docs.x.ai/developers/pricing
    "grok": {
        "web_search_calls": per_thousand(5),
        "x_posts_fetched": per_thousand(5),
        "x_users_fetched": per_thousand(10),
        "file_search_calls": per_thousand(2.5),
        "document_search_calls": per_thousand(5),
    },
}


def usage_unit_price(*, provider: str, model: str, usage_type: str) -> float | None:
    model_rates = pricing.get(provider, {}).get(model)
    if model_rates is None:
        return None
    model_rate = model_rates.get(usage_type)
    if model_rate is not None:
        if provider == "meshagent" and model == "daily-storage-operations":
            setting = f"MESHAGENT_STORAGE_{usage_type.upper()}_USD_PER_THOUSAND"
            override = os.getenv(setting)
            if override is not None:
                rate = float(override)
                if not isfinite(rate) or rate < 0:
                    raise ValueError(f"{setting} must be a finite nonnegative rate")
                return per_thousand(rate)
        return model_rate
    return _TOOL_USAGE_PRICING.get(provider, {}).get(usage_type)


def supports_llm_proxy_surcharge(provider: str) -> bool:
    return provider in LLM_PROXY_SURCHARGED_PROVIDERS


def build_usage_pricing_line_items(
    *,
    provider: str,
    model: str,
    usage: dict[str, float],
    surcharge_rate: float = LLM_PROXY_SURCHARGE_RATE,
) -> list[UsagePricingLineItem]:
    line_items = list[UsagePricingLineItem]()

    subtotal = 0.0
    for usage_type, total in usage.items():
        surcharge_only = usage_type.startswith("custom_")
        priced_usage_type = (
            usage_type.removeprefix("custom_") if surcharge_only else usage_type
        )
        unit_price = usage_unit_price(
            provider=provider, model=model, usage_type=priced_usage_type
        )
        if unit_price is None:
            continue

        quantity = float(total)
        amount = quantity * float(unit_price)
        subtotal += amount
        if surcharge_only:
            continue
        line_items.append(
            UsagePricingLineItem(
                type=usage_type,
                quantity=quantity,
                unit_price=float(unit_price),
                amount=amount,
                description=f"{provider} - {model} - {usage_type}",
            )
        )

    if subtotal > 0 and supports_llm_proxy_surcharge(provider):
        surcharge_amount = subtotal * surcharge_rate
        line_items.append(
            UsagePricingLineItem(
                type="llm_proxy_surcharge",
                quantity=1.0,
                unit_price=surcharge_amount,
                amount=surcharge_amount,
                description=f"{provider} - {model} - llm_proxy_surcharge",
                is_surcharge=True,
            )
        )

    return line_items


def build_charge_specs(
    *,
    provider: str,
    model: str,
    usage: dict[str, float],
    surcharge_rate: float = LLM_PROXY_SURCHARGE_RATE,
) -> list[ChargeSpec]:
    return [
        ChargeSpec(amount=line_item.amount * 100, description=line_item.description)
        for line_item in build_usage_pricing_line_items(
            provider=provider,
            model=model,
            usage=usage,
            surcharge_rate=surcharge_rate,
        )
    ]
