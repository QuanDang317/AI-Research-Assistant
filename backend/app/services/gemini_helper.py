import logging
from typing import Any, Optional, Tuple
from app.config import settings

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = (
    "503",
    "429",
    "service_unavailable",
    "high demand",
    "overloaded",
    "rate limit",
    "resource_exhausted",
    "temporarily unavailable",
    "timed out",
    "timeout",
)


def _is_transient_provider_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(k in name for k in ("internalservererror", "serviceunavailable", "ratelimit", "timeout")):
        return True
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def create_interaction_with_fallback(
    client: Any,
    *,
    primary_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[Any, str]:
    """
    Calls Gemini Interactions API on the primary model (`gemini-3.8-flash`) and
    automatically fails over to `fallback_model` (`gemini-3.5-flash-lite`) when
    a transient 503/429/high-demand/timeout error occurs.
    """
    primary = primary_model or settings.GEMINI_MODEL
    fallback = fallback_model if fallback_model is not None else settings.GEMINI_FALLBACK_MODEL

    try:
        interaction = client.interactions.create(
            model=primary,
            **kwargs,
        )
        return interaction, primary
    except Exception as primary_exc:
        if fallback and fallback != primary and _is_transient_provider_error(primary_exc):
            logger.warning(
                "Primary Gemini model '%s' hit transient error (%s); failing over to '%s'.",
                primary,
                type(primary_exc).__name__,
                fallback,
            )
            interaction = client.interactions.create(
                model=fallback,
                **kwargs,
            )
            return interaction, fallback
        raise
