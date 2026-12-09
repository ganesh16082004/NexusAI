"""Shared, sanitized provider transport; never include API keys in errors."""
import re

import httpx


class ProviderError(RuntimeError):
    """Provider is not configured, unavailable or returned an invalid response."""


def require_key(key: str, variable: str) -> str:
    key = key.strip()
    if not key or key in {"sk-your-key-here", "your_api_key", "your_gemini_api_key"}:
        raise ProviderError(f"Configure {variable} before using this provider.")
    return key


async def gemini_request(api_key: str, model: str, method: str, payload: dict) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ProviderError("Invalid Gemini model name.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{method}"
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ProviderError("Gemini returned an invalid response.")
            return data
    except httpx.HTTPStatusError as exc:
        raise ProviderError(f"Gemini {method} failed (HTTP {exc.response.status_code}). Check key, quota and model availability.") from None
    except (httpx.RequestError, ValueError):
        raise ProviderError(f"Gemini {method} request failed.") from None
