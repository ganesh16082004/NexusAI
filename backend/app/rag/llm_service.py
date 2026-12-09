"""LLM generation adapters; selected independently of the embedding provider."""
from app.core.config import settings
from app.rag.provider_client import ProviderError, gemini_request, require_key


def active_chat_model() -> str:
    return settings.GEMINI_CHAT_MODEL if settings.LLM_PROVIDER == "gemini" else settings.OPENAI_CHAT_MODEL


async def generate_completion(system: str, user: str, model: str | None = None) -> tuple[str, dict]:
    model = model or active_chat_model()
    if settings.LLM_PROVIDER == "gemini":
        key = require_key(settings.GEMINI_API_KEY, "GEMINI_API_KEY")
        data = await gemini_request(key, model, "generateContent", {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
        })
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        usage = data.get("usageMetadata") or {}
        tokens = {"prompt": usage.get("promptTokenCount", 0), "completion": usage.get("candidatesTokenCount", 0),
                  "thinking": usage.get("thoughtsTokenCount", 0), "total": usage.get("totalTokenCount", 0)}
    else:
        from openai import AsyncOpenAI
        key = require_key(settings.OPENAI_API_KEY, "OPENAI_API_KEY")
        try:
            async with AsyncOpenAI(api_key=key, timeout=90.0) as client:
                response = await client.chat.completions.create(
                    model=model, messages=[{"role": "system", "content": system},
                                          {"role": "user", "content": user}],
                )
            answer = response.choices[0].message.content or ""
            usage = response.usage
            tokens = {"prompt": usage.prompt_tokens if usage else 0, "completion": usage.completion_tokens if usage else 0,
                      "total": usage.total_tokens if usage else 0}
        except Exception:
            raise ProviderError("OpenAI generation failed. Check key, model and quota.") from None
    if not answer.strip():
        raise ProviderError("The generation provider returned no usable answer.")
    return answer, tokens
