"""LLM Provider Factory — Ollama primary, Gemini fallback."""

from __future__ import annotations
import os
import logging
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()
logger = logging.getLogger(__name__)


def _normalize_gemini_model(model: str) -> str:
    """Convert common display-name inputs into Gemini API model ids."""
    cleaned = model.strip()
    aliases = {
        "gemini 3.1 flash lite": "gemini-3.1-flash-lite-preview",
        "gemini 2.5 flash lite": "gemini-2.5-flash-lite",
        "gemini 2.0 flash lite": "gemini-2.0-flash-lite",
        "gemini 2.0 flash": "gemini-2.0-flash",
        "gemini 2.5 flash": "gemini-2.5-flash",
    }
    lowered = cleaned.lower()
    if lowered in aliases:
        normalized = aliases[lowered]
        logger.info(f"Normalized Gemini model '{cleaned}' -> '{normalized}'")
        return normalized
    return cleaned


def _try_ollama() -> BaseChatModel | None:
    try:
        from langchain_ollama import ChatOllama
        import httpx
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        resp = httpx.get(f"{base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        available = [m["name"] for m in resp.json().get("models", [])]
        matched = any(model in m or m.startswith(model.split(":")[0]) for m in available)
        if not matched:
            if available:
                model = available[0]
            else:
                return None
        llm = ChatOllama(model=model, base_url=base_url, temperature=0.3, num_ctx=4096)
        logger.info(f"Ollama ready: {model}")
        return llm
    except Exception as e:
        logger.warning(f"Ollama unavailable: {e}")
        return None


def _try_gemini() -> BaseChatModel | None:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key or api_key == "your_gemini_api_key_here":
            return None
        model = _normalize_gemini_model(os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview"))
        llm = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key,
            temperature=0.3, convert_system_message_to_human=True,
        )
        logger.info(f"Gemini ready: {model}")
        return llm
    except Exception as e:
        logger.warning(f"Gemini unavailable: {e}")
        return None


def get_llm() -> BaseChatModel:
    preferred = os.getenv("LLM_PROVIDER", "ollama").lower()
    strict_provider = os.getenv("LLM_STRICT_PROVIDER", "").lower() in {"1", "true", "yes"}
    providers = {"ollama": _try_ollama, "gemini": _try_gemini}
    if preferred in providers:
        llm = providers[preferred]()
        if llm:
            return llm
        if strict_provider:
            raise RuntimeError(f"Selected LLM provider '{preferred}' is unavailable.")
    for name, factory in providers.items():
        if name != preferred:
            llm = factory()
            if llm:
                return llm
    raise RuntimeError(
        "No LLM available. Start Ollama or set GOOGLE_API_KEY in .env"
    )
