"""One interface for all LLM providers: a LangChain ``BaseChatModel``."""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from mortgage_rag.config import Settings


def get_chat_model(settings: Settings) -> BaseChatModel:
    model = settings.resolved_llm_model
    t = settings.llm_temperature
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model, temperature=t, model_kwargs={"response_format": {"type": "json_object"}}
        )
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=t, base_url=settings.ollama_base_url, format="json")
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, temperature=t, google_api_key=os.environ.get("GOOGLE_API_KEY")
        )
    from mortgage_rag.llm.extractive import ExtractiveChatModel

    return ExtractiveChatModel()
