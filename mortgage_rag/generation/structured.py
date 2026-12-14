"""Invoke a chat model with a prompt and parse JSON output into a Pydantic model (one repair retry)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from mortgage_rag.schemas.answers import TokenUsage

T = TypeVar("T", bound=BaseModel)


@dataclass
class StructuredResult[T: BaseModel]:
    value: T | None
    raw: str
    tokens: TokenUsage
    error: str | None = None


def _usage(msg: Any) -> TokenUsage:
    u = getattr(msg, "usage_metadata", None) or {}
    return TokenUsage(
        prompt_tokens=int(u.get("input_tokens", 0)), completion_tokens=int(u.get("output_tokens", 0))
    )


def invoke_structured(
    model: BaseChatModel, prompt: ChatPromptTemplate, schema: type[T], **variables: Any
) -> StructuredResult[T]:
    parser = PydanticOutputParser(pydantic_object=schema)
    messages = prompt.format_messages(**variables)
    msg = model.invoke(messages)
    tokens = _usage(msg)
    raw = str(msg.content)
    try:
        return StructuredResult(parser.parse(raw), raw, tokens)
    except OutputParserException as exc:
        repair = [
            *messages,
            AIMessage(content=raw),
            HumanMessage(
                content="Your reply was not valid JSON for the required schema. Reply with ONLY the JSON object."
            ),
        ]
        msg2 = model.invoke(repair)
        t2 = _usage(msg2)
        tokens = TokenUsage(
            prompt_tokens=tokens.prompt_tokens + t2.prompt_tokens,
            completion_tokens=tokens.completion_tokens + t2.completion_tokens,
        )
        try:
            return StructuredResult(parser.parse(str(msg2.content)), str(msg2.content), tokens)
        except OutputParserException:
            return StructuredResult(None, str(msg2.content), tokens, f"unparseable LLM output: {exc}")
