"""A tiny route to check that the model connection works from the API."""

import logging
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.models.base import LLMProvider
from app.models.factory import get_provider

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/llm", tags=["llm"])

DEFAULT_PROMPT = "Say hello in one short sentence."


@lru_cache
def get_llm() -> LLMProvider:
    """One provider (and its HTTP client) shared by all requests. Tests replace this."""
    return get_provider()


class PingRequest(BaseModel):
    prompt: str = Field(default=DEFAULT_PROMPT, min_length=1, max_length=500)


class PingResponse(BaseModel):
    text: str
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None


@router.post("/ping", response_model=PingResponse)
def ping(
    llm: Annotated[LLMProvider, Depends(get_llm)],
    body: PingRequest | None = None,
) -> PingResponse:
    """Send one short prompt to the model and return the answer with timing."""
    prompt = body.prompt if body else DEFAULT_PROMPT
    result = llm.generate(prompt, system="You are a helpful assistant. Be brief.")
    logger.info(
        "llm ping ok",
        extra={
            "llm_provider": result.provider,
            "llm_model": result.model,
            "latency_ms": result.latency_ms,
            "prompt_chars": len(prompt),
        },
    )
    return PingResponse(
        text=result.text,
        provider=result.provider,
        model=result.model,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
