"""LLM 제공자 연결 및 응답 생성.

제공자는 config.yaml의 llm.provider 로 고른다.
- upstage: langchain-upstage `ChatUpstage` (환경 변수 UPSTAGE_API_KEY), 예: solar-mini-4-5
- openai:  langchain-openai `ChatOpenAI` (환경 변수 OPENAI_API_KEY), 예: gpt-5.4-mini
같은 제공자 안에서는 llm.model 만 바꾸면 된다.
"""
from __future__ import annotations

import logging
import os
from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)


class LLMConfigError(RuntimeError):
    pass

def build_llm(cfg: dict) -> BaseChatModel:
    c = cfg["llm"]
    provider = c.get("provider", "upstage")

    # Upstage 모델 사용
    if provider == "upstage":
        if not os.environ.get("UPSTAGE_API_KEY"):
            raise LLMConfigError("UPSTAGE_API_KEY 환경 변수가 없습니다. .env.example을 참고해 .env에 설정하세요.")
        
        from langchain_upstage import ChatUpstage

        kwargs = {}
        if c.get("reasoning_effort"):
            kwargs["reasoning_effort"] = c["reasoning_effort"]
        logger.info("LLM: upstage/%s", c["model"])

        return ChatUpstage(
            model=c["model"], temperature=c.get("temperature", 0.1), max_tokens=c.get("max_tokens", 2048),
            timeout=c.get("timeout", 60), max_retries=2, **kwargs,
        )
    
    # OpenAI 모델 사용
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMConfigError("OPENAI_API_KEY 환경 변수가 없습니다. .env.example을 참고해 .env에 설정하세요.")

        from langchain_openai import ChatOpenAI

        kwargs = {}
        if c.get("reasoning_effort"):
            kwargs["reasoning_effort"] = c["reasoning_effort"]
        if c.get("temperature") is not None:  # GPT-5 계열 추론 모델은 temperature를 받지 않으므로 null이면 생략
            kwargs["temperature"] = c["temperature"]
        logger.info("LLM: openai/%s", c["model"])

        return ChatOpenAI(
            model=c["model"], max_tokens=c.get("max_tokens", 2048), timeout=c.get("timeout", 60),
            max_retries=2, **kwargs,
        )
    
    raise LLMConfigError(f"지원하지 않는 LLM 제공자: {provider} (upstage | openai)")

def response_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # content block 형식
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    
    return (content or "").strip()
