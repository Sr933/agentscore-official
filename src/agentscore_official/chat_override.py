from __future__ import annotations

from contextlib import contextmanager
from threading import RLock
from typing import Callable, Iterator

from .agents import feature_agent, langchain_agent, llm_client, scoring_agent

ChatFn = Callable[..., str]
_PATCH_LOCK = RLock()


@contextmanager
def temporary_chat_function(chat_fn: ChatFn | None) -> Iterator[None]:
    """Temporarily override AgentScore chat function without editing core algorithm files."""
    if chat_fn is None:
        yield
        return

    _PATCH_LOCK.acquire()
    original_llm = llm_client.chat_gpt
    original_langchain = langchain_agent.chat_gpt
    original_feature = feature_agent.chat_gpt
    original_scoring = scoring_agent.chat_gpt

    def _wrapped_chat(
        user_prompt: str,
        model_name: str = "gpt-4o",
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> str:
        try:
            out = chat_fn(
                user_prompt=user_prompt,
                model_name=model_name,
                temperature=temperature,
                top_p=top_p,
            )
        except TypeError:
            try:
                out = chat_fn(user_prompt, model_name, temperature, top_p)
            except TypeError:
                out = chat_fn(user_prompt)
        return str(out)

    llm_client.chat_gpt = _wrapped_chat
    langchain_agent.chat_gpt = _wrapped_chat
    feature_agent.chat_gpt = _wrapped_chat
    scoring_agent.chat_gpt = _wrapped_chat
    try:
        yield
    finally:
        llm_client.chat_gpt = original_llm
        langchain_agent.chat_gpt = original_langchain
        feature_agent.chat_gpt = original_feature
        scoring_agent.chat_gpt = original_scoring
        _PATCH_LOCK.release()
