from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Dict, Optional

import requests

from openai import AzureOpenAI

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency fallback
    tiktoken = None  # type: ignore

# Optional LangSmith tracing
def _truthy(name: str) -> bool:
    return os.getenv(name, "").lower() in {"1", "true", "yes", "on"}

def _langsmith_requested() -> bool:
    # Allow users to hard-disable tracing regardless of external env defaults.
    if _truthy("AGENTSCORE_DISABLE_LANGSMITH"):
        return False
    # Accept both new and legacy env vars.
    return _truthy("LANGSMITH_TRACING") or _truthy("LANGCHAIN_TRACING_V2")


def _looks_like_rate_limit_error(err: BaseException) -> bool:
    msg = str(err)
    return any(
        s in msg
        for s in (
            "LangSmithRateLimitError",
            "Rate limit exceeded",
            "429 Client Error",
            "Too Many Requests",
            "Too many requests",
            "tenant exceeded usage limits",
            "Monthly unique traces usage limit exceeded",
        )
    )


_LANGSMITH_ENABLED = _langsmith_requested()
_LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT")
_LANGSMITH_ENDPOINT = (
    os.getenv("LANGSMITH_ENDPOINT")
    or os.getenv("LANGCHAIN_ENDPOINT")
    or "https://api.smith.langchain.com"
)

# Bridge API key env var names if needed
if _LANGSMITH_ENABLED:
    if not os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGCHAIN_API_KEY"):
        # Ensure the LangSmith SDK finds a key
        os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")


def _configure_langsmith_logging() -> None:
    """Reduce noisy LangSmith ingest warnings (e.g., 429/rate limit) after the first one."""
    if not _LANGSMITH_ENABLED:
        return

    class _RateLimitOnceFilter(logging.Filter):
        _tripped = False

        def filter(self, record: logging.LogRecord) -> bool:  # type: ignore[override]
            try:
                msg = record.getMessage()
            except Exception:
                return True
            # Match the common noisy ingest warnings when LangSmith is rate-limited / quota exceeded.
            is_rl = (
                "LangSmithRateLimitError" in msg
                or "Rate limit exceeded" in msg
                or "429 Client Error" in msg
                or "Too Many Requests" in msg
                or "Too many requests" in msg
            )
            if not is_rl:
                return True
            if _RateLimitOnceFilter._tripped:
                return False
            _RateLimitOnceFilter._tripped = True
            return True

    # Idempotently add the filter to the langsmith client logger.
    lg = logging.getLogger("langsmith.client")
    if not any(isinstance(f, _RateLimitOnceFilter) for f in lg.filters):
        lg.addFilter(_RateLimitOnceFilter())
    
    # Suppress verbose httpx request logs (they clutter output)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


_configure_langsmith_logging()

try:
    if _LANGSMITH_ENABLED:
        from langsmith.run_trees import RunTree
    else:
        RunTree = None  # type: ignore
except Exception:
    RunTree = None  # type: ignore
    _LANGSMITH_ENABLED = False

# Optional debug logging
_DEBUG = _truthy("AGENTSCORE_DEBUG") or _truthy("LANGSMITH_DEBUG")

def _dbg(msg: str) -> None:
    if _DEBUG:
        try:
            print(f"[agentscore][debug] {msg}")
        except Exception:
            pass


OPENAI_API_VERSION = os.getenv("OPENAI_API_VERSION", "2024-02-15-preview")


_LLM_USAGE: Dict[str, Any] = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "prompt_tokens_est": 0,
    "completion_tokens_est": 0,
    "total_tokens_est": 0,
    "by_model": {},
}


def _encoding_for_model(model_name: str):
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model_name)
    except Exception:
        try:
            return tiktoken.get_encoding("o200k_base")
        except Exception:
            try:
                return tiktoken.get_encoding("cl100k_base")
            except Exception:
                return None


def estimate_tokens(text: str, model_name: str) -> int:
    if not text:
        return 0
    enc = _encoding_for_model(model_name)
    if enc is None:
        return max(1, int(round(len(text) / 4.0)))
    try:
        return int(len(enc.encode(text)))
    except Exception:
        return max(1, int(round(len(text) / 4.0)))


def _record_llm_usage(
    model_name: str,
    prompt_text: str,
    completion_text: str,
    prompt_tokens_api: Optional[int] = None,
    completion_tokens_api: Optional[int] = None,
) -> None:
    p_est = int(estimate_tokens(prompt_text or "", model_name))
    c_est = int(estimate_tokens(completion_text or "", model_name))
    p = int(prompt_tokens_api) if prompt_tokens_api is not None else p_est
    c = int(completion_tokens_api) if completion_tokens_api is not None else c_est

    _LLM_USAGE["calls"] = int(_LLM_USAGE.get("calls", 0)) + 1
    _LLM_USAGE["prompt_tokens"] = int(_LLM_USAGE.get("prompt_tokens", 0)) + p
    _LLM_USAGE["completion_tokens"] = int(_LLM_USAGE.get("completion_tokens", 0)) + c
    _LLM_USAGE["total_tokens"] = int(_LLM_USAGE.get("total_tokens", 0)) + p + c
    _LLM_USAGE["prompt_tokens_est"] = int(_LLM_USAGE.get("prompt_tokens_est", 0)) + p_est
    _LLM_USAGE["completion_tokens_est"] = int(_LLM_USAGE.get("completion_tokens_est", 0)) + c_est
    _LLM_USAGE["total_tokens_est"] = int(_LLM_USAGE.get("total_tokens_est", 0)) + p_est + c_est

    bm = _LLM_USAGE.setdefault("by_model", {})
    m = bm.setdefault(
        str(model_name),
        {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_est": 0,
            "completion_tokens_est": 0,
            "total_tokens_est": 0,
        },
    )
    m["calls"] = int(m.get("calls", 0)) + 1
    m["prompt_tokens"] = int(m.get("prompt_tokens", 0)) + p
    m["completion_tokens"] = int(m.get("completion_tokens", 0)) + c
    m["total_tokens"] = int(m.get("total_tokens", 0)) + p + c
    m["prompt_tokens_est"] = int(m.get("prompt_tokens_est", 0)) + p_est
    m["completion_tokens_est"] = int(m.get("completion_tokens_est", 0)) + c_est
    m["total_tokens_est"] = int(m.get("total_tokens_est", 0)) + p_est + c_est


def reset_llm_usage_stats() -> None:
    _LLM_USAGE["calls"] = 0
    _LLM_USAGE["prompt_tokens"] = 0
    _LLM_USAGE["completion_tokens"] = 0
    _LLM_USAGE["total_tokens"] = 0
    _LLM_USAGE["prompt_tokens_est"] = 0
    _LLM_USAGE["completion_tokens_est"] = 0
    _LLM_USAGE["total_tokens_est"] = 0
    _LLM_USAGE["by_model"] = {}


def get_llm_usage_stats(*, reset: bool = False) -> Dict[str, Any]:
    stats = {
        "calls": int(_LLM_USAGE.get("calls", 0)),
        "prompt_tokens": int(_LLM_USAGE.get("prompt_tokens", 0)),
        "completion_tokens": int(_LLM_USAGE.get("completion_tokens", 0)),
        "total_tokens": int(_LLM_USAGE.get("total_tokens", 0)),
        "prompt_tokens_est": int(_LLM_USAGE.get("prompt_tokens_est", 0)),
        "completion_tokens_est": int(_LLM_USAGE.get("completion_tokens_est", 0)),
        "total_tokens_est": int(_LLM_USAGE.get("total_tokens_est", 0)),
        "by_model": dict(_LLM_USAGE.get("by_model", {})),
    }
    if reset:
        reset_llm_usage_stats()
    return stats


def _openai_request_timeout() -> Optional[float]:
    val = os.getenv("OPENAI_REQUEST_TIMEOUT")
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None



def _disable_langsmith(reason: str) -> None:
    global _LANGSMITH_ENABLED
    if not _LANGSMITH_ENABLED:
        return
    _LANGSMITH_ENABLED = False
    # Make the disable sticky for libraries that read env later in the process.
    os.environ.setdefault("AGENTSCORE_DISABLE_LANGSMITH", "1")
    _dbg(f"LangSmith tracing disabled: {reason}")


def _truncate(s: str, max_chars: int = 4000) -> str:
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + f"\n...[truncated {len(s) - max_chars} chars]"


def _is_deepseek_model(model_name: str) -> bool:
    lower = (model_name or "").lower()
    return "deepseek" in lower or lower.startswith("dsv3")


def _deepseek_request_timeout() -> float:
    return _openai_request_timeout() or float(os.getenv("DSV3_2_REQUEST_TIMEOUT", "30"))


def chat_deepseek(
    user_prompt: str,
    model_name: str,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> str:
    api_key = os.getenv("DSV3_2_KEY") or os.getenv("DSV3_2_API_KEY")
    endpoint = os.getenv("DSV3_2_ENDPOINT")
    deployment = os.getenv("DSV3_2_DEPLOYMENT")
    model = os.getenv("DSV3_2_MODEL") or deployment or model_name

    if not user_prompt:
        return "Error: No prompt provided."
    if not api_key:
        return "Error: Missing DSV3_2_KEY for DeepSeek."
    if not endpoint:
        return "Error: Missing DSV3_2_ENDPOINT for DeepSeek."

    if "/models/" not in endpoint:
        request_url = endpoint.rstrip("/") + "/models/chat/completions?api-version=2024-05-01-preview"
    else:
        request_url = endpoint

    max_tokens = int(os.getenv("DSV3_2_MAX_TOKENS", "800"))
    headers = {"Content-Type": "application/json", "api-key": api_key}

    max_retry = int(os.getenv("OPENAI_MAX_RETRY", "10"))
    run = None
    if _LANGSMITH_ENABLED and RunTree is not None:
        try:
            run = RunTree(
                name="chat_deepseek",
                inputs={
                    "prompt": _truncate(user_prompt),
                    "prompt_len": len(user_prompt),
                    "model": model_name,
                    "temperature": temperature,
                    "top_p": top_p,
                },
                project_name=_LANGSMITH_PROJECT,
                endpoint=_LANGSMITH_ENDPOINT,
                run_type="llm",
            )
            try:
                run.post()
                _dbg(f"LangSmith run created (project={_LANGSMITH_PROJECT or 'default'}, endpoint={_LANGSMITH_ENDPOINT})")
            except Exception as e:
                if _looks_like_rate_limit_error(e):
                    _disable_langsmith("rate-limited/quota exceeded")
                run = None
        except Exception:
            run = None

    for _ in range(max_retry):
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            timeout = _deepseek_request_timeout()
            _dbg(f"DeepSeek call (endpoint={request_url}, model={model})")
            response = requests.post(request_url, headers=headers, json=payload, timeout=timeout)
            if response.status_code != 200:
                raise RuntimeError(f"DeepSeek HTTP {response.status_code}: {response.text[:500]}")

            data = response.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content")
            if content:
                usage = data.get("usage", {}) if isinstance(data, dict) else {}
                p_api = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                c_api = usage.get("completion_tokens") if isinstance(usage, dict) else None
                _record_llm_usage(
                    model_name=model_name,
                    prompt_text=user_prompt,
                    completion_text=str(content),
                    prompt_tokens_api=(int(p_api) if p_api is not None else None),
                    completion_tokens_api=(int(c_api) if c_api is not None else None),
                )
                if run is not None:
                    try:
                        run.end(outputs={"content": content})
                        _dbg("LangSmith run ended (success)")
                    except Exception as e:
                        if _looks_like_rate_limit_error(e):
                            _disable_langsmith("rate-limited/quota exceeded")
                        run = None
                return content
        except Exception as e:
            if run is not None:
                try:
                    run.post_error(err=str(e))
                    _dbg(f"LangSmith run error: {e}")
                except Exception as e2:
                    if _looks_like_rate_limit_error(e2):
                        _disable_langsmith("rate-limited/quota exceeded")
                    run = None
            time.sleep(random.uniform(0.5, 1.5))
    return "Error: No valid response received."


def chat_gpt(user_prompt: str, model_name: str, temperature: float = 0.7, top_p: float = 0.95) -> str:
    if _is_deepseek_model(model_name):
        return chat_deepseek(user_prompt, model_name=model_name, temperature=temperature, top_p=top_p)

    # Read Azure OpenAI credentials from environment
    is_gpt5 = False
    if model_name == "gpt-4o-mini":
        api_base = os.getenv("GPT4Omini_ENDPOINT")
        api_key = os.getenv("GPT4Omini_KEY")
        deployment = os.getenv("GPT4Omini_DEPLOYMENT")
    elif model_name == "gpt-4o":
        api_base = os.getenv("GPT4O_ENDPOINT")
        api_key = os.getenv("GPT4O_KEY")
        deployment = os.getenv("GPT4O_DEPLOYMENT")
    elif model_name == "gpt-5" or model_name == "gpt5":
        api_base = os.getenv("GPT5_ENDPOINT")
        api_key = os.getenv("GPT5_KEY")
        deployment = os.getenv("GPT5_DEPLOYMENT", "gpt-5-silas")
        # GPT-5 only supports temperature=1.0 and no top_p
        temperature = 1.0
        is_gpt5 = True
    else:
        raise ValueError(f"Model not supported: {model_name}")

    if not user_prompt:
        return "Error: No prompt provided."

    max_retry = int(os.getenv("OPENAI_MAX_RETRY", "10"))
    seed = random.randint(0, 10000)
    run = None
    if _LANGSMITH_ENABLED and RunTree is not None:
        try:
            run = RunTree(
                name="chat_gpt",
                inputs={
                    "prompt": _truncate(user_prompt),
                    "prompt_len": len(user_prompt),
                    "model": model_name,
                    "temperature": temperature,
                    "top_p": top_p,
                },
                project_name=_LANGSMITH_PROJECT,
                endpoint=_LANGSMITH_ENDPOINT,
                run_type="llm",
            )
            # Create the run in LangSmith so it appears in the UI
            try:
                run.post()
                _dbg(f"LangSmith run created (project={_LANGSMITH_PROJECT or 'default'}, endpoint={_LANGSMITH_ENDPOINT})")
            except Exception as e:
                if _looks_like_rate_limit_error(e):
                    _disable_langsmith("rate-limited/quota exceeded")
                run = None
        except Exception:
            run = None
    for _ in range(max_retry):
        try:
            request_timeout = _openai_request_timeout()
            client_kwargs = {
                "azure_endpoint": api_base,
                "api_key": api_key,
                "api_version": OPENAI_API_VERSION,
            }
            if request_timeout is not None:
                client_kwargs["timeout"] = request_timeout
            client = AzureOpenAI(**client_kwargs)
            _dbg(f"AzureOpenAI call (endpoint={api_base}, deployment={deployment}, model={model_name})")
            
            # Build request params - GPT-5 doesn't support top_p or seed
            req_params = {
                "model": deployment,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": temperature,
                "n": 1,
            }
            if not is_gpt5:
                req_params["top_p"] = top_p
                req_params["seed"] = seed
            
            resp = client.chat.completions.create(**req_params)
            content = resp.choices[0].message.content
            if content:
                usage = getattr(resp, "usage", None)
                p_api = None
                c_api = None
                try:
                    if usage is not None:
                        p_api = getattr(usage, "prompt_tokens", None)
                        c_api = getattr(usage, "completion_tokens", None)
                        if isinstance(usage, dict):
                            p_api = usage.get("prompt_tokens", p_api)
                            c_api = usage.get("completion_tokens", c_api)
                except Exception:
                    p_api = None
                    c_api = None
                _record_llm_usage(
                    model_name=model_name,
                    prompt_text=user_prompt,
                    completion_text=str(content),
                    prompt_tokens_api=(int(p_api) if p_api is not None else None),
                    completion_tokens_api=(int(c_api) if c_api is not None else None),
                )
                if run is not None:
                    try:
                        run.end(outputs={"content": content})
                        _dbg("LangSmith run ended (success)")
                    except Exception as e:
                        if _looks_like_rate_limit_error(e):
                            _disable_langsmith("rate-limited/quota exceeded")
                        run = None
                return content
        except Exception as e:
            if run is not None:
                try:
                    run.post_error(err=str(e))
                    _dbg(f"LangSmith run error: {e}")
                except Exception as e2:
                    if _looks_like_rate_limit_error(e2):
                        _disable_langsmith("rate-limited/quota exceeded")
                    run = None
            time.sleep(random.uniform(0.5, 1.5))
    return "Error: No valid response received."
