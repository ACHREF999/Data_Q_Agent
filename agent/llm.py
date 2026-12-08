"""Provider-independent LLM client (OpenAI-compatible chat-completions format).

Works with any provider exposing that format (OpenAI, Gemini, Groq, OpenRouter,
DeepSeek, local Ollama...). Configure with environment variables or a .env file:

    DQ_LLM_MODEL=...        model name
    DQ_LLM_BASE_URL=...     provider endpoint (omit for OpenAI)
    DQ_LLM_API_KEY=...      key
    DQ_LLM_MIN_INTERVAL=13  optional: minimum seconds between calls (free tiers)

The agent only depends on `chat(messages, tools) -> assistant message dict`, so a
native backend for another provider can be added behind the same method.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

MAX_ATTEMPTS = 15


class LLMError(Exception):
    """Unrecoverable LLM problem (quota exhausted, bad key...). The run stops cleanly."""


class MalformedToolCall(Exception):
    """The model produced an invalid tool call several times in a row."""


def _retry_delay(err: Exception, default: float = 20.0) -> float:
    """How long the provider asks us to wait (from headers or the error text)."""
    resp = getattr(err, "response", None)
    if resp is not None and resp.headers.get("retry-after"):
        try:
            return float(resp.headers["retry-after"]) + 1
        except ValueError:
            pass
    m = re.search(r"retry in ([\d.]+)\s*s", str(err), re.I) or re.search(r"retryDelay'?\"?:\s*'?\"?(\d+)s", str(err))
    return float(m.group(1)) + 1 if m else default


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        load_dotenv()
        self.model = model or os.environ.get("DQ_LLM_MODEL")
        if not self.model:
            raise RuntimeError("Set DQ_LLM_MODEL (and DQ_LLM_API_KEY / DQ_LLM_BASE_URL) in the environment or .env")
        self.client = OpenAI(
            base_url=base_url or os.environ.get("DQ_LLM_BASE_URL") or None,
            api_key=api_key or os.environ.get("DQ_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            max_retries=0,       # we retry ourselves, honouring the provider's requested delay
            timeout=300,
        )
        self.min_interval = float(os.environ.get("DQ_LLM_MIN_INTERVAL") or 0)
        self._last_call = 0.0
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "rate_limit_waits": 0, "malformed_retries": 0}

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        import openai

        kwargs = {"model": self.model, "messages": messages}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        malformed = 0
        for attempt in range(MAX_ATTEMPTS):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except openai.RateLimitError as e:
                if re.search(r"per ?day|daily", str(e), re.I):
                    raise LLMError(f"Daily quota exhausted: {str(e)[:300]}")
                delay = _retry_delay(e)
                self.usage["rate_limit_waits"] += 1
                print(f"    (rate limited, waiting {delay:.0f}s)")
                time.sleep(delay)
            except openai.BadRequestError as e:
                if "tool_use_failed" not in str(e):
                    raise LLMError(f"Request rejected: {str(e)[:500]}")
                # the model generated an invalid tool call; generations are random, so retry
                malformed += 1
                self.usage["malformed_retries"] += 1
                if malformed >= 3:
                    body = getattr(e, "body", None) or {}
                    raise MalformedToolCall(str(body.get("failed_generation", str(e)))[:300] if isinstance(body, dict) else str(e)[:300])
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                print(f"    (provider/network error {type(e).__name__}, retrying)")
                time.sleep(min(60, 5 * (attempt + 1)))
            except openai.AuthenticationError as e:
                raise LLMError(f"Authentication failed - check DQ_LLM_API_KEY: {e}")
            except openai.APIStatusError as e:
                if e.status_code == 413:
                    raise LLMError("One request is bigger than this provider/model allows per minute "
                                   "(tokens-per-minute limit). Waiting cannot fix this: use a provider or model "
                                   f"with higher limits. Details: {str(e)[:200]}")
                raise LLMError(f"Provider error {e.status_code}: {str(e)[:300]}")
        else:
            raise LLMError("Too many failed attempts (rate limits or provider errors).")
        self.usage["calls"] += 1
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            # keep provider-specific extra fields (some providers require them echoed back)
            out["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
        return out
