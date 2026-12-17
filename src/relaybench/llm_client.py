"""OpenAI-compatible chat/completions client with rate-limit backoff and budget enforcement."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from relaybench.config import BudgetGuard, estimate_cost_usd


class LLMCallError(RuntimeError):
    """Raised when an inference request fails after bounded retries."""


@dataclass
class ChatResult:
    """Normalized response from one /chat/completions invocation."""

    model: str
    content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float
    latency_ms: float
    http_retries: int = 0
    reasoning_content: str = ""
    raw_usage: dict[str, Any] = field(default_factory=dict)


class OpenAICompatClient:
    """Minimal resilient client targeting OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        provider_name: str = "adaption",
        budget_guard: BudgetGuard | None = None,
        timeout_s: float = 90.0,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.provider_name = provider_name
        self.budget_guard = budget_guard
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_s),
            headers={"User-Agent": "RelayBench/1.0"},
        )

    def close(self) -> None:
        self._client.close()

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> ChatResult:
        if self.budget_guard is not None:
            self.budget_guard.check_can_spend()

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        retries = 0
        last_err = ""

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_err = f"network_error: {type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(min(20.0, 2.0 * (2**attempt)))
                    continue
                raise LLMCallError(last_err) from exc

            if resp.status_code == 200:
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return self._parse_response(
                    data=data,
                    requested_model=model,
                    latency_ms=latency_ms,
                    retries=retries,
                )

            body_preview = resp.text[:400]
            last_err = f"HTTP {resp.status_code}: {body_preview}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retries += 1
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = min(65.0, max(1.0, float(retry_after)))
                    except ValueError:
                        delay = min(45.0, 4.0 * (2**attempt))
                else:
                    delay = min(45.0, 4.0 * (2**attempt)) if resp.status_code == 429 else min(16.0, 2.0 * (2**attempt))
                time.sleep(delay)
                continue

            raise LLMCallError(last_err)

        raise LLMCallError(last_err or "unknown_llm_error")

    def _parse_response(
        self,
        *,
        data: dict[str, Any],
        requested_model: str,
        latency_ms: float,
        retries: int,
    ) -> ChatResult:
        choices = data.get("choices") or []
        if not choices:
            raise LLMCallError(f"Empty choices in completion response: {json.dumps(data)[:300]}")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")
        raw_content = message.get("content")
        if isinstance(raw_content, list):
            parts = [str(p.get("text", "")) for p in raw_content if isinstance(p, dict)]
            content = "\n".join(p for p in parts if p)
        elif raw_content is None:
            content = ""
        else:
            content = str(raw_content)

        tool_calls = message.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            tool_calls = []

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        pt_details = usage.get("prompt_tokens_details") or {}
        ct_details = usage.get("completion_tokens_details") or {}
        cached_tok = int(
            pt_details.get("cached_tokens")
            or usage.get("cached_tokens")
            or 0
        )
        reasoning_tok = int(
            ct_details.get("reasoning_tokens")
            or usage.get("reasoning_tokens")
            or 0
        )
        resp_model = str(data.get("model") or requested_model)
        cost_usd = estimate_cost_usd(
            resp_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            provider_name=self.provider_name,
        )
        if self.budget_guard is not None:
            self.budget_guard.record(cost_usd)

        return ChatResult(
            model=resp_model,
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            reasoning_tokens=reasoning_tok,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            http_retries=retries,
            reasoning_content=str(message.get("reasoning_content") or ""),
            raw_usage=usage,
        )
