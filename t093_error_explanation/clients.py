"""Eduardo-free OpenAI-compatible async chat client & token counter helpers."""
from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Mapping, Optional, Sequence

_TOKEN_RE = re.compile(r"\S+")

# Verified supported on live Pro 5000 vLLM 0.19.1 (/v1/completions) for item 76 retry.
EQUIV_JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"correct": {"type": ["boolean", "null"]}},
    "required": ["correct"],
    "additionalProperties": False,
}


def compute_safe_max_tokens(
    *,
    prompt_tokens: int,
    requested_max_tokens: int,
    max_model_len: int,
    safety_margin: int = 128,
) -> int:
    avail = int(max_model_len) - int(prompt_tokens) - int(safety_margin)
    if avail <= 0:
        raise ValueError(f"prompt_tokens={prompt_tokens} exceeds max_model_len={max_model_len}")
    return min(int(requested_max_tokens), avail)


def make_hf_token_counter(tokenizer: Any) -> Callable[[str], int]:
    def _count(text: str) -> int:
        return len(tokenizer.encode(str(text or ""), add_special_tokens=False))
    return _count


def simple_whitespace_token_counter(text: str) -> int:
    """Deterministic stdlib token counter for cu04 synthetic testing only."""
    return len(_TOKEN_RE.findall(str(text or "")))


class OpenAIChatBackend:
    """Minimal Eduardo-free OpenAI-compatible vLLM chat client with retries."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout: float = 600.0,
        max_connections: int = 256,
        max_retries: int = 3,
    ) -> None:
        import httpx
        import openai

        self._model = str(model)
        self._max_retries = max(1, int(max_retries))
        http_cli = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=int(max_connections),
                max_keepalive_connections=min(128, int(max_connections)),
            ),
            timeout=float(timeout),
        )
        self._client = openai.AsyncClient(
            api_key="EMPTY",
            base_url=str(base_url),
            timeout=float(timeout),
            http_client=http_cli,
        )

    async def chat_n(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        n: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(m) for m in messages],
            "n": int(n),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        if seed is not None:
            kwargs["seed"] = int(seed)
        if enable_thinking is not None:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}
            }
        last_exc: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                out: list[dict[str, Any]] = []
                for ch in resp.choices:
                    msg = ch.message
                    rc = getattr(msg, "reasoning_content", None)
                    if not rc:
                        rc = getattr(msg, "reasoning", None)
                    out.append(
                        {
                            "choice_index": getattr(ch, "index", None),
                            "request_id": getattr(resp, "id", None),
                            "content": str(getattr(msg, "content", None) or ""),
                            "reasoning_content": str(rc) if rc is not None else "",
                            "finish_reason": str(getattr(ch, "finish_reason", None) or ""),
                        }
                    )
                return out
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
        raise RuntimeError(f"vllm_chat_failed:{type(last_exc).__name__}") from last_exc


    async def complete_chat_via_completions(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 256,
        enable_thinking: bool = False,
        structured_json_schema: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Send Qwen chat-framed prompt to /v1/completions (for servers without native chat mode)."""
        parts: list[str] = []
        for m in messages:
            role = str(m.get("role") or "user").strip()
            content = (
                str(m.get("content") or "")
                .replace("<|im_start|>", "[im_start]")
                .replace("<|im_end|>", "[im_end]")
                .replace("<|endoftext|>", "[endoftext]")
            )
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n"))
        prompt = "".join(parts)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }
        if structured_json_schema is not None:
            kwargs["extra_body"] = {"structured_outputs": {"json": dict(structured_json_schema)}}
        last_exc: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                resp = await self._client.completions.create(**kwargs)
                return str(resp.choices[0].text or "")
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
        raise RuntimeError(f"vllm_completion_failed:{type(last_exc).__name__}") from last_exc

    async def close(self) -> None:
        await self._client.close()
