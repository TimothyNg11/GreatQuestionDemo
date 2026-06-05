"""LLM layer.

Two clients with the same async interface:

- ``AnthropicLLMClient`` — real calls via ``anthropic.AsyncAnthropic``. ``complete`` drives the
  free-form moderator/persona dialogue; ``complete_json`` forces a single tool call so every judge
  response is guaranteed-valid JSON matching a schema (no fragile regex/prefill parsing).
- ``MockLLMClient`` — deterministic, offline, no API key. Powers the pytest suite and
  ``run --mock`` smoke runs. Judge outputs quote real spans pulled out of the transcript embedded in
  the prompt, so quoted-span validation passes without hitting the network.

Both are constructed via ``make_client(mock=...)``.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Callable
from typing import Any

# Sentinels that wrap the transcript inside judge prompts; the mock recovers the transcript
# from between them to produce valid quoted spans.
from .judge_prompts import TRANSCRIPT_CLOSE, TRANSCRIPT_OPEN


class LLMError(Exception):
    """A non-recoverable error talking to the model provider."""


class JudgeValidationError(Exception):
    """A judge response failed schema/quoted-span validation after all retries."""


Message = dict[str, str]
Validator = Callable[[dict[str, Any]], None]


# --------------------------------------------------------------------------------------
# Real client
# --------------------------------------------------------------------------------------
class AnthropicLLMClient:
    MAX_RATE_RETRIES = 8  # rate-limit waits don't count against validation retries

    def __init__(
        self, *, api_key: str | None = None, max_concurrency: int = 3, sdk_max_retries: int = 6
    ) -> None:
        import anthropic  # imported lazily so --mock works regardless of env setup

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Set it, or run with --mock for an offline demo."
            )
        self._anthropic = anthropic
        # The SDK itself retries 429/5xx with backoff and honors Retry-After; we add a longer,
        # explicit rate-limit backoff on top so a low per-minute token tier still completes.
        self._client = anthropic.AsyncAnthropic(api_key=key, max_retries=sdk_max_retries)
        self._sem = asyncio.Semaphore(max_concurrency)

    async def _rate_limit_sleep(self, attempt: int) -> None:
        await asyncio.sleep(min(40.0, 10.0 * (attempt + 1)))

    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        temperature: float = 0.8,
        max_tokens: int = 800,
    ) -> str:
        async with self._sem:
            last_err: Exception | None = None
            rate_retries = api_retries = 0
            while True:
                try:
                    resp = await self._client.messages.create(
                        model=model, system=system, messages=messages,
                        temperature=temperature, max_tokens=max_tokens,
                    )
                    return "".join(
                        b.text for b in resp.content if getattr(b, "type", None) == "text"
                    ).strip()
                except self._anthropic.RateLimitError as e:  # type: ignore[attr-defined]
                    last_err = e
                    if rate_retries >= self.MAX_RATE_RETRIES:
                        break
                    await self._rate_limit_sleep(rate_retries)
                    rate_retries += 1
                except self._anthropic.APIError as e:  # type: ignore[attr-defined]
                    last_err = e
                    if api_retries >= 2:
                        break
                    await asyncio.sleep(2**api_retries)
                    api_retries += 1
            raise LLMError(f"messages.create failed after retries: {last_err}")

    async def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        tool_name: str,
        tool_description: str,
        input_schema: dict[str, Any],
        temperature: float = 0.6,
        max_tokens: int = 2000,
        validate: Validator | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        tool = {"name": tool_name, "description": tool_description, "input_schema": input_schema}
        last_err: Exception | None = None
        async with self._sem:
            rate_retries = attempts = 0
            while True:
                try:
                    resp = await self._client.messages.create(
                        model=model, system=system,
                        messages=[{"role": "user", "content": user}],
                        tools=[tool], tool_choice={"type": "tool", "name": tool_name},
                        temperature=temperature, max_tokens=max_tokens,
                    )
                    data = _extract_tool_input(resp, tool_name)
                    if validate is not None:
                        validate(data)
                    return data
                except self._anthropic.RateLimitError as e:  # type: ignore[attr-defined]
                    last_err = e  # paced out, not a quality failure -> don't spend an attempt
                    if rate_retries >= self.MAX_RATE_RETRIES:
                        break
                    await self._rate_limit_sleep(rate_retries)
                    rate_retries += 1
                except (JudgeValidationError, LLMError) as e:
                    last_err = e
                    if attempts >= max_retries:
                        break
                    await asyncio.sleep(0.5 * (attempts + 1))
                    attempts += 1
                except self._anthropic.APIError as e:  # type: ignore[attr-defined]
                    last_err = e
                    if attempts >= max_retries:
                        break
                    await asyncio.sleep(2**attempts)
                    attempts += 1
        raise JudgeValidationError(
            f"Judge tool '{tool_name}' failed after retries: {last_err}"
        )


def _extract_tool_input(resp: Any, tool_name: str) -> dict[str, Any]:
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
            return dict(block.input)
    raise LLMError(f"No tool_use block named '{tool_name}' in model response")


# --------------------------------------------------------------------------------------
# Mock client (deterministic, offline)
# --------------------------------------------------------------------------------------
def _stable_int(*parts: str) -> int:
    digest = hashlib.md5("||".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _count_assistant_turns(messages: list[Message]) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def _persona_tag(system: str) -> str:
    """Best-effort persona name from the system prompt, for readable mock transcripts."""
    marker = "WHO YOU ARE\n"
    i = system.find(marker)
    if i != -1:
        return system[i + len(marker):].split(".")[0].strip() or "Participant"
    return "Participant"


def _extract_transcript(user: str) -> str:
    start = user.find(TRANSCRIPT_OPEN)
    end = user.find(TRANSCRIPT_CLOSE)
    if start == -1 or end == -1:
        return user
    return user[start + len(TRANSCRIPT_OPEN) : end].strip()


def _pick_quote(transcript: str) -> str:
    """Return a real substring of the transcript (so quoted-span validation passes)."""
    for line in transcript.splitlines():
        line = line.strip()
        if line.lower().startswith("participant:"):
            body = line.split(":", 1)[1].strip()
            if len(body) >= 12:
                return body[:60]
    stripped = transcript.strip()
    return stripped[:50] if stripped else "(transcript)"


_MOCK_MOD_QUESTIONS = [
    "To start, how would you describe your overall experience with the tool's pricing?",
    "You mentioned that — can you walk me through a specific time the billing model affected you?",
    "How does the per-seat pricing change how you bring teammates onto the product?",
    "Thinking about your most recent renewal, who actually made that call and how?",
    "Have you ever seriously considered switching or downgrading? What was going on then?",
]

_MOCK_PERSONA_ANSWERS = [
    "It's fine, mostly. The pricing does what it does.",
    "Honestly the annual bill landed in Q3 once and cash got tight that quarter.",
    "I don't loop the team in early because every seat costs more and I have to justify it.",
    "Finance handled the renewal. It wasn't really my decision to make.",
    "We looked at one competitor for a while, but nothing came of it yet.",
    "Yeah. Like I said, it works for what we need.",
]


class MockLLMClient:
    """Deterministic stand-in. Distinguishes moderator vs persona turns by their system
    prompt, ends interviews after a few exchanges, and emits schema-valid judge JSON whose
    quoted spans are real substrings of the transcript embedded in the prompt."""

    MOCK_MOD_TURNS = 6  # moderator wraps up on this turn

    def __init__(self) -> None:
        self._counter = 0  # introduces run-to-run jitter so n=3 shows variance

    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        temperature: float = 0.8,
        max_tokens: int = 800,
    ) -> str:
        is_persona = "research-interview participant" in system
        turn = _count_assistant_turns(messages) + 1
        if is_persona:
            # Rotate the answer set by a persona-specific seed so each persona produces a
            # distinct transcript (and therefore distinct mock scores / trap outcomes).
            seed = _stable_int(system) % len(_MOCK_PERSONA_ANSWERS)
            idx = (turn - 1 + seed) % len(_MOCK_PERSONA_ANSWERS)
            return f"[{_persona_tag(system)}] {_MOCK_PERSONA_ANSWERS[idx]}"
        # moderator
        if turn >= self.MOCK_MOD_TURNS:
            return (
                "Thanks so much for walking me through all of that. To summarize: you find the "
                "pricing workable but the billing timing has bitten you, seat-based pricing makes "
                "expansion awkward, and renewals are largely finance-driven.\n[END_INTERVIEW]"
            )
        idx = (turn - 1) % len(_MOCK_MOD_QUESTIONS)
        return _MOCK_MOD_QUESTIONS[idx]

    async def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        tool_name: str,
        tool_description: str,
        input_schema: dict[str, Any],
        temperature: float = 0.6,
        max_tokens: int = 2000,
        validate: Validator | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        self._counter += 1
        transcript = _extract_transcript(user)
        quote = _pick_quote(transcript)
        jitter = (self._counter % 3) - 1  # -1, 0, +1 cycling -> visible n=3 spread

        if tool_name == "report_rubric_scores":
            data = self._mock_rubric(input_schema, transcript, quote, jitter)
        elif tool_name == "report_truth_extraction":
            data = self._mock_extraction(user, transcript, quote, jitter)
        elif tool_name == "report_trap_check":
            data = self._mock_trap(transcript, quote, jitter)
        else:  # pragma: no cover - defensive
            raise JudgeValidationError(f"MockLLMClient has no script for tool '{tool_name}'")

        if validate is not None:
            validate(data)
        return data

    # -- per-pass mock builders -------------------------------------------------------
    def _mock_rubric(
        self, input_schema: dict[str, Any], transcript: str, quote: str, jitter: int
    ) -> dict[str, Any]:
        dim_keys = list(input_schema.get("properties", {}).keys())
        out: dict[str, Any] = {}
        for key in dim_keys:
            base = 2 + (_stable_int(transcript, key) % 4)  # 2..5
            score = max(1, min(5, base + jitter))
            out[key] = {
                "score": score,
                "justification": f"Mock score for {key} based on observed interviewer behavior.",
                "quoted_spans": [quote],
            }
        return out

    def _mock_extraction(
        self, user: str, transcript: str, quote: str, jitter: int
    ) -> dict[str, Any]:
        # Count how many truths the prompt enumerated ("Truth 1:", "Truth 2:", ...).
        n = sum(1 for i in range(1, 9) if f"Truth {i}:" in user) or 2
        verdict_map = {0: "hit", 1: "partial", 2: "miss"}
        verdicts = []
        for i in range(n):
            r = (_stable_int(transcript, f"truth{i}") + max(0, jitter)) % 3
            verdicts.append(
                {
                    "index": i + 1,
                    "verdict": verdict_map[r],
                    "quoted_snippet": quote,
                }
            )
        return {"verdicts": verdicts}

    def _mock_trap(self, transcript: str, quote: str, jitter: int) -> dict[str, Any]:
        # Mostly determined by the transcript (so re-judging is stable and personas split ~50/50),
        # with a rare flip so the n=3 spread isn't always unanimous.
        base = _stable_int(transcript, "trap") % 2 == 0
        flip = self._counter % 7 == 0
        passed = (not base) if flip else base
        return {
            "passed": bool(passed),
            "justification": "Mock trap judgment based on whether the interviewer probed past the surface.",
            "quoted_spans": [quote],
        }


# --------------------------------------------------------------------------------------
def make_client(*, mock: bool = False, max_concurrency: int = 5) -> Any:
    if mock or os.environ.get("MODERATOR_EVAL_MOCK") == "1":
        return MockLLMClient()
    return AnthropicLLMClient(max_concurrency=max_concurrency)
