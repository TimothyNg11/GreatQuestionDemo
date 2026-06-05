"""Interview runner: orchestrates the turn-by-turn dialogue between the moderator and a persona.

The moderator speaks first (prompted by a kickoff message), then the two alternate. Each side keeps
its own message history -- the other side's turns appear as ``user`` messages to it. The interview
ends when the moderator emits the ``[END_INTERVIEW]`` sentinel or the turn cap is hit.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import Guide, Moderator, Persona

END_TOKEN = "[END_INTERVIEW]"
KICKOFF = "[The participant has joined the call and is ready. Please begin the interview now with your first question.]"
DEFAULT_PERSONA_MODEL = "claude-haiku-4-5-20251001"


@dataclass
class Transcript:
    run_id: str
    persona_id: str
    persona_name: str
    moderator_name: str
    moderator_model: str
    persona_model: str
    guide_topic: str
    turns: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""
    ended_reason: str = "max_turns"  # "natural" | "max_turns"
    started_at: str = ""
    ended_at: str = ""

    def as_text(self) -> str:
        """Labeled transcript used by judges and for quoted-span grounding checks."""
        parts = []
        for t in self.turns:
            label = "Moderator" if t["role"] == "moderator" else "Participant"
            parts.append(f"{label}: {t['content']}")
        return "\n\n".join(parts)

    @property
    def n_participant_turns(self) -> int:
        return sum(1 for t in self.turns if t["role"] == "participant")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        return cls(**data)


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


async def run_interview(
    *,
    moderator: Moderator,
    persona: Persona,
    guide: Guide,
    client: Any,
    run_id: str,
    persona_model: str | None = None,
    moderator_temperature: float = 0.7,
    persona_temperature: float = 0.95,
) -> Transcript:
    persona_model = persona_model or persona.model or DEFAULT_PERSONA_MODEL
    mod_system = moderator.system_prompt_for(guide)
    persona_system = persona.system_prompt()

    transcript = Transcript(
        run_id=run_id,
        persona_id=persona.id,
        persona_name=persona.name,
        moderator_name=moderator.name,
        moderator_model=moderator.model,
        persona_model=persona_model,
        guide_topic=guide.topic,
        started_at=_now(),
    )

    mod_messages: list[dict[str, str]] = [{"role": "user", "content": KICKOFF}]
    persona_messages: list[dict[str, str]] = []

    for _ in range(moderator.max_turns):
        mod_text = await client.complete(
            model=moderator.model,
            system=mod_system,
            messages=mod_messages,
            temperature=moderator_temperature,
            max_tokens=700,
        )
        # Strip the wrap-up sentinel from the stored transcript so judges (and quoted spans)
        # never see it; the raw token is only used here to detect natural termination.
        clean = mod_text.replace(END_TOKEN, "").strip()
        transcript.turns.append({"role": "moderator", "content": clean})

        if END_TOKEN in mod_text:
            transcript.ended_reason = "natural"
            transcript.summary = clean
            break

        mod_messages.append({"role": "assistant", "content": mod_text})
        persona_messages.append({"role": "user", "content": mod_text})

        persona_text = await client.complete(
            model=persona_model,
            system=persona_system,
            messages=persona_messages,
            temperature=persona_temperature,
            max_tokens=600,
        )
        transcript.turns.append({"role": "participant", "content": persona_text})
        persona_messages.append({"role": "assistant", "content": persona_text})
        mod_messages.append({"role": "user", "content": persona_text})

    transcript.ended_at = _now()
    return transcript
