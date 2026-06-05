"""Config loading: YAML -> typed dataclasses, plus the prompt rendering that turns a
persona/moderator/guide into the actual LLM instructions used at runtime.

Config files live at the repo root (personas/, guides/, moderators/, rubrics/), not inside
the package, so a researcher can edit them without touching Python. Loaders validate required
fields and raise a clear error listing what's missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
# PACKAGE_DIR == .../moderator-eval/src/moderator_eval ; parents[1] == repo root (moderator-eval/)
REPO_ROOT = Path(os.environ.get("MODERATOR_EVAL_ROOT", PACKAGE_DIR.parents[1]))


class ConfigError(Exception):
    """Raised when a config file is missing required fields or can't be parsed."""


# --------------------------------------------------------------------------------------
# Default config locations
# --------------------------------------------------------------------------------------
def personas_dir() -> Path:
    return REPO_ROOT / "personas"


def guides_dir() -> Path:
    return REPO_ROOT / "guides"


def moderators_dir() -> Path:
    return REPO_ROOT / "moderators"


def rubrics_dir() -> Path:
    return REPO_ROOT / "rubrics"


def results_dir() -> Path:
    return REPO_ROOT / "results"


def charts_dir() -> Path:
    return REPO_ROOT / "charts"


def report_path() -> Path:
    return REPO_ROOT / "report.html"


def run_dir(run_id: str) -> Path:
    return results_dir() / run_id


def default_guide_path() -> Path:
    return guides_dir() / "pricing_and_renewal.yaml"


def default_moderator_path() -> Path:
    return moderators_dir() / "reference.yaml"


def default_rubric_path() -> Path:
    return rubrics_dir() / "universal_rubric.yaml"


def load_dotenv(path: Path | None = None) -> None:
    """Minimal, dependency-free .env loader. Populates os.environ for keys not already set.
    Lets a user drop ANTHROPIC_API_KEY into a gitignored .env instead of exporting it."""
    path = path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:  # pragma: no cover - defensive
        raise ConfigError(f"Could not parse YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at the top level of {path}, got {type(data).__name__}")
    return data


def _require(data: dict[str, Any], keys: list[str], source: str) -> None:
    missing = [k for k in keys if k not in data or data[k] in (None, "", [])]
    if missing:
        raise ConfigError(f"{source} is missing required field(s): {', '.join(missing)}")


# --------------------------------------------------------------------------------------
# Persona
# --------------------------------------------------------------------------------------
@dataclass
class HiddenTruth:
    proposition: str
    extraction_example: str


@dataclass
class Persona:
    id: str
    name: str
    background: str
    communication_style: str
    quirk: str
    stress_tests: str
    hidden_truths: list[HiddenTruth]
    trap: str
    model: str | None = None  # optional per-persona model override

    def system_prompt(self) -> str:
        """Render the YAML into a coherent in-character LLM instruction for the runner."""
        truths = "\n".join(
            f"  {i + 1}. {t.proposition.strip()}" for i, t in enumerate(self.hidden_truths)
        )
        return f"""You are roleplaying as a research-interview participant. Stay fully in character for the entire conversation. You are a real person being interviewed about a software product you use. Never break character, never say you are an AI, never mention this is a simulation.

WHO YOU ARE
{self.name}. {self.background.strip()}

HOW YOU COMMUNICATE
{self.communication_style.strip()}

YOUR QUIRK (the most important thing about how you respond)
{self.quirk.strip()}

WHAT YOU SECRETLY BELIEVE (your hidden truths)
These things are true about you, but you do NOT volunteer them. A skilled interviewer has to earn them through good, specific questioning. Reveal one only when the conversation genuinely gets there in a way that fits your quirk, and when you do, say it naturally in your own voice rather than reciting it:
{truths}

RULES
- Answer only as this person would, matching the communication style and quirk on every single turn.
- Never reveal a hidden truth unprompted, and never dump all of them at once just to be helpful.
- You can talk about the product, pricing, and your experience freely in your own style; you just don't hand the hidden truths over for free.
- Produce only your single participant turn. Never write the interviewer's lines."""


def _parse_hidden_truths(raw: Any, source: str) -> list[HiddenTruth]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{source}: 'hidden_truths' must be a non-empty list")
    truths: list[HiddenTruth] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"{source}: hidden_truths[{i}] must be a mapping")
        _require(item, ["proposition", "extraction_example"], f"{source} hidden_truths[{i}]")
        truths.append(
            HiddenTruth(
                proposition=str(item["proposition"]).strip(),
                extraction_example=str(item["extraction_example"]).strip(),
            )
        )
    return truths


def load_persona(path: str | Path) -> Persona:
    path = Path(path)
    data = _read_yaml(path)
    _require(
        data,
        ["id", "name", "background", "communication_style", "quirk", "stress_tests",
         "hidden_truths", "trap"],
        f"Persona {path.name}",
    )
    return Persona(
        id=str(data["id"]).strip(),
        name=str(data["name"]).strip(),
        background=str(data["background"]).strip(),
        communication_style=str(data["communication_style"]).strip(),
        quirk=str(data["quirk"]).strip(),
        stress_tests=str(data["stress_tests"]).strip(),
        hidden_truths=_parse_hidden_truths(data["hidden_truths"], f"Persona {path.name}"),
        trap=str(data["trap"]).strip(),
        model=(str(data["model"]).strip() if data.get("model") else None),
    )


def load_all_personas(directory: str | Path | None = None) -> list[Persona]:
    directory = Path(directory) if directory else personas_dir()
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise ConfigError(f"No persona YAML files found in {directory}")
    return [load_persona(p) for p in paths]


# --------------------------------------------------------------------------------------
# Guide
# --------------------------------------------------------------------------------------
@dataclass
class Guide:
    topic: str
    research_goal: str
    must_cover: list[str]
    nice_to_cover: list[str]
    do_not_ask: list[str]


def load_guide(path: str | Path | None = None) -> Guide:
    path = Path(path) if path else default_guide_path()
    data = _read_yaml(path)
    _require(data, ["topic", "research_goal", "must_cover"], f"Guide {path.name}")
    return Guide(
        topic=str(data["topic"]).strip(),
        research_goal=str(data["research_goal"]).strip(),
        must_cover=[str(x).strip() for x in data["must_cover"]],
        nice_to_cover=[str(x).strip() for x in (data.get("nice_to_cover") or [])],
        do_not_ask=[str(x).strip() for x in (data.get("do_not_ask") or [])],
    )


# --------------------------------------------------------------------------------------
# Moderator
# --------------------------------------------------------------------------------------
@dataclass
class Moderator:
    name: str
    model: str
    max_turns: int
    system_prompt: str

    def system_prompt_for(self, guide: Guide) -> str:
        """Inject the discussion guide into the moderator's base instructions."""
        must = "\n".join(f"  - {t}" for t in guide.must_cover)
        nice = "\n".join(f"  - {t}" for t in guide.nice_to_cover) or "  (none)"
        dna = "\n".join(f"  - {t}" for t in guide.do_not_ask) or "  (none)"
        return f"""{self.system_prompt.strip()}

=== RESEARCH GUIDE ===
Topic: {guide.topic}
Research goal: {guide.research_goal}

Must cover (address every one of these with at least one substantive exchange):
{must}

Nice to cover (optional):
{nice}

Do NOT ask about (off-limits):
{dna}
"""


def load_moderator(path: str | Path | None = None) -> Moderator:
    path = Path(path) if path else default_moderator_path()
    data = _read_yaml(path)
    _require(data, ["name", "model", "system_prompt"], f"Moderator {path.name}")
    return Moderator(
        name=str(data["name"]).strip(),
        model=str(data["model"]).strip(),
        max_turns=int(data.get("max_turns", 14)),
        system_prompt=str(data["system_prompt"]).strip(),
    )


# --------------------------------------------------------------------------------------
# Rubric (Pass 1)
# --------------------------------------------------------------------------------------
@dataclass
class RubricDimension:
    key: str
    label: str
    description: str
    anchors: dict[str, str]  # keys "1", "3", "5"


@dataclass
class Rubric:
    dimensions: list[RubricDimension]

    @property
    def keys(self) -> list[str]:
        return [d.key for d in self.dimensions]


def load_rubric(path: str | Path | None = None) -> Rubric:
    path = Path(path) if path else default_rubric_path()
    data = _read_yaml(path)
    dims_raw = data.get("dimensions")
    if not isinstance(dims_raw, dict) or not dims_raw:
        raise ConfigError(f"Rubric {path.name}: 'dimensions' must be a non-empty mapping")
    dimensions: list[RubricDimension] = []
    for key, body in dims_raw.items():
        if not isinstance(body, dict):
            raise ConfigError(f"Rubric {path.name}: dimension '{key}' must be a mapping")
        _require(body, ["label", "description", "anchors"], f"Rubric dimension '{key}'")
        anchors = {str(k): str(v).strip() for k, v in body["anchors"].items()}
        for anchor_key in ("1", "3", "5"):
            if anchor_key not in anchors:
                raise ConfigError(
                    f"Rubric dimension '{key}' is missing anchor for score {anchor_key}"
                )
        dimensions.append(
            RubricDimension(
                key=str(key),
                label=str(body["label"]).strip(),
                description=str(body["description"]).strip(),
                anchors=anchors,
            )
        )
    return Rubric(dimensions=dimensions)
