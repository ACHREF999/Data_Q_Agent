"""The agent's structured working memory.

The LLM writes into it through tools (record_hypothesis, flag_for_human, ...).
It serves three purposes:
  * memory that survives when old tool outputs are trimmed from the context,
  * rules (repairs must reference a hypothesis; finish needs all hypotheses closed),
  * the raw material for the final report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Hypothesis:
    id: str
    statement: str
    columns: list[str]
    status: str = "open"            # open | supported | rejected | repaired | unresolved
    evidence: list[str] = field(default_factory=list)


@dataclass
class HumanFlag:
    id: str
    description: str
    columns: list[str]
    row_ids: list[str]
    reason: str
    hypothesis_id: str | None = None


@dataclass
class AgentState:
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)
    flags: list[HumanFlag] = field(default_factory=list)
    finished: bool = False
    final_summary: str | None = None
    step: int = 0
    stop_reason: str | None = None   # set when the run ended abnormally
    auto_rolled_back: list = field(default_factory=list)   # unverified repairs undone at the end

    def to_dict(self) -> dict:
        return {
            "hypotheses": [asdict(h) for h in self.hypotheses.values()],
            "flags": [asdict(f) for f in self.flags],
            "finished": self.finished,
            "final_summary": self.final_summary,
            "steps_used": self.step,
            "stop_reason": self.stop_reason,
            "auto_rolled_back": self.auto_rolled_back,
        }
