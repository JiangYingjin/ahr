"""Harness 自进化：失败信号、改动提案、对照结果与经验库条目。

设计见 ``docs/proposals/ahr/evolution/phase-1-harness-evolve.md``。
本模块只依赖标准库，不引入任何外部服务。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


def _now() -> str:
    return datetime.now().astimezone().isoformat()


@dataclass
class FailureSignal:
    """从一次 run 的事件流中提取的失败/低效信号（规则提取，不调 LLM）。"""

    run_id: str
    kind: str            # tool_error | max_steps | loop | no_output | judge_low
    step: int
    tool: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HarnessChange:
    """一次可编辑面内的最小改动。"""

    change_id: str
    target: str          # system_prompt | skill | tool_guidance | max_steps
    op: str              # add | replace | remove
    payload: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    domain: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarnessChange":
        return cls(
            change_id=data["change_id"],
            target=data["target"],
            op=data["op"],
            payload=data.get("payload", {}),
            rationale=data.get("rationale", ""),
            domain=data.get("domain", "general"),
        )


@dataclass
class RunScore:
    """一次运行的评分快照。"""

    success: bool
    steps: int
    tool_calls: int
    tokens: int
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProbeResult:
    """同一任务上 baseline vs candidate 的对照结果。"""

    task: str
    baseline: RunScore
    candidate: RunScore
    adopted: bool
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperienceEntry:
    """经验库条目：采用/拒绝都记，拒绝也是证据。"""

    ts: str
    domain: str
    change: HarnessChange
    probe: ProbeResult
    lesson: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "domain": self.domain,
            "change": self.change.to_dict(),
            "probe": self.probe.to_dict(),
            "lesson": self.lesson,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperienceEntry":
        p = data["probe"]
        return cls(
            ts=data["ts"],
            domain=data.get("domain", "general"),
            change=HarnessChange.from_dict(data["change"]),
            probe=ProbeResult(
                task=p["task"],
                baseline=RunScore(**p["baseline"]),
                candidate=RunScore(**p["candidate"]),
                adopted=p["adopted"],
                evidence=p.get("evidence", ""),
            ),
            lesson=data.get("lesson", ""),
        )