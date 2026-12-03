"""Harness 自进化：失败分析 → 改动提案 → 同任务对照 → 经验库。

Phase 1 只覆盖 prompt / skill / tool_guidance / max_steps 四个可编辑面，
不自动生成源码改动。设计见 docs/proposals/ahr/evolution/。
"""
from runtime.evolve.apply import (
    adopt_change,
    applied_path,
    current_applied,
    overlay_max_steps,
    overlay_prompt,
    rollback,
)
from runtime.evolve.models import (
    ExperienceEntry,
    FailureSignal,
    HarnessChange,
    ProbeResult,
    RunScore,
)
from runtime.evolve.policy import (
    DecisionPoint,
    ExplorationPolicy,
    available_policies,
    build_policy,
)
from runtime.evolve.probe import (
    persist_change,
    probe_dry_run,
    probe_execute,
    score_events,
    score_run_dir,
)
from runtime.evolve.propose import EDITABLE_TARGETS, propose_change, summarize_signals
from runtime.evolve.replay import compare, compare_structured, extract_decisions, replay
from runtime.evolve.signals import analyze_events, analyze_run
from runtime.evolve.store import (
    append_entry,
    evolve_dir,
    library_path,
    load_entries,
    load_proposal,
    save_proposal,
    summarize_for_prompt,
)

__all__ = [
    "EDITABLE_TARGETS",
    "DecisionPoint",
    "ExperienceEntry",
    "ExplorationPolicy",
    "FailureSignal",
    "HarnessChange",
    "ProbeResult",
    "RunScore",
    "adopt_change",
    "analyze_events",
    "analyze_run",
    "append_entry",
    "applied_path",
    "available_policies",
    "build_policy",
    "compare",
    "compare_structured",
    "current_applied",
    "evolve_dir",
    "extract_decisions",
    "library_path",
    "load_entries",
    "load_proposal",
    "overlay_max_steps",
    "overlay_prompt",
    "persist_change",
    "probe_dry_run",
    "probe_execute",
    "propose_change",
    "replay",
    "rollback",
    "save_proposal",
    "score_events",
    "score_run_dir",
    "summarize_for_prompt",
    "summarize_signals",
]