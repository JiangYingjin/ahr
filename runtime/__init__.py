"""Agent Harness Runtime — standalone Agent engine."""

from pathlib import Path

AHR_CACHE_DIR: Path = Path.home() / ".cache" / "ahr"

from runtime.core.agent import Agent
from runtime.core.types import AgentResult
from runtime.core.llm import LLMClient, get_llm
from runtime.core.types import (
    BaseMessage, UserMessage, AssistantMessage, ToolMessage, SystemMessage,
    AssistantMessageChunk, StopToken, tool, ToolInfo, tool_from_info,
)
from runtime.events.schema import Event, SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state, ReconstructedSession
from runtime.events.checkpoint import MockLLMClient
from runtime.guardrails import InputValidator, OutputValidator, is_config_protected
from runtime.skills import SkillInfo, discover_skills, format_available_skills, load_skill_content

