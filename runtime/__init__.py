"""Agent Harness Runtime — standalone Agent engine.

Usage::

    # 新 API（推荐）
    from runtime import Runtime
    from runtime.settings import Settings, load_env

    load_env()
    async with Runtime(llm=my_llm, mode="yolo") as rt:
        result = await rt.run("Do something")

    # 底层 API
    from runtime import build_runtime, build_agent, Agent
    from runtime.settings import Settings
    from runtime.events.schema import Event, UserMessage  # event types (persistence)
    from runtime.core.types import UserMessage            # message types (LLM)
"""
from runtime.runtime import Runtime
from runtime.factory import build_runtime, build_agent
from runtime.core.agent import Engine
from runtime.core.types import AgentResult
from runtime.core.llm import LLMClient, LLMProtocol, get_llm, ConfigurationError
from runtime.core.types import (
    BaseMessage, UserMessage, AssistantMessage, ToolMessage, SystemMessage,
    AssistantMessageChunk, StopToken, tool, ToolInfo, tool_from_info,
)
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state, ReconstructedSession
from runtime.core.mock_llm import MockLLMClient
from runtime.guardrails import InputValidator, OutputValidator, is_config_protected
from runtime.skills import SkillInfo, discover_skills, format_available_skills, load_skill_content
from runtime.sandbox import bwrap_available, run_in_sandbox, sandbox_cmd

__all__ = [
    "Runtime",
    "build_runtime", "build_agent", "Engine", "AgentResult",
    "LLMClient", "LLMProtocol", "get_llm", "ConfigurationError",
    "BaseMessage", "UserMessage", "AssistantMessage", "ToolMessage", "SystemMessage",
    "AssistantMessageChunk", "StopToken", "tool", "ToolInfo", "tool_from_info",
    "EventRecorder", "load_events", "reconstruct_state", "ReconstructedSession",
    "MockLLMClient",
    "InputValidator", "OutputValidator", "is_config_protected",
    "SkillInfo", "discover_skills", "format_available_skills", "load_skill_content",
    "bwrap_available", "run_in_sandbox", "sandbox_cmd",
]
