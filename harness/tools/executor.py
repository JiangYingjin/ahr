"""自定义工具执行器 — 替代 LangGraph 内置的 ToolNode。"""

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from harness.core.types import AIMessage, ToolMessage
from harness.tools.hooks import HookDecision, HookPipeline, HookResult


class ToolCall:
    """表示一次工具调用。"""
    def __init__(self, name: str, args: dict, id: str):
        self.name = name; self.args = args; self.id = id

    def __repr__(self):
        """返回工具调用的字符串表示。"""
        return f"ToolCall({self.name}, args={self.args})"


class ToolExecutor:
    """管理工具注册、执行和重试。"""
    def __init__(self, tools: list, max_retries: int = 2, hooks: Optional[HookPipeline] = None):
        self._tools = {t.name: t for t in tools}
        self.max_retries = max_retries
        self.hooks = hooks or HookPipeline()

    def parse_calls(self, message: AIMessage) -> list[ToolCall]:
        """从 AI 消息中提取工具调用列表。"""
        if not hasattr(message, "tool_calls") or not message.tool_calls:
            return []
        return [ToolCall(name=tc["name"], args=tc.get("args", {}), id=tc.get("id", f"call_{i}"))
                for i, tc in enumerate(message.tool_calls)]

    def execute(self, call: ToolCall) -> str:
        """执行工具调用，含钩子检查和自动重试。"""
        hook_result = self.hooks.run_before(call.name, call.args)
        if hook_result.decision == HookDecision.DENY:
            return f"[Denied] {hook_result.detail}"
        if hook_result.decision == HookDecision.ASK:
            return self._ask_and_wait(call, hook_result)

        tool = self._tools.get(call.name)
        if not tool:
            return f"Tool '{call.name}' not found. Available: {list(self._tools.keys())}"
        for attempt in range(1 + self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                result = tool.invoke(call.args)
                return str(result) if not isinstance(result, str) else result
            except Exception as e:
                last_error = f"Attempt {attempt + 1}/{1 + self.max_retries} failed: {e}\n{traceback.format_exc()[:500]}"
        return f"Error: {last_error}"

    def _ask_and_wait(self, call: ToolCall, hook_result: HookResult) -> str:
        """写入待审批文件，等待人工决策（最长 300 秒），然后执行或拒绝。"""
        run_dir = self._find_ask_run_dir()
        pending_dir = Path(run_dir) / "pending"
        pending_dir.mkdir(parents=True, exist_ok=True)
        call_id = hook_result.call_id or "call_" + os.urandom(4).hex()
        (pending_dir / f"{call_id}.json").write_text(
            json.dumps({"call_id": call_id, "tool": call.name, "args": call.args,
                        "reason": hook_result.reason, "ts": time.time()}, ensure_ascii=False))
        _write_blocked_status(Path(run_dir), pending_dir, step=_extract_status_step(Path(run_dir)))

        decision_file = pending_dir / f"{call_id}.decision"
        deadline = time.time() + 300
        while time.time() < deadline:
            if decision_file.exists():
                decision = json.loads(decision_file.read_text())
                decision_file.unlink()
                if decision.get("decision") == "reject":
                    return f"[Rejected] {decision.get('feedback', 'rejected by user')}"
                tool = self._tools.get(call.name)
                if not tool:
                    return f"Tool '{call.name}' not found"
                try:
                    result = tool.invoke(call.args)
                    return str(result) if not isinstance(result, str) else result
                except Exception as e:
                    return f"Error: {e}"
            time.sleep(1)
        return "[Timeout] Approval timed out (300s)"

    def _find_ask_run_dir(self) -> str:
        """查找 ASK 模式运行目录。"""
        for h in getattr(self.hooks, '_hooks', []):
            if hasattr(h, 'run_dir') and h.run_dir:
                return h.run_dir
        default = os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs"))
        try:
            dirs = sorted(Path(default).iterdir(), reverse=True)
            if dirs:
                return str(dirs[0])
        except Exception:
            pass
        return default

    def to_tool_messages(self, message: AIMessage) -> list[ToolMessage]:
        """将 AI 消息解析为工具消息列表。"""
        return [ToolMessage(content=self.execute(c), tool_call_id=c.id, name=c.name)
                for c in self.parse_calls(message)]

    def has_tool_calls(self, message: Any) -> bool:
        """检查消息是否包含工具调用。"""
        return isinstance(message, AIMessage) and bool(getattr(message, "tool_calls", None))


def _write_blocked_status(run_dir: Path, pending_dir: Path, step: int = 0):
    """写入阻塞状态文件，记录待审批数。"""
    pending_count = len(list(pending_dir.glob("*.json"))) if pending_dir.exists() else 0
    status_file = run_dir / "status"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(f"blocked  step={step}  pending={pending_count}")


def _extract_status_step(run_dir: Path) -> int:
    """从状态文件中提取步骤编号。"""
    try:
        parts = (run_dir / "status").read_text().strip().split()
        for p in parts:
            if p.startswith("step="):
                return int(p.split("=", 1)[1])
    except Exception:
        pass
    return 0
