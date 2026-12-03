"""已采用改动的生效链路：applied 账本 + 注入 + 回滚。

设计判断：
- 采用不是「写进配置就完事」，要能回答「下一次运行为什么不一样」。
  因此每次采用/回滚都追加到 ``~/.ahr/evolve/applied.jsonl``，当前状态由日志推导。
- 生效只做两件事：向 system prompt 追加文本、覆盖默认 max_steps。
  不改源码、不改工具实现，保持「只改 harness」的边界。
- 回滚是追加一条 rollback 记录，并恢复 skill 文件备份；历史不删除。
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from runtime.evolve.models import HarnessChange
from runtime.settings import settings


def evolve_dir(base: Path | None = None) -> Path:
    root = base or (settings.ahr_dir / "evolve")
    root.mkdir(parents=True, exist_ok=True)
    return root


def applied_path(base: Path | None = None) -> Path:
    return evolve_dir(base) / "applied.jsonl"


def _append(record: dict[str, Any], base: Path | None = None) -> Path:
    path = applied_path(base)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_records(base: Path | None = None) -> list[dict[str, Any]]:
    path = applied_path(base)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def current_applied(domain: str | None = None, base: Path | None = None) -> list[dict[str, Any]]:
    """按日志推导当前生效的改动：adopt 后未被 rollback 的条目。"""
    active: dict[str, dict[str, Any]] = {}
    for record in load_records(base):
        change_id = str(record.get("change_id", ""))
        if not change_id:
            continue
        if record.get("action") == "adopt":
            active[change_id] = record
        elif record.get("action") == "rollback":
            active.pop(change_id, None)
    result = list(active.values())
    if domain:
        result = [r for r in result if r.get("domain") in (domain, "all")]
    return result


def overlay_prompt(domain: str | None = None, base: Path | None = None) -> str:
    """把所有生效改动的文本拼成可注入 system prompt 的段落。"""
    lines: list[str] = []
    for record in current_applied(domain=domain, base=base):
        text = str(record.get("text", "")).strip()
        if text:
            lines.append(f"- ({record.get('target', '?')}) {text}")
    if not lines:
        return ""
    return "Harness changes adopted from earlier probes (active):\n" + "\n".join(lines)


def overlay_max_steps(default: int, domain: str | None = None, base: Path | None = None) -> int:
    """最后一条生效的 max_steps 改动覆盖默认值。"""
    result = default
    for record in current_applied(domain=domain, base=base):
        if record.get("target") == "max_steps" and record.get("max_steps"):
            result = int(record["max_steps"])
    return result


def adopt_change(
    change: HarnessChange,
    evidence: str = "",
    skills_dir: Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    """记录一次采用，并在需要时落盘 skill。返回账本记录。"""
    from runtime.evolve.probe import persist_change

    skill_path = ""
    skill_existed = False
    backup = ""
    if change.target == "skill":
        name = str(change.payload.get("skill_name") or change.payload.get("name") or "").strip()
        resolved = (skills_dir or settings.skills_dir) / name / "SKILL.md" if name else None
        if resolved is not None:
            skill_existed = resolved.exists()
            if skill_existed:
                backups = sorted(resolved.parent.parent.glob(f".bak/{name}-*.md"))
                backup = str(backups[-1]) if backups else ""
        path = persist_change(change, skills_dir=skills_dir)
        skill_path = str(path) if path else ""
        if skill_path and skill_existed:
            # 采用后一定产生了新备份；回滚必须回到「上一次采用前」的版本。
            latest = _latest_backup(Path(skill_path), skills_dir)
            if latest:
                backup = latest

    record: dict[str, Any] = {
        "ts": datetime.now().astimezone().isoformat(),
        "action": "adopt",
        "change_id": change.change_id,
        "domain": change.domain,
        "target": change.target,
        "op": change.op,
        "text": str(change.payload.get("text", "")).strip(),
        "max_steps": int(change.payload["to"]) if change.target == "max_steps" and "to" in change.payload else None,
        "rationale": change.rationale,
        "evidence": evidence,
        "skill_path": skill_path,
        "skill_existed": skill_existed,
        "backup": backup,
    }
    _append(record, base)
    return record


def _latest_backup(skill_path: Path, skills_dir: Path | None) -> str:
    root = (skills_dir or settings.skills_dir) / ".bak"
    if not root.exists():
        return ""
    backups = sorted(root.glob(f"{skill_path.parent.name}-*.md"))
    return str(backups[-1]) if backups else ""


def rollback(change_id: str, base: Path | None = None) -> dict[str, Any]:
    """回滚一条已采用改动：追加 rollback 记录，skill 类恢复备份。"""
    record = next((r for r in current_applied(base=base) if r.get("change_id") == change_id), None)
    if record is None:
        raise KeyError(f"没有生效中的改动: {change_id}")

    restored = ""
    skill_path = record.get("skill_path") or ""
    if skill_path:
        path = Path(skill_path)
        backup = record.get("backup") or ""
        if backup and Path(backup).exists():
            shutil.copy2(backup, path)
            restored = backup
        elif not record.get("skill_existed") and path.exists():
            path.unlink()
            try:
                path.parent.rmdir()
            except OSError:
                pass
            restored = "(removed adopted skill)"

    entry: dict[str, Any] = {
        "ts": datetime.now().astimezone().isoformat(),
        "action": "rollback",
        "change_id": change_id,
        "restored": restored,
    }
    _append(entry, base)
    entry["change"] = record
    return entry