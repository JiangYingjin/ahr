"""MCP 模块单元测试：数据模型 / 传输 / 缓存 / 配置 / 管理器。

每个测试文件覆盖一个正交行为，零网络 I/O，零子进程，毫秒级完成。
"""

from __future__ import annotations

import json
import asyncio
from pathlib import Path

from runtime.tools.mcp._models import MCPToolSchema, MCPServerInfo
from runtime.tools.mcp._client import JsonRpcTransport, ToolSchemaCache, MCP_CACHE_TTL
from runtime.tools.mcp._config import resolve_mcp_config
from runtime.tools.mcp._manager import MCPClientManager


# ── 数据模型 ──────────────────────────────────────────────────


class TestMCPToolSchema:
    def test_default_fields(self):
        s = MCPToolSchema(name="test", description="")
        assert s.name == "test"
        assert s.description == ""
        assert s.input_schema == {}

    def test_full_construction(self):
        s = MCPToolSchema(name="x", description="desc", input_schema={"type": "object"})
        assert s.description == "desc"
        assert s.input_schema == {"type": "object"}

    def test_from_dict(self):
        d = {"name": "a", "description": "b", "input_schema": {"c": 1}}
        s = MCPToolSchema(**d)
        assert s.name == "a" and s.input_schema == {"c": 1}


class TestMCPServerInfo:
    def test_default_transport(self):
        s = MCPServerInfo(name="s1", command="/bin/true", args=[])
        assert s.transport == "stdio"

    def test_custom_transport(self):
        s = MCPServerInfo(name="s1", command="", args=[], transport="http")
        assert s.transport == "http"


# ── JSON-RPC 传输 ────────────────────────────────────────


class _TestTransport(JsonRpcTransport):
    """Minimal concrete subclass for testing."""
    async def _request(self, method, params=None):
        return {"tools": [{"name": "t1", "description": "d1"}],
                "content": [{"type": "text", "text": "ok"}]}


class TestJsonRpcTransport:
    def test_build_request_increments_id(self):
        t = _TestTransport()
        r1 = json.loads(t._build_request("ping", None))
        r2 = json.loads(t._build_request("ping", None))
        assert r1["id"] == 1 and r2["id"] == 2
        assert r1["method"] == r2["method"] == "ping"
        assert r1["jsonrpc"] == "2.0"

    def test_build_request_with_params(self):
        t = _TestTransport()
        r = json.loads(t._build_request("call", {"x": 1}))
        assert r["params"] == {"x": 1}

    def test_build_request_no_params(self):
        t = _TestTransport()
        r = json.loads(t._build_request("list", None))
        assert r["params"] == {}

    def test_parse_tools_empty(self):
        t = _TestTransport()
        assert t._parse_tools({}) == []

    def test_parse_tools(self):
        t = _TestTransport()
        raw = {"tools": [
            {"name": "a", "description": "desc a", "inputSchema": {"type": "object"}},
            {"name": "b"},
        ]}
        parsed = t._parse_tools(raw)
        assert len(parsed) == 2
        assert parsed[0].name == "a" and parsed[0].input_schema == {"type": "object"}
        assert parsed[1].name == "b" and parsed[1].description == ""

    def test_list_tools_caches(self):
        t = _TestTransport()
        r1 = asyncio.run(t.list_tools())
        assert len(r1) == 1
        # Second call hits in-memory cache, no _request
        r2 = asyncio.run(t.list_tools())
        assert r2 is r1

    def test_call_tool_extracts_text(self):
        t = _TestTransport()
        result = asyncio.run(t.call_tool("x"))
        assert result == "ok"

    def test_get_cached_returns_none_initially(self):
        t = _TestTransport()
        assert t.get_cached() is None

    def test_get_cached_after_list_tools(self):
        t = _TestTransport()
        asyncio.run(t.list_tools())
        assert t.get_cached() is not None
        assert len(t.get_cached()) == 1


# ── 磁盘缓存 ──────────────────────────────────────────────


class TestToolSchemaCache:
    def test_save_then_load_roundtrip(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        cache = ToolSchemaCache("test_srv")
        tools = [MCPToolSchema(name="t1", description="d1", input_schema={"k": "v"})]
        cache.save(tools)
        loaded = cache.load()
        assert loaded is not None
        assert len(loaded) == 1
        assert loaded[0].name == "t1"
        assert loaded[0].input_schema == {"k": "v"}

    def test_load_missing_file(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        cache = ToolSchemaCache("missing")
        assert cache.load() is None

    def test_load_empty_file(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        cache = ToolSchemaCache("missing")
        cache._file.parent.mkdir(parents=True, exist_ok=True)
        cache._file.write_text("")
        assert cache.load() is None

    def test_load_corrupted_file(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        cache = ToolSchemaCache("corrupt")
        cache._file.parent.mkdir(parents=True, exist_ok=True)
        cache._file.write_text("not json")
        assert cache.load() is None

    def test_load_expired(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        cache = ToolSchemaCache("old")
        cache.save([MCPToolSchema(name="t1", description="")])
        data = json.loads(cache._file.read_text())
        data["ts"] = 0
        cache._file.write_text(json.dumps(data))
        assert cache.load() is None


# ── 配置解析 ──────────────────────────────────────────────


class TestResolveMCPConfig:
    def test_no_config_file(self):
        assert resolve_mcp_config("/nonexistent/path.json") is None

    def test_valid_config(self, tmp_path: Path):
        cfg_file = tmp_path / "mcp.json"
        cfg_file.write_text(json.dumps({
            "mcp": {
                "exa": {"type": "remote", "url": "https://mcp.exa.ai/mcp"}
            }
        }))
        servers = resolve_mcp_config(str(cfg_file))
        assert servers is not None
        assert "exa" in servers
        assert servers["exa"]["url"] == "https://mcp.exa.ai/mcp"

    def test_config_without_mcp_key(self, tmp_path: Path):
        """Backward compat: servers dict can be at top level."""
        cfg_file = tmp_path / "mcp.json"
        cfg_file.write_text(json.dumps({
            "exa": {"type": "remote", "url": "https://mcp.exa.ai/mcp"}
        }))
        servers = resolve_mcp_config(str(cfg_file))
        assert servers and "exa" in servers

    def test_invalid_json(self, tmp_path: Path):
        cfg_file = tmp_path / "mcp.json"
        cfg_file.write_text("{invalid")
        assert resolve_mcp_config(str(cfg_file)) is None

    def test_empty_config(self, tmp_path: Path):
        cfg_file = tmp_path / "mcp.json"
        cfg_file.write_text("{}")
        assert resolve_mcp_config(str(cfg_file)) is None


# ── 管理器（无网络）───────────────────────────────────────


class TestMCPClientManager:
    def test_add_server_stdio(self):
        m = MCPClientManager()
        m.add_server("fmt", transport="stdio", command="fmt", args=[])
        assert "fmt" in m._clients
        assert m._clients["fmt"]._server.command == "fmt"

    def test_add_server_http(self):
        m = MCPClientManager()
        m.add_server("exa", transport="http", url="https://mcp.exa.ai/mcp")
        assert "exa" in m._clients
        assert m._clients["exa"]._url == "https://mcp.exa.ai/mcp"

    def test_add_server_default_stdio(self):
        m = MCPClientManager()
        m.add_server("x", command="cmd")
        assert "x" in m._clients

    def test_get_cached_tools_no_clients(self):
        m = MCPClientManager()
        assert m.get_cached_tools() == []

    def test_call_tool_not_found(self):
        m = MCPClientManager()
        result = asyncio.run(m.call_tool("nonexistent"))
        assert "not found" in result

    def test_close_all_empty(self):
        m = MCPClientManager()
        asyncio.run(m.close_all())


# ── 工具调用包装器 ────────────────────────────────────────


class TestToolCallable:
    def test_name_and_description(self):
        m = MCPClientManager()
        s = MCPToolSchema(name="t1", description="desc")
        c = m.make_tool_callable(s)
        assert c.name == "t1"
        assert c.description == "desc"
        assert c.__name__ == "t1"
        assert c.__doc__ == "desc"
