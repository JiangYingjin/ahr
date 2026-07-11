# MCP (Model Context Protocol) — 协议说明

> MCP 是一个开放标准，定义 AI 应用如何通过 JSON-RPC 2.0 调用外部工具和数据源。

---

## 协议层级

```
┌──────────────────────────────────────┐
│  Client (Agent Harness Runtime)      │
│  ┌──────────┐  ┌──────────┐         │
│  │Tool Call │  │ Resource │         │
│  │ (执行)    │  │ (读取)   │         │
│  └────┬─────┘  └────┬─────┘         │
│       │             │               │
│  ┌────▼─────────────▼─────┐         │
│  │   JSON-RPC 2.0 Layer   │         │
│  └────┬───────────────────┘         │
│       │                             │
│  ┌────▼─────┐  ┌──────────┐  ┌───┐ │
│  │  stdio   │  │  HTTP    │  │SSE│ │
│  │(subproc) │  │(request) │  │(推)│ │
│  └──────────┘  └──────────┘  └───┘ │
└──────────────────────────────────────┘
            │
┌───────────▼──────────────────────────┐
│  Server (Exa, filesystem, etc.)      │
│  ├─ web_search_exa                   │
│  ├─ web_fetch_exa                    │
│  └─ read_file / write_file           │
└──────────────────────────────────────┘
```

---

## 传输层

### stdio（子进程通信）

Server 作为子进程启动，通过 `stdin` 接收 JSON-RPC 请求，通过 `stdout` 返回。每行一个 JSON 对象。

```
→ {"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}
← {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}
```

### HTTP + SSE（远程通信）

Server 作为 HTTP 服务。客户端发送 `POST` 请求，Server 通过 Server-Sent Events 返回。

```
→ POST /mcp
   Content-Type: application/json
   Accept: application/json, text/event-stream

   {"jsonrpc":"2.0","id":1,"method":"tools/call","params":{...}}

← event: message
   data: {"jsonrpc":"2.0","id":1,"result":{"content":[...]}}
```

---

## 核心方法

| 方法 | 作用 | 示例 |
|------|------|------|
| `tools/list` | 获取可用工具列表 | `{"method":"tools/list"}` |
| `tools/call` | 调用指定工具 | `{"method":"tools/call","params":{"name":"web_search_exa","arguments":{...}}}` |
| `resources/list` | 获取可用资源列表 | `{"method":"resources/list"}` |
| `resources/read` | 读取指定资源 | `{"method":"resources/read","params":{"uri":"..."}}` |

---

## Exa MCP 调用示例

### 请求结构

```python
import httpx

resp = httpx.post(
    "https://mcp.exa.ai/mcp",
    headers={
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    },
    json={
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",        # 工具名
            "arguments": {                    # 工具参数
                "query": "AI agent 2026",
                "numResults": 8
            }
        }
    },
    timeout=30,
)
```

### 响应解析（SSE）

```python
for line in resp.text.split("\n"):
    if line.startswith("data: "):
        data = json.loads(line[6:])                 # 取 "data: " 后的 JSON
        content_list = data["result"]["content"]    # [{"type":"text","text":"..."}]
        for c in content_list:
            if c["type"] == "text":
                print(c["text"])                    # 搜索结果正文
```

### 完整回复示例

```
data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"Title: ...\nURL: ...\n..."}]}}
```

---

## 在我们的 Agent 中的使用

```python
# 1. 搜索
result = web_search.invoke({"query": "MCP protocol 2026"})
# → Exa MCP (free) → Exa API (key) → DuckDuckGo

# 2. 获取页面内容
content = web_fetch.invoke({"url": "https://modelcontextprotocol.io", "max_chars": 5000})
# → Exa MCP (free) → 直接 HTTP GET
```

两个工具的调用链路：

```
web_search.invoke()
  ├─ _mcp_call("web_search_exa", {query, numResults})
  │    → POST https://mcp.exa.ai/mcp
  │    → 解析 SSE → 返回结构化文本
  │    → 成功 → 返回
  ├─ _exa_api_search() [有 EXA_API_KEY 时]
  │    → POST https://api.exa.ai/search
  │    → 成功 → 返回
  └─ _ddg_search()
       → DuckDuckGo HTML 解析（fallback）

web_fetch.invoke()
  ├─ _mcp_call("web_fetch_exa", {urls: [url], maxCharacters})
  │    → 成功 → 返回
  └─ 直接 HTTP GET + HTML 清理
       → 正则去除 script/style 标签
       → 去除 HTML 标签 → 返回纯文本
```

---

## 关键设计要点

1. **SSE 不能直接用 `resp.json()` 解析**——需要逐行扫描 `data: ` 前缀
2. **Exa MCP 免费版无 key，但限频**——生产环境建议配置 `EXA_API_KEY` 走 REST API
3. **`web_fetch_exa` 的 `urls` 是数组**（不是字符串），支持批量抓取
4. **MCP 的 HTTP transport 要求 `Accept: application/json, text/event-stream`**——否则返回 406
