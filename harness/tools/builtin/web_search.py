"""网页搜索与抓取：Exa MCP（免费）→ Exa API → DuckDuckGo 降级。"""

import os
import re
import json
import urllib.parse
import httpx
from harness.core.types import tool

EXA_MCP_URL = "https://mcp.exa.ai/mcp"


def _mcp_call(name: str, args: dict) -> str | None:
    """调用 Exa MCP 工具。返回文本内容，失败返回 None。"""
    try:
        resp = httpx.post(
            EXA_MCP_URL,
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}},
            timeout=30,
        )
        if resp.status_code != 200:
            return None
        for line in resp.text.split("\n"):
            if line.startswith("data: "):
                data = json.loads(line[6:])
                for c in data.get("result", {}).get("content", []):
                    if c.get("type") == "text" and c.get("text", "").strip():
                        return c["text"]
    except Exception:
        pass
    return None


# ── web_search ──────────────────────────────────────────────────────

def _exa_api_search(query: str, num_results: int = 8) -> str | None:
    """通过 Exa REST API 搜索。"""
    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        return None
    try:
        resp = httpx.post(
            "https://api.exa.ai/search",
            headers={"x-api-key": api_key, "Content-Type": "application/json"},
            json={"query": query, "type": "auto", "numResults": num_results, "contents": {"highlights": {"maxCharacters": 500}}},
            timeout=30,
        )
        if resp.status_code != 200:
            return None
        data, results = resp.json(), resp.json().get("results", [])
        if not results:
            return "Exa: no results found"
        lines = [f"Search results for '{query}' ({len(results)} results):\n"]
        for i, r in enumerate(results[:num_results], 1):
            lines.append(f"{i}. [{r.get('title','?')}]({r.get('url','')})")
            pub = r.get("publishedDate", "")
            if pub:
                lines.append(f"   ({pub[:10]})")
            for h in r.get("highlights", [])[:2]:
                lines.append(f"   {h[:300]}")
            lines.append("")
        return "\n".join(lines)
    except Exception:
        return None


def _ddg_search(query: str) -> str:
    """通过 DuckDuckGo HTML 接口搜索（降级方案）。"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept-Language": "en-US,en;q=0.9"}
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            client.get("https://duckduckgo.com/", headers=headers)
            resp = client.get("https://html.duckduckgo.com/html/", params={"q": query}, headers={**headers, "Referer": "https://duckduckgo.com/"})
            if resp.status_code != 200:
                return f"Search unavailable (HTTP {resp.status_code})"
            html = resp.text
            titles, snippets = [], []
            for a in re.finditer(r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.DOTALL):
                raw_url = a.group(1)
                title = re.sub(r'<[^>]+>', '', a.group(2)).strip()
                url = urllib.parse.unquote(raw_url.split("uddg=")[1].split("&")[0]) if "uddg=" in raw_url else raw_url
                titles.append((title, url))
            for s in re.finditer(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL):
                snippets.append(re.sub(r'<[^>]+>', '', s.group(1)).strip())
            if titles:
                out = [f"Search results for '{query}' ({len(titles)} results):\n"]
                for i, (t, u) in enumerate(titles[:8]):
                    out.append(f"{i+1}. [{t}]({u})")
                    if i < len(snippets) and snippets[i]:
                        out.append(f"   {snippets[i]}")
                    out.append("")
                return "\n".join(out)
            return f"Searched '{query}'. No structured results."
    except Exception as e:
        return f"Search failed: {e}"


@tool
def web_search(query: str) -> str:
    """搜索网页获取最新信息。用于实时查询。

    层级：Exa MCP（免费，无需密钥）→ Exa API（EXA_API_KEY）→ DuckDuckGo。
    """
    result = _mcp_call("web_search_exa", {"query": query, "numResults": 8})
    if result:
        return result
    result = _exa_api_search(query)
    if result:
        return result
    return _ddg_search(query)


# ── web_fetch ────────────────────────────────────────────────────────

@tool
def web_fetch(url: str, max_chars: int = 10000) -> str:
    """抓取网页内容为纯文本。在 web_search 之后用于阅读完整文章。

    层级：Exa MCP（免费，无需密钥）→ 直接 HTTP 抓取。
    """
    result = _mcp_call("web_fetch_exa", {"urls": [url], "maxCharacters": max_chars})
    if result:
        return result
    try:
        resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
        if resp.status_code != 200:
            return f"Fetch failed: HTTP {resp.status_code}"
        text = re.sub(r'<script[^>]*>.*?</script>', '', resp.text, flags=re.DOTALL)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:8000]
    except Exception as e:
        return f"Fetch failed: {e}"
