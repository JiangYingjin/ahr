"""Web search: Exa MCP (free, no key) → Exa API (key) → DuckDuckGo (fallback)."""

import os
import re
import json
import urllib.parse
import httpx
from langchain_core.tools import tool

EXA_MCP_URL = "https://mcp.exa.ai/mcp"


def _exa_mcp_search(query: str, num_results: int = 8) -> str | None:
    """Search via Exa MCP free tier (no API key required)."""
    try:
        resp = httpx.post(
            EXA_MCP_URL,
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {
                    "name": "web_search_exa",
                    "arguments": {"query": query, "numResults": num_results},
                },
            },
            timeout=30,
        )
        if resp.status_code != 200:
            return None

        for line in resp.text.split("\n"):
            if line.startswith("data: "):
                data = json.loads(line[6:])
                content_list = data.get("result", {}).get("content", [])
                for c in content_list:
                    if c.get("type") == "text":
                        return c["text"]
    except Exception:
        pass
    return None


def _exa_api_search(query: str, num_results: int = 8) -> str | None:
    """Search via Exa REST API (requires EXA_API_KEY, richer results)."""
    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        return None
    try:
        resp = httpx.post(
            "https://api.exa.ai/search",
            headers={"x-api-key": api_key, "Content-Type": "application/json"},
            json={
                "query": query, "type": "auto", "numResults": num_results,
                "contents": {"highlights": {"maxCharacters": 500}},
            },
            timeout=30,
        )
        if resp.status_code != 200:
            return f"Exa API: HTTP {resp.status_code}"

        data = resp.json()
        results = data.get("results", [])
        if not results:
            return "Exa: no results found"

        lines = [f"Search results for '{query}' ({len(results)} results):\n"]
        for i, r in enumerate(results[:num_results], 1):
            title = r.get("title", "?")
            url = r.get("url", "")
            highlights = r.get("highlights", [])
            published = r.get("publishedDate", "")
            lines.append(f"{i}. [{title}]({url})")
            if published:
                lines.append(f"   ({published[:10]})")
            if highlights:
                for h in highlights[:2]:
                    lines.append(f"   {h[:300]}")
            lines.append("")
        return "\n".join(lines)
    except Exception:
        return None


def _duckduckgo_search(query: str) -> str:
    """Fallback search via DuckDuckGo HTML (titles + snippets)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            client.get("https://duckduckgo.com/", headers=headers)
            resp = client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={**headers, "Referer": "https://duckduckgo.com/"},
            )
            if resp.status_code != 200:
                return f"Search unavailable (HTTP {resp.status_code})"

            html = resp.text
            titles, snippets = [], []
            for a_tag in re.finditer(r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.DOTALL):
                raw_url = a_tag.group(1)
                title = re.sub(r'<[^>]+>', '', a_tag.group(2)).strip()
                url = urllib.parse.unquote(raw_url.split("uddg=")[1].split("&")[0]) if "uddg=" in raw_url else raw_url
                titles.append((title, url))
            for s_tag in re.finditer(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL):
                snippets.append(re.sub(r'<[^>]+>', '', s_tag.group(1)).strip())

            if titles:
                out = [f"Search results for '{query}' ({len(titles)} results):\n"]
                for i, (title, url) in enumerate(titles[:8]):
                    out.append(f"{i+1}. [{title}]({url})")
                    if i < len(snippets) and snippets[i]:
                        out.append(f"   {snippets[i][:300]}")
                    out.append("")
                return "\n".join(out)

            text = re.sub(r'<[^>]+>', ' ', html)
            text = re.sub(r'\s+', ' ', text).strip()
            return f"Searched '{query}'. Raw excerpt: {text[:800]}..."
    except Exception as e:
        return f"Search failed: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use this for real-time queries.

    Three tiers (tried in order):
    1. Exa MCP (free, no key) — rich results with highlights + published dates
    2. Exa API (EXA_API_KEY) — even richer, with full page text
    3. DuckDuckGo — titles + snippets fallback
    """
    result = _exa_mcp_search(query)
    if result:
        return result
    result = _exa_api_search(query)
    if result:
        return result
    return _duckduckgo_search(query)
