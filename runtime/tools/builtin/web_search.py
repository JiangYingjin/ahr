"""网页搜索与抓取：DuckDuckGo 搜索 + 直接 HTTP 抓取。"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

import httpx
from runtime.core.types import tool


# ── web_search ──────────────────────────────────────────────────────


def _ddg_search(query: str) -> str:
    """通过 DuckDuckGo HTML 接口搜索（降级方案）。"""
    headers: dict[str, str] = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept-Language": "en-US,en;q=0.9"}
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            client.get("https://duckduckgo.com/", headers=headers)
            resp: httpx.Response = client.get("https://html.duckduckgo.com/html/", params={"q": query}, headers={**headers, "Referer": "https://duckduckgo.com/"})
            if resp.status_code != 200:
                return f"Search unavailable (HTTP {resp.status_code})"
            html: str = resp.text
            titles: list[tuple[str, str]] = []
            snippets: list[str] = []
            for a in re.finditer(r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.DOTALL):
                raw_url: str = a.group(1)
                title: str = re.sub(r'<[^>]+>', '', a.group(2)).strip()
                url: str = urllib.parse.unquote(raw_url.split("uddg=")[1].split("&")[0]) if "uddg=" in raw_url else raw_url
                titles.append((title, url))
            for s in re.finditer(r'<a class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL):
                snippets.append(re.sub(r'<[^>]+>', '', s.group(1)).strip())
            if titles:
                out: list[str] = [f"Search results for '{query}' ({len(titles)} results):\n"]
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
    """Search the web for current information. Used for real-time queries.

    Uses DuckDuckGo as the default backend.

    Args:
        query: Search query string.
    """
    return _ddg_search(query)


# ── web_fetch ────────────────────────────────────────────────────────

@tool
def web_fetch(url: str, max_chars: int = 10000) -> str:
    """Fetch a webpage and return it as clean text. Use after web_search to read full articles.

    Args:
        url: Full URL to fetch.
        max_chars: Maximum characters to return (default: 10000).
    """
    try:
        resp: httpx.Response = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
        if resp.status_code != 200:
            return f"Fetch failed: HTTP {resp.status_code}"
        text: str = re.sub(r'<script[^>]*>.*?</script>', '', resp.text, flags=re.DOTALL)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:8000]
    except Exception as e:
        return f"Fetch failed: {e}"
