"""Web search using Exa Search API (reliable, free tier available)."""

import os
import httpx
from pathlib import Path
from langchain_core.tools import tool


def _exa_search(query: str, num_results: int = 8) -> str | None:
    """Search via Exa API. Returns formatted results or None if unavailable."""
    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        return None

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                "https://api.exa.ai/search",
                headers={
                    "x-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "type": "auto",
                    "numResults": num_results,
                    "contents": {"highlights": {"maxCharacters": 500}},
                },
            )
            if resp.status_code == 401:
                return "Exa: invalid API key"
            if resp.status_code == 429:
                return "Exa: rate limit exceeded (free tier)"
            if resp.status_code != 200:
                return f"Exa: HTTP {resp.status_code}"

            data = resp.json()
            results = data.get("results", [])
            if not results:
                return "Exa: no results found"

            lines = [f"Search results for '{query}' ({len(results)} results):\n"]
            for i, r in enumerate(results[:num_results], 1):
                title = r.get("title", "?")
                url = r.get("url", "")
                highlights = r.get("highlights", [])
                lines.append(f"{i}. [{title}]({url})")
                if highlights:
                    for h in highlights[:2]:
                        lines.append(f"   {h[:200]}")
                lines.append("")
            return "\n".join(lines)

    except httpx.ConnectError:
        return None  # fallback
    except Exception as e:
        return f"Search error: {e}"


def _duckduckgo_search(query: str) -> str:
    """Fallback search via DuckDuckGo HTML."""
    import re
    import urllib.parse
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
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
            results = []
            for a_tag in re.finditer(r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.DOTALL):
                raw_url = a_tag.group(1)
                title = re.sub(r'<[^>]+>', '', a_tag.group(2)).strip()
                # Decode DuckDuckGo redirect URL: //duckduckgo.com/l/?uddg=ENCODED_URL&rut=...
                import urllib.parse
                if "uddg=" in raw_url:
                    parsed = urllib.parse.parse_qs(raw_url.split("uddg=")[1].split("&")[0])
                    # The uddg value is URL-encoded
                    url = urllib.parse.unquote(raw_url.split("uddg=")[1].split("&")[0])
                else:
                    url = raw_url
                results.append(f"[{title}]({url})")

            if results:
                return f"Search results for '{query}' ({len(results)} results):\n\n" + "\n\n".join(results[:8])

            text = re.sub(r'<[^>]+>', ' ', html)
            text = re.sub(r'\s+', ' ', text).strip()
            return f"Searched '{query}'. Raw excerpt: {text[:800]}..."

    except Exception as e:
        return f"Search failed: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use this for real-time queries.

    Set EXA_API_KEY in .env for reliable search via Exa (free tier).
    Without it, falls back to DuckDuckGo (may be rate-limited).
    Get a free key at https://dashboard.exa.ai/api-keys
    """
    result = _exa_search(query)
    if result is not None:
        return result
    return _duckduckgo_search(query)
