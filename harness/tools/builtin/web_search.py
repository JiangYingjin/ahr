import httpx
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use this for real-time queries."""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                "https://lite.duckduckgo.com/lite/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            return f"Search results for '{query}' (status {resp.status_code}, {len(resp.text)} chars)"
    except Exception as e:
        return f"Search failed: {e}"
