"""
Web search fallback using DuckDuckGo.
Used when the local knowledge base doesn't have relevant information.
"""

from typing import Optional


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """
    Search the web using DuckDuckGo and return results.
    Returns list of dicts with 'title', 'body', 'href' keys.
    """
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "href": r.get("href", ""),
                }
                for r in results
            ]
    except Exception:
        return []


def web_search_news(query: str, max_results: int = 3) -> list[dict]:
    """Search recent news articles."""
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.news(query, max_results=max_results))
            return [
                {
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "url": r.get("url", ""),
                    "date": r.get("date", ""),
                    "source": r.get("source", ""),
                }
                for r in results
            ]
    except Exception:
        return []
