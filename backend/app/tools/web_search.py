import logging
import os
import requests

logger = logging.getLogger("brahmastra")


class WebSearchTool:
    def __init__(self, timeout: int = 12) -> None:
        self.timeout = timeout

    def search(self, query: str, max_results: int = 4) -> list[dict]:
        tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
        if tavily_key:
            try:
                resp = requests.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": tavily_key,
                        "query": query,
                        "search_depth": "basic",
                        "max_results": max_results,
                    },
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                return [
                    {
                        "content": item.get("content", "").strip(),
                        "source": item.get("title", "Web Result"),
                        "url": item.get("url"),
                        "page": None,
                    }
                    for item in resp.json().get("results", [])
                ]
            except Exception as exc:
                logger.warning(f"[WebSearch] Tavily failed, falling back to DuckDuckGo: {exc}")

        try:
            resp = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            if data.get("AbstractText"):
                results.append(
                    {
                        "content": data["AbstractText"],
                        "source": data.get("AbstractSource") or "DuckDuckGo",
                        "url": data.get("AbstractURL") or None,
                        "page": None,
                    }
                )
            for topic in data.get("RelatedTopics", []):
                if len(results) >= max_results:
                    break
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(
                        {
                            "content": topic["Text"],
                            "source": "DuckDuckGo",
                            "url": topic.get("FirstURL") or None,
                            "page": None,
                        }
                    )
            return results
        except Exception as exc:
            logger.error(f"[WebSearch] Search failed: {exc}")
            return []


web_search_tool = WebSearchTool()