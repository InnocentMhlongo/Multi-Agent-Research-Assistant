import requests
import re


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web using DuckDuckGo's HTML search.
    Returns a list of {title, url, snippet} dicts.
    """
    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/120.0.0.0 Safari/537.36'
        )
    }

    # Use DuckDuckGo lite HTML endpoint for real search results
    url = 'https://html.duckduckgo.com/html/'
    params = {'q': query}

    try:
        response = requests.post(url, data=params, headers=headers, timeout=10)
        response.raise_for_status()
        html = response.text

        results = []

        # Parse result blocks from DuckDuckGo HTML
        result_blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            html,
            re.DOTALL
        )

        for href, title_html, snippet_html in result_blocks[:max_results]:
            # Clean HTML tags
            title = re.sub(r'<[^>]+>', '', title_html).strip()
            snippet = re.sub(r'<[^>]+>', '', snippet_html).strip()

            # Decode common HTML entities
            for entity, char in [('&amp;', '&'), ('&lt;', '<'),
                                  ('&gt;', '>'), ('&#x27;', "'"),
                                  ('&quot;', '"'), ('&#39;', "'")]:
                title = title.replace(entity, char)
                snippet = snippet.replace(entity, char)

            if title and href.startswith('http'):
                results.append({
                    'title': title[:120],
                    'url': href,
                    'snippet': snippet or title
                })

        # Fallback to JSON API if HTML parsing returned nothing
        if not results:
            results = _json_api_search(query, max_results)

        return results

    except requests.exceptions.RequestException as e:
        print(f'  [web_search] Request error: {e}')
        return []


def _json_api_search(query: str, max_results: int = 5) -> list[dict]:
    """Fallback using DuckDuckGo JSON API."""
    url = 'https://api.duckduckgo.com/'
    params = {
        'q': query,
        'format': 'json',
        'no_redirect': 1,
        'no_html': 1,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        results = []

        # Try AbstractText first (best single result)
        if data.get('AbstractText') and data.get('AbstractURL'):
            results.append({
                'title': data.get('Heading', query)[:120],
                'url': data['AbstractURL'],
                'snippet': data['AbstractText']
            })

        # Then RelatedTopics
        for item in data.get('RelatedTopics', [])[:max_results]:
            if 'Text' in item and 'FirstURL' in item:
                results.append({
                    'title': item['Text'][:80],
                    'url': item['FirstURL'],
                    'snippet': item['Text']
                })
            elif 'Topics' in item:
                for sub in item['Topics']:
                    if 'Text' in sub and 'FirstURL' in sub:
                        results.append({
                            'title': sub['Text'][:80],
                            'url': sub['FirstURL'],
                            'snippet': sub['Text']
                        })

        return results[:max_results]
    except Exception:
        return []
