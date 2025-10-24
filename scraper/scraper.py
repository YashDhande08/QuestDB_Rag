import json
import time
import re
import sys
from collections import deque
from typing import Dict, Iterable, List, Set, Tuple

import requests
from bs4 import BeautifulSoup, NavigableString, Tag


START_URL = "https://questdb.io/docs/"
USER_AGENT = (
    "rag-questdb-scraper/1.0 (+https://github.com/)"
)
REQUEST_TIMEOUT_S = 20
POLITE_DELAY_S = 0.5


def is_docs_url(url: str) -> bool:
    if not url:
        return False
    return url.startswith("https://questdb.io/docs/")


def normalize_url(url: str) -> str:
    # Remove fragments and trailing slashes (except root docs/)
    url = url.split("#")[0]
    if url.endswith("/") and url != START_URL:
        url = url[:-1]
    return url


def fetch(url: str) -> Tuple[int, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_S)
    return resp.status_code, resp.text


def extract_main_text(html: str, base_url: str) -> Tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    # Try to pick the most relevant content container
    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", attrs={"id": "__docusaurus"})
        or soup.body
    )

    if not main:
        return "", ""

    # Remove common non-content elements
    for selector in [
        "nav",
        "header",
        "footer",
        "aside",
        "script",
        "style",
        "form",
        "noscript",
        "svg",
    ]:
        for tag in main.select(selector):
            tag.decompose()

    # Find page title
    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else base_url

    # Extract text with basic structure preservation
    parts: List[str] = []
    for el in main.descendants:
        if isinstance(el, Tag) and el.name in {"h1", "h2", "h3", "h4"}:
            heading = el.get_text(" ", strip=True)
            if heading:
                parts.append("\n" + heading + "\n")
        elif isinstance(el, Tag) and el.name in {"p", "li", "pre", "code"}:
            text = el.get_text(" ", strip=True)
            if text:
                parts.append(text)
        elif isinstance(el, NavigableString):
            # Avoid raw strings that belong to structural elements handled above
            continue

    text = re.sub(r"\n{3,}", "\n\n", "\n".join(filter(None, parts))).strip()
    return title, text


def extract_links(html: str, base_url: str) -> Iterable[str]:
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("http://") or href.startswith("https://"):
            url = href
        elif href.startswith("/"):
            url = "https://questdb.io" + href
        else:
            # Skip hash or relative anchors not easily resolved
            continue
        url = normalize_url(url)
        if is_docs_url(url):
            yield url


def crawl(start_url: str = START_URL, max_pages: int = 5000) -> List[Dict[str, str]]:
    to_visit: deque[str] = deque([start_url])
    seen: Set[str] = set()
    results: List[Dict[str, str]] = []

    while to_visit and len(seen) < max_pages:
        url = to_visit.popleft()
        url = normalize_url(url)
        if url in seen:
            continue
        seen.add(url)

        try:
            status, html = fetch(url)
        except Exception as e:
            print(f"[WARN] Failed to fetch {url}: {e}")
            continue

        if status != 200:
            print(f"[WARN] Non-200 for {url}: {status}")
            continue

        title, text = extract_main_text(html, url)
        if text:
            results.append({"title": title, "url": url, "text": text})
            print(f"[OK] {url} -> {len(text)} chars")

        # Queue new links
        for link in extract_links(html, url):
            if link not in seen:
                to_visit.append(link)

        time.sleep(POLITE_DELAY_S)

    return results


def save_jsonl(records: Iterable[Dict[str, str]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: List[str]) -> int:
    out_path = "scraped_docs.jsonl" if len(argv) < 2 else argv[1]
    pages = crawl(START_URL)
    save_jsonl(pages, out_path)
    print(f"Saved {len(pages)} pages to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


