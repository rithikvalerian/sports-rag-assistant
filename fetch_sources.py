"""Download Wikipedia articles as plain text into ./data.
Part 1: a hand-picked list. Part 2: random samples from Wikipedia categories (scales the corpus up)."""
import os
import pathlib
import random
import re
import time
import requests

TITLES = [
    "Lionel Messi", "Novak Djokovic", "FC Barcelona", "La Masia", "Camp Nou",
    "Wimbledon Championships", "Grand Slam (tennis)", "Rafael Nadal", "Roger Federer",
    "Ballon d'Or", "UEFA Champions League",
    # players used in eval questions (the category sampling is random, so list them explicitly)
    "Johan Cruyff", "Steffi Graf", "Serena Williams", "Neymar", "Ronaldinho", "Carles Puyol",
]
# (category name, max articles to take). If a category prints 0 pages, check its exact name on Wikipedia.
CATEGORIES = [
    ("FC Barcelona players", 60),
    ("FC Barcelona managers", 15),
    ("Ballon d'Or winners", 30),
    ("Grand Slam (tennis) champions in men's singles", 40),
    ("Grand Slam (tennis) champions in women's singles", 30),
]
MIN_WORDS = 400  # skip stubs
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": f"rag-study-assistant/0.1 ({os.getenv('WIKI_CONTACT', 'learning project')})"}
OUT = pathlib.Path("data")
OUT.mkdir(exist_ok=True)


def get_json(params: dict, tries: int = 6):
    """GET the Wikipedia API and return parsed JSON. Retries on rate limits / empty or non-JSON replies."""
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(API, headers=HEADERS, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            wait = float(r.headers.get("Retry-After", 2 * attempt))
        except (requests.RequestException, ValueError):  # network hiccup or body was not JSON
            wait = 2 * attempt
        print(f"  ...retry {attempt}/{tries} in {wait:.0f}s")
        time.sleep(wait)
    return None


def category_titles(category: str, limit: int):
    data = get_json({
        "action": "query", "list": "categorymembers", "cmtitle": f"Category:{category}",
        "cmtype": "page", "cmlimit": 500, "format": "json"}) or {}
    members = [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
    random.Random(0).shuffle(members)  # fixed seed: same sample every run, not just names starting with A
    return members[:limit]


def save_article(title: str) -> str:
    path = OUT / (re.sub(r"[^\w\-().']", "_", title) + ".txt")
    if path.exists():
        return "exists"
    data = get_json({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": title, "format": "json", "redirects": 1})
    if data is None:
        return "FAILED after retries (re-run the script to try again)"
    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")
    if len(text.split()) < MIN_WORDS:
        return "skipped (too short or missing)"
    path.write_text(text, encoding="utf-8")
    return f"saved ({len(text.split())} words)"


titles = list(TITLES)
for cat, cap in CATEGORIES:
    found = category_titles(cat, cap)
    print(f"[{cat}] {len(found)} pages" + ("  <- check the category name" if not found else ""))
    titles += found

for t in dict.fromkeys(titles):  # de-duplicate, keep order
    print(t, "->", save_article(t))
    time.sleep(0.5)  # be polite to Wikipedia
print("files in data/:", len(list(OUT.glob('*.txt'))))