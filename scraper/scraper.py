"""
Step 1 — Scrape news articles from RSS feeds.
Outputs: dataset/raw_articles.csv  (columns: url, title, text, source, date)
Run:     python scraper/scraper.py
"""

import hashlib
import os
import time
from datetime import datetime

import feedparser
import pandas as pd
from newspaper import Article
from tqdm import tqdm

# RSS feeds grouped by the topic each source is best known for.
# This gives the scraper natural variety across all section types
# (Crime, Tech, Business, Sport, Science, Entertainment, Health, Politics, World)
# so generate_summaries.py has enough examples per section to train on.
RSS_FEEDS = {
    # ── General / World news (also covers Crime, Politics, World sections) ──
    "ABC Australia":        "https://www.abc.net.au/news/feed/51120/rss.xml",
    "The Guardian AU":      "https://www.theguardian.com/australia-news/rss",
    "Al Jazeera":           "https://www.aljazeera.com/xml/rss/all.xml",
    "BBC World":            "http://feeds.bbci.co.uk/news/world/rss.xml",
    "SBS News":             "https://www.sbs.com.au/news/feed",
    "Crikey":               "https://www.crikey.com.au/feed/",
    "The Conversation AU":  "https://theconversation.com/au/articles.atom",

    # ── Politics ──
    "Guardian Politics":    "https://www.theguardian.com/australia-news/australian-politics/rss",

    # ── Business / Finance / Economy / Property ──
    "AFR":                  "https://www.afr.com/rss/feed.xml",
    "CNBC":                 "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch":          "https://feeds.content.dowjones.io/public/rss/mw_topstories",

    # ── Tech ──
    "TechCrunch":           "https://techcrunch.com/feed/",
    "The Verge":            "https://www.theverge.com/rss/index.xml",
    "Ars Technica":         "https://feeds.arstechnica.com/arstechnica/index",
    "Wired":                "https://www.wired.com/feed/rss",
    "ZDNet":                "https://www.zdnet.com/news/rss.xml",

    # ── Sport ──
    "BBC Sport":            "http://feeds.bbci.co.uk/sport/rss.xml?edition=uk",
    "ESPN":                 "https://www.espn.com/espn/rss/news",

    # ── Science / Environment ──
    "New Scientist":        "https://www.newscientist.com/feed/home/",
    "ScienceDaily":         "https://www.sciencedaily.com/rss/all.xml",

    # ── Entertainment / Arts ──
    "Variety":              "https://variety.com/feed/",
    "Rolling Stone":        "https://www.rollingstone.com/feed/",
    "Hollywood Reporter":   "https://www.hollywoodreporter.com/feed/",

    # ── Health ──
    "ABC Health":           "https://www.abc.net.au/news/feed/51892/rss.xml",
}

# Maximum articles pulled per feed each run — keeps the scrape balanced
# so high-volume feeds (e.g. Wired: ~50) don't drown out smaller ones (e.g. Variety: ~10)
MAX_PER_FEED = 25

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "dataset", "raw_articles.csv")
MIN_WORDS  = 150   # skip very short articles


def url_hash(url: str) -> str:
    """Stable ID per URL — used to skip articles we've already scraped."""
    return hashlib.md5(url.encode()).hexdigest()


def fetch_article_text(url: str) -> str | None:
    """Download + extract full article body; None on any failure (paywalls,
    timeouts, JS-only pages) so the caller just skips the article."""
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text.strip() or None
    except Exception:
        return None


def load_existing_hashes(path: str) -> set:
    """URL hashes already in the CSV — makes re-runs incremental, not duplicating."""
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path, usecols=["url_hash"])
    return set(df["url_hash"].tolist())


def scrape() -> None:
    """Pull up to MAX_PER_FEED new articles per feed and append to the CSV."""
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    seen = load_existing_hashes(OUTPUT_CSV)
    rows = []

    for source, feed_url in RSS_FEEDS.items():
        print(f"\n[{source}] Parsing feed ...")
        feed = feedparser.parse(feed_url)
        entries = feed.entries[:MAX_PER_FEED]  # cap per feed to keep sources balanced
        for entry in tqdm(entries, desc=source, leave=False):
            url  = entry.get("link", "")
            h    = url_hash(url)
            if not url or h in seen:
                continue

            text = fetch_article_text(url)
            if not text or len(text.split()) < MIN_WORDS:
                continue

            title = entry.get("title", "")
            date  = entry.get("published", datetime.utcnow().isoformat())
            rows.append({"url": url, "url_hash": h, "title": title,
                         "text": text, "source": source, "date": date})
            seen.add(h)
            time.sleep(0.3)  # be polite

    if not rows:
        print("No new articles found.")
        return

    new_df = pd.DataFrame(rows)
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(rows)} new articles. Total: {len(combined)} rows -> {OUTPUT_CSV}")


if __name__ == "__main__":
    scrape()
