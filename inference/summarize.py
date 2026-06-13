"""
Step 4 — Run summaries using the fine-tuned model.

Modes:
  python inference/summarize.py                          # interactive prompt
  python inference/summarize.py --csv dataset/raw_articles.csv   # batch CSV
  python inference/summarize.py --live                   # scrape now + summarize
  python inference/summarize.py --text "paste text here" # single article

The model was fine-tuned with section-aware prompts, so each article is
auto-classified into a section (Crime, Tech, Health, etc.) and the matching
instruction is prepended — producing structured, section-specific summaries.

Output: output/summaries.jsonl  (appended on every batch/live run)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import torch
from transformers import BartForConditionalGeneration, BartTokenizer

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINETUNED_DIR  = os.path.join(BASE_DIR, "training", "bart-news-finetuned")
FALLBACK_MODEL = "facebook/bart-large-cnn"
OUTPUT_JSONL   = os.path.join(BASE_DIR, "output", "summaries.jsonl")
MAX_INPUT      = 512  # must match MAX_INPUT_LEN used in training/train.py
MAX_SUMMARY    = 110  # headroom so generation finishes its sentence instead of hard-cutting at ~60 words
MIN_SUMMARY    = 50

sys.path.insert(0, BASE_DIR)
from section_prompts import classify_section, build_input, get_prompt


def load_model():
    """Load the fine-tuned model; fall back to base BART if not trained yet."""
    model_path = FINETUNED_DIR if os.path.exists(FINETUNED_DIR) else FALLBACK_MODEL
    label = "fine-tuned" if model_path == FINETUNED_DIR else "base (not yet fine-tuned)"
    print(f"Loading model [{label}] …")
    tokenizer = BartTokenizer.from_pretrained(model_path)
    model     = BartForConditionalGeneration.from_pretrained(model_path)
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    model     = model.to(device).eval()
    print(f"  Running on {device.upper()}\n")
    return tokenizer, model, device


def strip_prompt_leak(summary: str, section: str) -> str:
    """
    Rare model glitch (~0.4% of outputs): the section instruction gets echoed
    into the generated summary. Strip the leaked prefix so it never reaches
    saved output.
    """
    s = summary.lstrip()
    if not s.startswith("Summarise as"):
        return summary
    expected = f"Summarise as {section} news: {get_prompt(section)}"
    if s.startswith(expected):
        return s[len(expected):].lstrip()
    # Echo may be paraphrased/truncated — drop the longest common prefix with
    # the expected prompt, then resume at the next sentence start.
    i = 0
    while i < min(len(s), len(expected)) and s[i] == expected[i]:
        i += 1
    rest = s[i:]
    dot = rest.find(". ")
    return rest[dot + 2:].lstrip() if dot != -1 else rest.lstrip()


def summarize_text(title: str, text: str, tokenizer, model, device,
                   section: str = "") -> tuple[str, str]:
    """
    Summarise one article.
    - Auto-classifies section if not supplied.
    - Prepends the section-specific prompt (same format used in training).
    Returns (summary, section).
    """
    if not section:
        section = classify_section(title, text)

    summary = _generate(build_input(title, text, section), tokenizer, model, device)
    summary = strip_prompt_leak(summary, section)

    # If the output was pure prompt echo (strip left nothing usable),
    # retry once with the generic default prompt instead of the section one.
    if len(summary.split()) < 10:
        summary = _generate(build_input(title, text, "General"), tokenizer, model, device)
        summary = strip_prompt_leak(summary, "General")

    return summary, section


def _generate(model_input: str, tokenizer, model, device) -> str:
    """Single-article beam-search generation (same settings as training labels)."""
    inputs = tokenizer(
        model_input,
        max_length=MAX_INPUT,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=MAX_SUMMARY,
            min_new_tokens=MIN_SUMMARY,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def make_record(url: str, title: str, source: str, section: str, summary: str) -> dict:
    """Build one output record — shared by every run mode."""
    return {
        "url":       url,
        "title":     title,
        "source":    source,
        "section":   section,
        "summary":   summary,
        "words":     len(summary.split()),
        "timestamp": datetime.utcnow().isoformat(),
    }


def append_jsonl(records: list[dict]) -> None:
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} records → {OUTPUT_JSONL}")


def run_interactive(tokenizer, model, device) -> None:
    """Paste articles in the terminal, get summaries back (default mode)."""
    print("=== Interactive summarizer (type 'quit' to exit) ===\n")
    while True:
        title = input("Article title (or press Enter to skip): ").strip()
        print("Paste article text (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            if line.strip().lower() == "quit":
                return
            lines.append(line)
        text = " ".join(lines).strip()
        if not text:
            continue
        summary, section = summarize_text(title, text, tokenizer, model, device)
        print(f"\nSection:  {section}")
        print(f"Summary ({len(summary.split())} words):\n{summary}\n{'-'*60}\n")


def run_csv(csv_path: str, tokenizer, model, device) -> None:
    """Batch-summarise every article in a CSV (expects a 'text' column)."""
    import pandas as pd          # lazy import — keeps interactive mode startup fast
    from tqdm import tqdm

    df = pd.read_csv(csv_path).dropna(subset=["text"])
    print(f"Summarising {len(df)} articles from {csv_path} …")
    records = []
    for row in tqdm(df.itertuples(), total=len(df)):
        title = getattr(row, "title", "") or ""
        pre_section = getattr(row, "section", "") or ""
        summary, section = summarize_text(title, row.text, tokenizer, model, device,
                                          section=pre_section)
        records.append(make_record(
            getattr(row, "url", ""), title, getattr(row, "source", ""), section, summary
        ))
    append_jsonl(records)


def run_live(tokenizer, model, device) -> None:
    """Scrape the RSS feeds right now and summarise what comes back."""
    sys.path.insert(0, os.path.join(BASE_DIR, "scraper"))
    from scraper import RSS_FEEDS, fetch_article_text, url_hash

    import feedparser
    from tqdm import tqdm

    print("Scraping live feeds …")
    records = []
    for source, feed_url in RSS_FEEDS.items():
        feed = feedparser.parse(feed_url)
        for entry in tqdm(feed.entries[:10], desc=source, leave=False):
            url   = entry.get("link", "")
            title = entry.get("title", "")
            if not url:
                continue
            text = fetch_article_text(url)
            if not text or len(text.split()) < 100:
                continue
            summary, section = summarize_text(title, text, tokenizer, model, device)
            records.append(make_record(url, title, source, section, summary))
            time.sleep(0.3)

    append_jsonl(records)


def run_single_text(text: str, tokenizer, model, device) -> None:
    """Summarise one article passed via --text on the command line."""
    title = input("Article title (or press Enter to skip): ").strip()
    summary, section = summarize_text(title, text, tokenizer, model, device)
    print(f"\nSection:  {section}")
    print(f"Summary ({len(summary.split())} words):\n{summary}")
    append_jsonl([make_record("", title, "manual", section, summary)])


def main():
    parser = argparse.ArgumentParser(description="BART News Summarizer — inference")
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--csv",  metavar="PATH", help="Batch summarise a CSV of articles")
    group.add_argument("--live", action="store_true", help="Scrape feeds now and summarise")
    group.add_argument("--text", metavar="TEXT", help="Summarise a single text string")
    args = parser.parse_args()

    tokenizer, model, device = load_model()

    if args.csv:
        run_csv(args.csv, tokenizer, model, device)
    elif args.live:
        run_live(tokenizer, model, device)
    elif args.text:
        run_single_text(args.text, tokenizer, model, device)
    else:
        run_interactive(tokenizer, model, device)


if __name__ == "__main__":
    main()
