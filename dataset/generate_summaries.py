"""
Step 2 — Bootstrap summary labels using facebook/bart-large-cnn.
Reads:   dataset/raw_articles.csv
Outputs: dataset/training_data.csv  (columns: url, section, text, summary)

Each article is:
  1. Auto-classified into a section (Crime, Tech, Health, etc.)
  2. Summarised using a section-specific prompt prepended to the input
     so the fine-tuned model learns the correct structure per section type.

Already-processed rows are skipped — safe to re-run after adding new articles.
"""

import os
import sys

import pandas as pd
import torch
from tqdm import tqdm
from transformers import BartForConditionalGeneration, BartTokenizer

# Add parent dir so section_prompts.py is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from section_prompts import classify_section, build_input

RAW_CSV      = os.path.join(os.path.dirname(__file__), "raw_articles.csv")
TRAINING_CSV = os.path.join(os.path.dirname(__file__), "training_data.csv")
MODEL_NAME   = "facebook/bart-large-cnn"
MAX_INPUT    = 1024
MAX_SUMMARY  = 110  # headroom so generation finishes its sentence instead of hard-cutting at ~60 words
MIN_SUMMARY  = 50
BATCH_SIZE_CPU = 4
BATCH_SIZE_GPU = 16


def load_model():
    """Load BASE bart-large-cnn (the 'teacher' that writes the training labels).
    Uses fp16 on GPU for ~2x faster generation with negligible quality loss."""
    print(f"Loading {MODEL_NAME} ...")
    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = BartForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model = model.to(device).eval()
    print(f"  Running on {device.upper()} ({'fp16' if device == 'cuda' else 'fp32'})")
    return tokenizer, model, device


def generate_batch(texts: list[str], tokenizer, model, device) -> list[str]:
    """Summarise a batch of prompt-prefixed inputs with beam search."""
    inputs = tokenizer(
        texts,
        max_length=MAX_INPUT,
        truncation=True,
        padding=True,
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
    return tokenizer.batch_decode(ids, skip_special_tokens=True)


def main():
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(f"Run scraper first — {RAW_CSV} not found.")

    raw = pd.read_csv(RAW_CSV).dropna(subset=["text", "title"])

    # Skip already-labelled articles
    already_done: set[str] = set()
    if os.path.exists(TRAINING_CSV):
        done_df = pd.read_csv(TRAINING_CSV)
        if "url" in done_df.columns:
            already_done = set(done_df["url"].tolist())
        print(f"Skipping {len(already_done)} already-labelled articles.")

    pending = raw[~raw["url"].isin(already_done)].reset_index(drop=True)
    if pending.empty:
        print("Nothing new to label.")
        return

    # Classify every article into a section before loading the model
    print("Classifying sections ...")
    pending["section"] = pending.apply(
        lambda r: classify_section(str(r["title"]), str(r["text"])), axis=1
    )
    section_counts = pending["section"].value_counts()
    print("  Section distribution:")
    for section, count in section_counts.items():
        print(f"    {section:<18} {count}")

    tokenizer, model, device = load_model()
    batch_size = BATCH_SIZE_GPU if device == "cuda" else BATCH_SIZE_CPU
    print(f"  Batch size: {batch_size}")

    results = []
    for i in tqdm(range(0, len(pending), batch_size), desc="Generating summaries"):
        batch = pending.iloc[i : i + batch_size]

        # Build section-aware inputs — same format used at inference time
        inputs_text = [
            build_input(str(r["title"]), str(r["text"]), str(r["section"]))
            for _, r in batch.iterrows()
        ]

        summaries = generate_batch(inputs_text, tokenizer, model, device)

        # Reuse the inputs already built above — build_input is deterministic,
        # so storing inputs_text avoids recomputing it per row.
        for row, inp_text, summary in zip(batch.itertuples(), inputs_text, summaries):
            results.append({
                "url":     row.url,
                "section": row.section,
                "text":    inp_text,
                "summary": summary,
            })

    new_df = pd.DataFrame(results)

    # Merge with existing training data if present
    if os.path.exists(TRAINING_CSV):
        existing = pd.read_csv(TRAINING_CSV)
        new_df = pd.concat([existing, new_df], ignore_index=True)

    new_df.to_csv(TRAINING_CSV, index=False)
    print(
        f"\nLabelled {len(results)} new articles. "
        f"Total training pairs: {len(new_df)} -> {TRAINING_CSV}"
    )


if __name__ == "__main__":
    main()
