"""
Head-to-head comparison:
  sshleifer/distilbart-cnn-12-6   (AusFlash current)
  training/bart-news-finetuned    (your fine-tuned model)

Metrics: ROUGE-1/2/L, inference speed, word count, sample outputs.
Post-processing mirrors AusFlash pipeline.py exactly:
  - Sentence that echoes the title (>55% word overlap) is skipped
  - Trailing stray spaces/periods stripped from lead
"""

import re
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import torch
from transformers import BartForConditionalGeneration, BartTokenizer, pipeline as hf_pipeline
import evaluate

FINETUNED_PATH = "training/bart-news-finetuned"
DISTILBART_ID  = "sshleifer/distilbart-cnn-12-6"
DATA_CSV       = "dataset/raw_articles.csv"
N_ARTICLES     = 10   # run on first 10 for speed; increase if you want more

# ── Post-processing (mirrors pipeline.py) ─────────────────
# Applied to both models so the comparison reflects what users actually see.

def _word_overlap(sentence, title):
    """Fraction of sentence words that appear in the title."""
    s_words = set(sentence.lower().split())
    t_words = set(title.lower().split())
    if not s_words:
        return 0.0
    return len(s_words & t_words) / len(s_words)

def _clean(s):
    """Strip trailing stray spaces and periods left by BART."""
    return s.strip().rstrip(' .')

def postprocess(raw_summary, title):
    """
    Split BART output into lead + body.
    If the lead echoes the title (>55% word overlap), skip it and
    promote the next sentence — matching AusFlash pipeline.py logic.
    """
    parts = [_clean(s) for s in re.split(r'(?<=[.!?])\s+', raw_summary)
             if len(s.strip()) > 5]
    if not parts:
        return raw_summary

    lead = parts[0]
    rest = parts[1:]

    if _word_overlap(lead, title) > 0.55:
        if rest:
            lead = rest[0]   # promote next sentence
            rest = rest[1:]
        else:
            # Entire summary echoes the title — return as body with title as lead
            return f'{title}\n{_clean(raw_summary)}'

    body = ' '.join(rest)
    return f'{lead}\n{body}' if body else lead

# ── Load data ─────────────────────────────────────────────
df = pd.read_csv(DATA_CSV).dropna(subset=["text", "title"]).head(N_ARTICLES).reset_index(drop=True)
print(f"Evaluating on {len(df)} articles\n{'='*60}")

rouge = evaluate.load("rouge")
device = "cuda" if torch.cuda.is_available() else "cpu"
device_id = 0 if device == "cuda" else -1

results = {}

# ═══════════════════════════════════════════════════════════
# MODEL A — sshleifer/distilbart-cnn-12-6
# ═══════════════════════════════════════════════════════════
print(f"\n[1/2] Loading DistilBART ({DISTILBART_ID}) ...")
distil_pipe = hf_pipeline(
    "summarization",
    model=DISTILBART_ID,
    device=device_id,
)
print("      Loaded. Running inference ...")

distil_summaries = []
distil_times = []
for _, row in df.iterrows():
    # AusFlash feeds title + description, but we use full text here for fair comparison
    inp = f"{row['title']}. {row['text']}"
    t0 = time.time()
    out = distil_pipe(inp, max_length=90, min_length=50, do_sample=False, truncation=True)
    distil_times.append(time.time() - t0)
    # Apply same post-processing as production pipeline
    distil_summaries.append(postprocess(out[0]["summary_text"].strip(), row["title"]))

distil_scores = rouge.compute(
    predictions=distil_summaries,
    references=df["title"].tolist(),   # use title as lightweight reference
    use_stemmer=True,
)
results["DistilBART (current)"] = {
    "model_id":    DISTILBART_ID,
    "size_mb":     306,
    "rouge1":      round(distil_scores["rouge1"], 4),
    "rouge2":      round(distil_scores["rouge2"], 4),
    "rougeL":      round(distil_scores["rougeL"], 4),
    "avg_seconds": round(sum(distil_times) / len(distil_times), 2),
    "avg_words":   round(sum(len(s.split()) for s in distil_summaries) / len(distil_summaries), 1),
    "summaries":   distil_summaries,
}
print(f"      Done. Avg {results['DistilBART (current)']['avg_seconds']}s/article")

# Free memory before loading next model
del distil_pipe
if device == "cuda":
    torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════════════
# MODEL B — your fine-tuned bart-news-finetuned
# ═══════════════════════════════════════════════════════════
print(f"\n[2/2] Loading Fine-tuned BART ({FINETUNED_PATH}) ...")
ft_tokenizer = BartTokenizer.from_pretrained(FINETUNED_PATH)
ft_model     = BartForConditionalGeneration.from_pretrained(FINETUNED_PATH).to(device).eval()
print("      Loaded. Running inference ...")

ft_summaries = []
ft_times = []
for _, row in df.iterrows():
    inp = f"{row['title']}. {row['text']}"
    inputs = ft_tokenizer(inp, max_length=512, truncation=True, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        ids = ft_model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=80, min_new_tokens=50,
            num_beams=4, length_penalty=2.0, early_stopping=True,
        )
    ft_times.append(time.time() - t0)
    raw = ft_tokenizer.decode(ids[0], skip_special_tokens=True).strip()
    ft_summaries.append(postprocess(raw, row["title"]))

ft_scores = rouge.compute(
    predictions=ft_summaries,
    references=df["title"].tolist(),
    use_stemmer=True,
)
results["Fine-tuned BART (yours)"] = {
    "model_id":    FINETUNED_PATH,
    "size_mb":     1625,
    "rouge1":      round(ft_scores["rouge1"], 4),
    "rouge2":      round(ft_scores["rouge2"], 4),
    "rougeL":      round(ft_scores["rougeL"], 4),
    "avg_seconds": round(sum(ft_times) / len(ft_times), 2),
    "avg_words":   round(sum(len(s.split()) for s in ft_summaries) / len(ft_summaries), 1),
    "summaries":   ft_summaries,
}
print(f"      Done. Avg {results['Fine-tuned BART (yours)']['avg_seconds']}s/article")

# ═══════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("COMPARISON RESULTS")
print(f"{'='*60}")

header = f"{'Metric':<22} {'DistilBART':>18} {'Fine-tuned BART':>18}"
print(header)
print("-" * 60)

metrics = [
    ("Model size (MB)",  "size_mb",     ""),
    ("ROUGE-1",          "rouge1",      ""),
    ("ROUGE-2",          "rouge2",      ""),
    ("ROUGE-L",          "rougeL",      ""),
    ("Avg speed (s/art)","avg_seconds", "lower=better"),
    ("Avg summary words","avg_words",   "target: 60"),
]
for label, key, note in metrics:
    a = results["DistilBART (current)"][key]
    b = results["Fine-tuned BART (yours)"][key]
    if key in ("rouge1", "rouge2", "rougeL", "avg_words"):
        winner_a = " [WIN]" if a > b else ""
        winner_b = " [WIN]" if b > a else ""
    elif key == "avg_seconds":
        winner_a = " [WIN]" if a < b else ""
        winner_b = " [WIN]" if b < a else ""
    else:
        winner_a = winner_b = ""
    print(f"  {label:<22} {str(a)+winner_a:<22} {str(b)+winner_b:<22} {note}")

print(f"\n{'='*60}")
print("SAMPLE SUMMARIES (first 3 articles)")
print(f"{'='*60}")
for i in range(min(3, len(df))):
    title = df["title"].iloc[i]
    d_sum = results["DistilBART (current)"]["summaries"][i]
    f_sum = results["Fine-tuned BART (yours)"]["summaries"][i]
    print(f"\nArticle {i+1}: {title[:80]}")
    print(f"\n  DistilBART   ({len(d_sum.split())} words):")
    print(f"  {d_sum}")
    print(f"\n  Fine-tuned   ({len(f_sum.split())} words):")
    print(f"  {f_sum}")
    print()
