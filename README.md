# BART News Summarizer

A custom fine-tuned news summarization model that turns full news articles into
**~60-word, Inshorts-style summaries** — with **section-aware output**: a Crime
story leads with who was charged, a Business story leads with the key number, a
Sport story leads with the result.

Built on [`facebook/bart-large-cnn`](https://huggingface.co/facebook/bart-large-cnn),
fine-tuned on articles scraped from 25 RSS feeds and labelled via
knowledge-distillation bootstrapping.

---

## How it works

```
 1. SCRAPE                2. LABEL                    3. TRAIN              4. SUMMARIZE
┌──────────────┐   ┌──────────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│ 25 RSS feeds │   │ classify section     │   │ fine-tune        │   │ run fine-tuned   │
│ + newspaper3k│ → │ + prepend section    │ → │ bart-large-cnn   │ → │ model on any     │
│ full text    │   │   prompt             │   │ on (input,label) │   │ article          │
│              │   │ + base BART writes   │   │ pairs            │   │                  │
│ raw_articles │   │   the target label   │   │ bart-news-       │   │ summaries.jsonl  │
│ .csv         │   │ training_data.csv    │   │ finetuned/       │   │                  │
└──────────────┘   └──────────────────────┘   └──────────────────┘   └──────────────────┘
```

The key idea: every input — in training **and** at inference — is prefixed with a
section-specific instruction:

```
Summarise as Tech news: Start with the company or product name. Include what was
launched, announced, or discovered, key specs or numbers that matter, ...

Article: {title}. {full article text}
```

BART is not instruction-tuned, so these prompts only work because the model was
**fine-tuned on them** — the instruction-following is baked into the weights.
Keeping the input format identical between training and inference is what makes
the output consistent. That shared format lives in one file: `section_prompts.py`.

---

## Project structure

```
Models/
├── main.py                      # ← run the whole pipeline with one command
├── section_prompts.py           # single source of truth: 20 section prompts,
│                                #   keyword classifier, build_input() format
├── compare_models.py            # benchmark vs sshleifer/distilbart-cnn-12-6
├── requirements.txt
│
├── scraper/
│   └── scraper.py               # step 1 — RSS scrape -> dataset/raw_articles.csv
├── dataset/
│   ├── generate_summaries.py    # step 2 — classify + bootstrap labels
│   ├── raw_articles.csv         #   (generated) scraped articles
│   ├── training_data.csv        #   (generated) prompt-prefixed training pairs
│   └── training_format_guide.md # reference: gold-standard examples per section
├── training/
│   ├── train.py                 # step 3 — fine-tune BART
│   └── bart-news-finetuned/     #   (generated) the fine-tuned model (~1.6 GB)
├── inference/
│   └── summarize.py             # step 4 — summarize with the fine-tuned model
└── output/
    └── summaries.jsonl          #   (generated) inference results
```

---

## Setup

Python 3.10+ (developed on 3.13). A CUDA GPU is strongly recommended for
training (8 GB VRAM is enough); inference also works on CPU.

```powershell
pip install -r requirements.txt
```

**For GPU acceleration** (check your driver's max CUDA version with `nvidia-smi`,
then pick a matching index — e.g. driver CUDA 12.7 supports cu126):

```powershell
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# verify
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Usage

### Run everything at once

```powershell
python main.py                  # scrape -> label -> train -> summarize
python main.py scrape label     # only the named steps
python main.py --skip train     # everything except training
python main.py --relabel        # wipe training_data.csv first, forcing a full
                                # relabel (REQUIRED after editing section_prompts.py)
```

### Or run steps individually

```powershell
python scraper/scraper.py                              # 1. scrape (incremental, dedupes by URL)
python dataset/generate_summaries.py                   # 2. label  (skips already-labelled URLs)
python training/train.py                               # 3. train  (~10 min on RTX 4060 / 700 articles)
python inference/summarize.py --csv dataset/raw_articles.csv   # 4. batch summarize
```

### Inference modes

```powershell
python inference/summarize.py                  # interactive: paste an article in the terminal
python inference/summarize.py --csv FILE.csv   # batch a CSV (needs a 'text' column)
python inference/summarize.py --live           # scrape the feeds right now + summarize
python inference/summarize.py --text "..."     # one article from the command line
```

Every mode auto-classifies the article's section, prepends the matching prompt,
and appends results to `output/summaries.jsonl`.

---

## The 20 sections

Crime, Tech, Politics, Business, Science, Sport, Entertainment, Lifestyle,
World, Health, Education, Property, Environment, Defence, Travel, Immigration,
Law, Economy, Arts, Personal Finance.

Articles are classified by keyword scoring (`classify_section()` in
`section_prompts.py`) with a priority order for tie-breaks. Each section has its
own summary structure — e.g.:

| Section | Summary leads with | Then covers |
|---|---|---|
| Crime | who was charged/convicted | harm, location, legal status, what's next |
| Tech | company or product name | what launched, key specs, who's affected, why it matters |
| Business | the single most important number | company/market, cause, consequence |
| Sport | the result | teams/athletes, key stat, what it means for standings |

**If you edit prompts or keywords**, the training data must be regenerated —
labels carry the old prompts baked in. That's what `python main.py --relabel` is for.

---

## Results

Trained on ~700 bootstrap-labelled articles (RTX 4060 Laptop, fp16, ~10 min):

| Metric | Value |
|---|---|
| ROUGE-1 / ROUGE-2 / ROUGE-L (val) | 0.61 / 0.50 / 0.56 |
| Average summary length | ~57 words (79% within 45–70) |
| Mid-sentence truncation | ~3% (was 31% before the `MAX_SUMMARY=110` fix) |
| Prompt leakage reaching output | 0% (stripped + retried by inference guard) |

ROUGE is measured against the bootstrap labels (base BART's output), so it
measures consistency with the teacher, not absolute human-judged quality. The
fine-tuned model's practical wins over base/distil BART: consistent ~60-word
length, section-appropriate structure, complete sentences.

---

## Using the model in another project

Three things must travel together:

1. **The model folder** — `training/bart-news-finetuned/` (~1.6 GB)
2. **`section_prompts.py`** — the model only behaves when inputs use
   `build_input()`'s exact format; raw text in = degraded output
3. **The inference logic** — `summarize_text()`, `_generate()`, and
   `strip_prompt_leak()` from `inference/summarize.py`

```python
from transformers import BartForConditionalGeneration, BartTokenizer
from section_prompts import classify_section, build_input

tokenizer = BartTokenizer.from_pretrained("path/to/bart-news-finetuned")
model = BartForConditionalGeneration.from_pretrained("path/to/bart-news-finetuned")

section = classify_section(title, article_text)
inputs = tokenizer(build_input(title, article_text, section),
                   max_length=512, truncation=True, return_tensors="pt")
ids = model.generate(**inputs, max_new_tokens=110, min_new_tokens=50,
                     num_beams=4, length_penalty=2.0, early_stopping=True)
summary = tokenizer.decode(ids[0], skip_special_tokens=True)
```

### Production notes

- **Summarize at ingestion, not per request** — run the model in a background
  worker when articles arrive and store results; serve only stored text to users.
- **CPU is fine for that architecture** (~5–10 s/article); GPU only needed at
  high volume.
- **Always attribute + link the source article.** Content rights are the main
  legal exposure for any Inshorts-style app, not the model (bart-large-cnn is MIT).
- Version model folders (`bart-news-v1`, `v2`, …) instead of overwriting, and
  pin `transformers`/`torch` versions.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `UnicodeEncodeError: 'charmap' codec ...` on Windows | A print statement contains a non-cp1252 char (→ … ' "). Replace with ASCII. Data files are unaffected — they're written UTF-8. |
| CUDA OOM during training | In `training/train.py` set `BATCH_SIZE = 1`, `GRAD_ACCUM = 8`. |
| `torch.cuda.is_available()` is False | You have the CPU-only PyTorch build — reinstall from a CUDA index (see Setup). |
| Label step says "Nothing new to label" after editing prompts | Expected — it skips known URLs. Use `python main.py --relabel`. |
| A feed returns 0 articles | The feed is likely dead — test it and swap the URL in `scraper/scraper.py` `RSS_FEEDS`. |

---

## Retraining cadence

```powershell
python main.py            # scrape new articles, label only the new ones, retrain, re-summarize
```

Training always starts fresh from base `facebook/bart-large-cnn` on the full
current dataset, evaluates each epoch, keeps the best checkpoint (ROUGE-L), and
early-stops if validation stops improving. Spot-check ~20 summaries against the
previous model before deploying a new checkpoint.
