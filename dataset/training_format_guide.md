# Training Data Format Guide — AusFlash Section-Aware Summaries

This guide defines the **input → output format** your model trains on, plus
gold-standard example pairs for each section. You can use these examples two ways:

1. **As a reference** — to manually review/correct auto-generated labels in `training_data.csv`
2. **As seed data** — hand-write 3-5 of these per section and mix them into your
   training set (a small batch of high-quality human examples alongside your
   auto-bootstrapped labels measurably improves consistency — this is called
   "seed-and-bootstrap" or "few-shot grounding")

---

## 1. INPUT FORMAT (what goes into the model)

Every training example's `text` column must follow this exact structure
(built automatically by `section_prompts.build_input()`):

```
Summarise as {Section} news: {section instruction}

Article: {title}. {article body text}
```

**Example (Tech):**
```
Summarise as Tech news: Start with the company or product name. Include what was
launched, announced, or discovered, key specs or numbers that matter, who is
affected, and why it changes the industry or everyday users.

Article: OpenAI launches GPT-5 with major reasoning upgrades. OpenAI has unveiled
its latest large language model, GPT-5, claiming a 40% improvement in complex
reasoning tasks over its predecessor...
```

> Keep this format **identical** between training and inference — that consistency
> is what teaches the model to associate the instruction with the output style.

---

## 2. OUTPUT FORMAT (what the summary should look like)

**General rules for every section:**
- 50–62 words (target: 60)
- 2–3 complete sentences, no fragments, no trailing ellipses
- No headline echoing — first sentence must add NEW information, not restate the title
- No bullet points, bold text, or labels — plain prose only
- Active voice preferred ("Police charged the man" not "The man was charged by police")

**Section-specific structure** (each summary should hit these beats, in order):

| Section | Sentence 1 | Sentence 2 | Sentence 3 |
|---------|-----------|-----------|-----------|
| **Crime** | Who + what crime + status (charged/convicted/sentenced) | Scale of harm, location, court details | What happens next (trial date, sentencing, appeal) |
| **Tech** | Company/product + what was launched/found | Key specs, numbers, who's affected | Why it matters to the industry or users |
| **Politics** | The decision/vote/event + who made it | Where/when + stated reason | Expected impact on policy or people |
| **Business** | The single most important number/decision | Which company/market + cause | Consequence for investors/workers/consumers |
| **Sport** | The result/event | Teams/athletes + key stat or moment | What it means for standings/next match |
| **Science** | The discovery/finding | Who made it, how, scale | Why it matters for humanity/health/planet |
| **Health** | The health issue/finding/policy | Who's affected, at what scale | Practical implication or recommended action |
| **World** | Country/region + core event | Who's involved, what triggered it | Broader impact on the region or people |

---

## 3. GOLD-STANDARD EXAMPLES (one per major section)

Use these as templates — write 3-5 similar ones per section using REAL articles
from your `raw_articles.csv`, then add them to `training_data.csv` manually.

### Crime
> **Article:** [Man charged over Bondi Beach assault that left victim hospitalised]
>
> **Gold summary (58 words):**
> "A 34-year-old man has been charged with assault occasioning grievous bodily
> harm following an attack on Bondi Beach on Saturday night. The victim, a
> 28-year-old tourist, was treated for serious facial injuries at St Vincent's
> Hospital and remains in a stable condition. The accused was refused bail and
> will face Waverley Local Court on Thursday."

### Tech
> **Article:** [Canva unveils AI-powered design assistant for small businesses]
>
> **Gold summary (56 words):**
> "Canva has launched Magic Studio, an AI design assistant aimed at small
> businesses without in-house designers. The tool can generate logos, social
> posts and marketing materials from simple text prompts, and will roll out to
> all paid users by August. The Sydney-based company says it could save small
> operators up to 10 hours a week on design tasks."

### Politics
> **Article:** [Albanese announces $2bn housing fund ahead of state visit]
>
> **Gold summary (54 words):**
> "Prime Minister Anthony Albanese has announced a $2 billion fund to build
> social and affordable housing across regional Australia. The package, unveiled
> in Adelaide on Monday, will prioritise areas facing the most severe rental
> shortages. The government says construction on the first projects could begin
> within six months, pending state government agreements."

### Business
> **Article:** [Qantas posts record $1.5bn profit as airfares remain high]
>
> **Gold summary (52 words):**
> "Qantas has reported a record annual profit of $1.5 billion, driven by
> persistently high airfares and strong international travel demand. The result
> comes despite ongoing criticism over cancelled flights and customer service
> complaints. Shareholders will receive a dividend for the first time since the
> pandemic, with payments starting in October."

### Sport
> **Article:** [Matildas thrash Argentina 4-0 in Olympic warm-up match]
>
> **Gold summary (50 words):**
> "The Matildas defeated Argentina 4-0 in an Olympic warm-up match in Brisbane on
> Saturday night. Sam Kerr scored twice on her return from injury, while
> debutant Mary Fowler added a goal of her own. Coach Tony Gustavsson said the
> performance gives the squad real confidence ahead of the Paris Games next
> month."

### Science
> **Article:** [CSIRO researchers discover new coral species in Great Barrier Reef]
>
> **Gold summary (53 words):**
> "CSIRO scientists have discovered a previously unknown coral species while
> surveying the northern Great Barrier Reef. The species, found at depths of
> over 40 metres, appears more resistant to warming waters than shallow-reef
> corals. Researchers say the find could help guide future reef restoration
> efforts as ocean temperatures continue to rise."

### Health
> **Article:** [New study links ultra-processed food to early dementia risk]
>
> **Gold summary (55 words):**
> "A new Australian-led study has found that diets high in ultra-processed foods
> may increase the risk of early-onset dementia by up to 25 percent. Researchers
> tracked over 30,000 adults aged 45-60 over a decade. Health authorities are
> now urging clearer food labelling so shoppers can identify processed products
> more easily."

### World
> **Article:** [Ceasefire talks resume in Gaza as humanitarian crisis deepens]
>
> **Gold summary (51 words):**
> "Ceasefire negotiations between Israel and Hamas have resumed in Cairo, mediated
> by Egyptian and Qatari officials. The talks come as aid agencies warn that
> nearly a million people in Gaza face severe food shortages. Negotiators say a
> deal on a temporary truce and hostage exchange could be reached within days."

---

## 4. HOW TO ADD THESE TO YOUR TRAINING DATA

```python
import pandas as pd
import sys
sys.path.insert(0, '.')
from section_prompts import build_input

# Hand-written gold examples
gold_examples = [
    {
        "url": "manual-gold-crime-1",
        "section": "Crime",
        "title": "Man charged over Bondi Beach assault that left victim hospitalised",
        "body": "A 34-year-old man has been arrested and charged...",  # full article text
        "summary": "A 34-year-old man has been charged with assault occasioning "
                   "grievous bodily harm following an attack on Bondi Beach on "
                   "Saturday night. The victim, a 28-year-old tourist, was treated "
                   "for serious facial injuries at St Vincent's Hospital and remains "
                   "in a stable condition. The accused was refused bail and will "
                   "face Waverley Local Court on Thursday.",
    },
    # ... add 3-5 per section
]

rows = []
for ex in gold_examples:
    rows.append({
        "url": ex["url"],
        "section": ex["section"],
        "text": build_input(ex["title"], ex["body"], ex["section"]),
        "summary": ex["summary"],
    })

gold_df = pd.DataFrame(rows)
existing = pd.read_csv("dataset/training_data.csv")
combined = pd.concat([existing, gold_df], ignore_index=True)
combined.to_csv("dataset/training_data.csv", index=False)
print(f"Added {len(rows)} gold examples. Total: {len(combined)}")
```

> **Note:** you'll need the FULL article body text (not just the summary) for the
> `build_input()` call to work — pull matching rows from `raw_articles.csv` by URL,
> or write your own short article bodies for these examples.
