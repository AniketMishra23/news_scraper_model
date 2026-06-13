"""
Step 3 — Fine-tune facebook/bart-large-cnn on the bootstrapped dataset.
Reads:   dataset/training_data.csv
Outputs: training/bart-news-finetuned/  (HuggingFace model directory)
Run:     python training/train.py

Settings are tuned for RTX 4060 Laptop GPU (8 GB VRAM).
If you hit OOM: set BATCH_SIZE=1 and GRAD_ACCUM=8.
"""

import os
import sys

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINING_CSV = os.path.join(BASE_DIR, "dataset", "training_data.csv")
OUTPUT_DIR   = os.path.join(BASE_DIR, "training", "bart-news-finetuned")
LOG_DIR      = os.path.join(BASE_DIR, "training", "logs")

# ── Hyperparameters ──────────────────────────────────────────────────────────
MODEL_NAME   = "facebook/bart-large-cnn"
NUM_EPOCHS   = 3      # upper bound — early stopping + best-checkpoint pick the real one
BATCH_SIZE   = 2      # safe for 8 GB VRAM; drop to 1 if OOM
GRAD_ACCUM   = 4      # effective batch = BATCH_SIZE * GRAD_ACCUM = 8
LEARNING_RATE = 2e-5  # standard fine-tuning LR for BART-large
WEIGHT_DECAY  = 0.01
WARMUP_STEPS  = 50    # ramp LR up gently so early noisy gradients don't destabilise
MAX_INPUT_LEN = 512   # BART supports 1024 but 512 saves VRAM
MAX_TARGET_LEN = 80   # ~60 words
VAL_SPLIT     = 0.1   # 10% held out for validation


def load_data():
    """Load training pairs (prompt-prefixed article -> summary) from CSV."""
    if not os.path.exists(TRAINING_CSV):
        sys.exit(f"ERROR: {TRAINING_CSV} not found. Run dataset/generate_summaries.py first.")

    df = pd.read_csv(TRAINING_CSV).dropna(subset=["text", "summary"])
    df = df[df["text"].str.split().str.len() >= 50]   # drop near-empty rows
    print(f"Loaded {len(df)} training pairs.")
    return df


def tokenize(batch, tokenizer):
    """Tokenize inputs and target summaries; padding is left to the collator."""
    model_inputs = tokenizer(
        batch["text"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=batch["summary"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def compute_metrics(eval_pred, tokenizer, rouge):
    """ROUGE-1/2/L vs reference labels, plus average summary word count."""
    predictions, labels = eval_pred
    decoded_preds  = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels         = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels,
                           use_stemmer=True)
    word_counts = [len(p.split()) for p in decoded_preds]
    result["avg_summary_words"] = round(float(np.mean(word_counts)), 1)
    return {k: round(v, 4) for k, v in result.items()}


def train():
    """Fine-tune from the BASE model (not the previous checkpoint) — every run
    is a clean retrain on whatever is currently in training_data.csv."""
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    df = load_data()
    split = int(len(df) * (1 - VAL_SPLIT))
    train_df = df.iloc[:split].reset_index(drop=True)
    val_df   = df.iloc[split:].reset_index(drop=True)

    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
    model     = BartForConditionalGeneration.from_pretrained(MODEL_NAME)

    train_ds = Dataset.from_pandas(train_df[["text", "summary"]])
    val_ds   = Dataset.from_pandas(val_df[["text", "summary"]])

    train_ds = train_ds.map(lambda b: tokenize(b, tokenizer), batched=True,
                            remove_columns=["text", "summary"])
    val_ds   = val_ds.map(lambda b: tokenize(b, tokenizer), batched=True,
                          remove_columns=["text", "summary"])

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
    rouge    = evaluate.load("rouge")

    args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        fp16=torch.cuda.is_available(),        # half-precision on GPU: ~2x faster, half the VRAM
        gradient_checkpointing=True,           # trade compute for VRAM — needed on 8 GB cards
        predict_with_generate=True,            # eval with real generation so ROUGE is meaningful
        generation_max_length=MAX_TARGET_LEN,
        eval_strategy="epoch",                 # evaluate + checkpoint after every epoch ...
        save_strategy="epoch",
        load_best_model_at_end=True,           # ... then keep the BEST epoch, not the last one
        metric_for_best_model="rougeL",
        logging_dir=LOG_DIR,
        logging_steps=20,
        save_total_limit=2,                    # keep only 2 checkpoints to save disk
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=lambda ep: compute_metrics(ep, tokenizer, rouge),
        # Stop early if val rougeL hasn't improved for 2 consecutive epochs
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"\nStarting training — {NUM_EPOCHS} epochs, effective batch {BATCH_SIZE * GRAD_ACCUM} …\n")
    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nModel saved to {OUTPUT_DIR}")

    metrics = trainer.evaluate()
    print("\nFinal evaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    train()
