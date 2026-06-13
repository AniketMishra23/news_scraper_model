"""
BART News Summarizer — run the WHOLE pipeline with one command.

Steps (in order):
  1. scrape     — pull new articles from 25 RSS feeds   -> dataset/raw_articles.csv
  2. label      — classify section + bootstrap summaries -> dataset/training_data.csv
  3. train      — fine-tune facebook/bart-large-cnn      -> training/bart-news-finetuned/
  4. summarize  — run the fine-tuned model on all data   -> output/summaries.jsonl

Usage:
  python main.py                      # run all 4 steps
  python main.py scrape label         # run only the named steps
  python main.py --skip train         # run everything except training
  python main.py --relabel            # delete training_data.csv first, forcing
                                      # a full relabel (use after changing
                                      # section_prompts.py keywords/prompts)

Each step runs as its own subprocess, so:
  - GPU memory is fully released between steps
  - a failure stops the pipeline with a clear message instead of cascading
"""

import argparse
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_CSV = os.path.join(BASE_DIR, "dataset", "training_data.csv")

# Ordered pipeline definition: (name, script + args, description)
STEPS = [
    ("scrape",    ["scraper/scraper.py"],
     "Scrape RSS feeds -> dataset/raw_articles.csv"),
    ("label",     ["dataset/generate_summaries.py"],
     "Classify sections + generate training labels -> dataset/training_data.csv"),
    ("train",     ["training/train.py"],
     "Fine-tune BART -> training/bart-news-finetuned/"),
    ("summarize", ["inference/summarize.py", "--csv", "dataset/raw_articles.csv"],
     "Summarize all articles with the fine-tuned model -> output/summaries.jsonl"),
]
STEP_NAMES = [name for name, _, _ in STEPS]


def run_step(name: str, script_args: list[str], description: str) -> None:
    """Run one pipeline stage as a subprocess; abort the pipeline if it fails."""
    print(f"\n{'=' * 70}")
    print(f"STEP: {name}  —  {description}")
    print(f"{'=' * 70}\n")

    t0 = time.time()
    result = subprocess.run([sys.executable] + script_args, cwd=BASE_DIR)
    minutes = (time.time() - t0) / 60

    if result.returncode != 0:
        sys.exit(f"\nPipeline stopped: step '{name}' failed "
                 f"(exit code {result.returncode}) after {minutes:.1f} min.")
    print(f"\n[{name}] completed in {minutes:.1f} min.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the BART news summarizer pipeline end to end.")
    parser.add_argument("steps", nargs="*", metavar="STEP",
                        help=f"Steps to run (default: all). Choices: {STEP_NAMES}")
    parser.add_argument("--skip", action="append", default=[], choices=STEP_NAMES,
                        metavar="STEP", help="Step to skip (repeatable)")
    parser.add_argument("--relabel", action="store_true",
                        help="Delete training_data.csv before labelling so every "
                             "article is relabelled (needed after editing "
                             "section_prompts.py)")
    args = parser.parse_args()

    # Validate step names manually (argparse choices + nargs="*" prints poorly)
    invalid = [s for s in args.steps if s not in STEP_NAMES]
    if invalid:
        sys.exit(f"Unknown step(s): {invalid}. Valid steps: {STEP_NAMES}")

    # Decide which steps run: explicit list wins, otherwise all minus --skip
    selected = args.steps if args.steps else STEP_NAMES
    selected = [s for s in selected if s not in args.skip]
    if not selected:
        sys.exit("Nothing to run — every step was skipped.")

    # --relabel: stale labels must be removed, otherwise the label step
    # skips already-processed URLs and keeps the old sections/prompts.
    if args.relabel and os.path.exists(TRAINING_CSV):
        os.remove(TRAINING_CSV)
        print(f"Deleted {TRAINING_CSV} — all articles will be relabelled.")

    print(f"Pipeline steps to run: {' -> '.join(selected)}")
    t_start = time.time()

    for name, script_args, description in STEPS:
        if name in selected:
            run_step(name, script_args, description)

    total = (time.time() - t_start) / 60
    print(f"\n{'=' * 70}")
    print(f"PIPELINE COMPLETE — {' -> '.join(selected)} in {total:.1f} min total.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
