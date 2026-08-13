"""
Builds the combined Stage 1 fine-tuning dataset from Financial PhraseBank
(all-agreement subset) and SEntFiN 1.0 (single-entity subset), for supervised
fine-tuning of the domain-adapted FinBERT backbone produced by
pretrain_finbert_mlm.py.

Both sources are genuinely human-judged tone labels, not price- or
LLM-derived proxies (see phase_1_summary.md's Stage 1 discussion for why
FinMarBa/FNSPID's own labels were ruled out for this step). SEntFiN's
multi-entity headlines (e.g. {'Gold': 'positive', 'Silver': 'negative'}) are
dropped entirely rather than collapsed to a majority/first-entity label --
there's no single well-defined whole-text sentiment when entities disagree,
and inventing one would just inject noise under a clean-looking label.

The combined pool is deduped (exact match on normalized text) before
splitting, so a duplicate can't land in both train and test. The
train/validation/test split ratio and random seed are fixed constants below,
chosen before any fine-tuning results exist -- not to be adjusted after
looking at how a run turns out, matching this project's general discipline
around locking splits in advance.

Both sources are small enough to fetch fresh over the network each run (no
local caching of the raw files, unlike the multi-GB FNSPID corpus).

Run:
    python -m scripts.build_finetune_dataset
"""

import ast
import csv
import io
import json
import re
import zipfile

import requests
from sklearn.model_selection import train_test_split

PHRASEBANK_ZIP_URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
# All-agreement subset only: fewer sentences (2264) but every one had 100%
# annotator agreement, favoring label quality over volume.
PHRASEBANK_MEMBER = "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"

SENTFIN_URL = "https://raw.githubusercontent.com/pyRis/SEntFiN/master/SEntFiN.csv"

VALID_LABELS = {"positive", "negative", "neutral"}
SPLIT_RATIOS = {"train": 0.7, "validation": 0.15, "test": 0.15}  # locked before any fine-tuning run
RANDOM_SEED = 42  # locked -- not tuned after looking at results


def _fetch_phrasebank():
    response = requests.get(PHRASEBANK_ZIP_URL)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        raw = archive.read(PHRASEBANK_MEMBER).decode("latin-1")

    examples = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        text, _, label = line.rpartition("@")
        label = label.strip().lower()
        if label not in VALID_LABELS:
            continue
        examples.append({"text": text.strip(), "label": label, "source": "phrasebank"})
    return examples


def _fetch_sentfin():
    response = requests.get(SENTFIN_URL)
    response.raise_for_status()

    examples = []
    reader = csv.DictReader(io.StringIO(response.text))
    for row in reader:
        try:
            decisions = ast.literal_eval(row["Decisions"])
        except (ValueError, SyntaxError):
            continue
        if len(decisions) != 1:
            continue  # multi-entity headline -- no single well-defined whole-text label
        label = next(iter(decisions.values())).strip().lower()
        if label not in VALID_LABELS:
            continue
        examples.append({"text": row["Title"].strip(), "label": label, "source": "sentfin"})
    return examples


def _normalize_text(text):
    return re.sub(r"\s+", " ", text.lower().strip())


def dedupe(examples):
    """Exact match on normalized text, first occurrence wins -- same policy
    as pipeline/dedup.py's article dedup, applied here to plain text rows
    instead of dated articles."""
    seen = set()
    deduped = []
    for example in examples:
        key = _normalize_text(example["text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(example)
    return deduped


def build_dataset():
    phrasebank = _fetch_phrasebank()
    sentfin = _fetch_sentfin()
    print(f"PhraseBank (all-agree): {len(phrasebank)} examples")
    print(f"SEntFiN (single-entity): {len(sentfin)} examples")

    pooled = phrasebank + sentfin
    deduped = dedupe(pooled)
    print(f"Pooled: {len(pooled)} -> after dedup: {len(deduped)} ({len(pooled) - len(deduped)} duplicates dropped)")

    strata = [f"{example['source']}_{example['label']}" for example in deduped]
    train, remainder = train_test_split(
        deduped, train_size=SPLIT_RATIOS["train"], stratify=strata, random_state=RANDOM_SEED
    )
    remainder_strata = [f"{example['source']}_{example['label']}" for example in remainder]
    validation_share = SPLIT_RATIOS["validation"] / (SPLIT_RATIOS["validation"] + SPLIT_RATIOS["test"])
    validation, test = train_test_split(
        remainder, train_size=validation_share, stratify=remainder_strata, random_state=RANDOM_SEED
    )

    for split_name, rows in [("train", train), ("validation", validation), ("test", test)]:
        path = f"data/finetune_datasets/sentiment_finetune_{split_name}.jsonl"
        with open(path, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

        label_counts = {}
        for row in rows:
            label_counts[row["label"]] = label_counts.get(row["label"], 0) + 1
        print(f"  {split_name}: {len(rows)} examples written to {path} ({label_counts})")


if __name__ == "__main__":
    build_dataset()
