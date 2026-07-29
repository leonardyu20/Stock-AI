"""
Evaluates the original, off-the-shelf ProsusAI/finbert (no domain adaptation,
no fine-tuning on this project's combined dataset) against the same held-out
sentiment_finetune_test.jsonl split used to evaluate
finetune_finbert_sentiment.py's output -- an apples-to-apples comparison for
whether pretraining + fine-tuning actually helped.

Run:
    python -m scripts.evaluate_pretrained_finbert
"""

import json

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "ProsusAI/finbert"
LABEL2ID = {"positive": 0, "negative": 1, "neutral": 2}  # canonical encoding used across this project's evaluation
BATCH_SIZE = 32


def _load_split(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def evaluate(path="data/finetune_datasets/sentiment_finetune_test.jsonl"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()

    # Read the model's own id2label rather than assume an order -- avoids a
    # silent mismatch if ProsusAI/finbert's class ordering ever differs from
    # what pipeline/sentiment_scorer.py's comment assumes.
    model_id2label = {index: label.lower() for index, label in model.config.id2label.items()}
    print(f"Model's own id2label: {model_id2label}")

    rows = _load_split(path)
    texts = [row["text"] for row in rows]
    true_labels = [LABEL2ID[row["label"]] for row in rows]

    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            inputs = tokenizer(batch, return_tensors="pt", truncation=True, max_length=128, padding=True)
            logits = model(**inputs).logits
            batch_predictions = torch.argmax(logits, dim=-1).tolist()
            predictions.extend(LABEL2ID[model_id2label[p]] for p in batch_predictions)

    accuracy = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(true_labels, predictions, average="macro")
    print(f"\n{path}: {len(rows)} examples")
    print(f"  accuracy: {accuracy:.4f}")
    print(f"  macro_f1: {macro_f1:.4f}")


if __name__ == "__main__":
    evaluate()
