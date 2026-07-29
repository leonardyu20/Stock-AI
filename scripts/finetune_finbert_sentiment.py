"""
Fine-tunes a 3-way sentiment classification head on top of the domain-adapted
FinBERT backbone (models/finbert-domain-adapted, from pretrain_finbert_mlm.py),
using the combined PhraseBank + SEntFiN dataset built by
build_finetune_dataset.py.

Label order is fixed to (positive, negative, neutral) -- the same order
pipeline/sentiment_scorer.py's FinBertScorer already assumes -- so this
model could be wired in behind a new model_id without reordering anything.

The validation split drives model selection (best checkpoint by macro-F1);
the test split is evaluated exactly once, at the very end, after training is
fully decided -- not used for any tuning decision, matching this project's
general discipline around sealed test sets.

Run:
    python -m scripts.finetune_finbert_sentiment [base_model_path] [output_dir]
"""

import sys
import json

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

LABELS = ["positive", "negative", "neutral"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}
MAX_LENGTH = 128


def _load_split(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            rows.append({"text": row["text"], "label": LABEL2ID[row["label"]]})
    return Dataset.from_list(rows)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def main(base_model_path="models/finbert-domain-adapted", output_dir="models/finbert-finetuned-sentiment"):
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    train_dataset = _load_split("data/finetune_datasets/sentiment_finetune_train.jsonl")
    validation_dataset = _load_split("data/finetune_datasets/sentiment_finetune_validation.jsonl")
    test_dataset = _load_split("data/finetune_datasets/sentiment_finetune_test.jsonl")
    print(f"train: {len(train_dataset)}, validation: {len(validation_dataset)}, test: {len(test_dataset)}")

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(_tokenize, batched=True, remove_columns=["text"])
    validation_dataset = validation_dataset.map(_tokenize, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(_tokenize, batched=True, remove_columns=["text"])

    collator = DataCollatorWithPadding(tokenizer)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=4,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=2e-5,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            logging_steps=50,
        ),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        compute_metrics=_compute_metrics,
    )
    trainer.train()

    print("\nValidation results (best checkpoint, drove model selection):")
    print(trainer.evaluate(validation_dataset))

    print("\nTest results (evaluated once, at the very end):")
    print(trainer.evaluate(test_dataset))

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nFine-tuned sentiment classifier saved to {output_dir}")


if __name__ == "__main__":
    base_model_path = sys.argv[1] if len(sys.argv) > 1 else "models/finbert-domain-adapted"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "models/finbert-finetuned-sentiment"
    main(base_model_path, output_dir)
