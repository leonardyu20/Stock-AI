"""
Continues masked-language-model pretraining of FinBERT's backbone on the
Big-Seven news corpus extracted by extract_fnspid_corpus.py. This adapts
FinBERT's language representations to modern financial-headline vocabulary
without touching any sentiment labels -- see project_summary.md's Stage 1
discussion for why that's the deliberate scope of this step.

Output is a domain-adapted BACKBONE only, not a sentiment classifier:
AutoModelForMaskedLM re-initializes the masked-LM head from scratch, since
ProsusAI/finbert's published checkpoint only ships classification-head
weights, not the original MLM head (expect a warning about this on load --
it's expected). A separate supervised fine-tuning step against genuinely
labeled sentiment data is still required afterward, before this could
replace ProsusAI/finbert in pipeline/sentiment_scorer.py.

Install once:
    pip install datasets

Run:
    python -m scripts.pretrain_finbert_mlm [corpus.txt] [output_dir]
"""

import sys

from datasets import load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "ProsusAI/finbert"
MAX_LENGTH = 128  # headlines/summaries are short -- no need for the long-document chunking used for full articles/books


def main(corpus_path="data/raw/fnspid_corpus.txt", output_dir="models/finbert-domain-adapted"):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForMaskedLM.from_pretrained(BASE_MODEL)

    dataset = load_dataset("text", data_files=corpus_path)["train"]
    print(f"Loaded {len(dataset)} lines from {corpus_path}")

    tokenized = dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH, padding="max_length"),
        batched=True,
        remove_columns=["text"],
    )

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=0.15)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=2,
            per_device_train_batch_size=16,
            learning_rate=2e-5,
            save_strategy="epoch",
            logging_steps=50,
        ),
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(
        f"\nDomain-adapted backbone saved to {output_dir}. This is not a sentiment "
        "classifier yet -- see this script's docstring."
    )


if __name__ == "__main__":
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/fnspid_corpus.txt"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "models/finbert-domain-adapted"
    main(corpus_path, output_dir)
