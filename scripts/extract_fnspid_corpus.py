"""
Extracts a plain-text corpus of Big Seven tech-stock news from FNSPID's CSV
export, for domain-adaptive MLM pretraining of FinBERT (see project_summary.md's
Stage 1 discussion). This step only reads raw article/summary text -- FNSPID's
own sentiment labels (ChatGPT-generated) are never read here, matching this
project's guardrail against training on proxy sentiment labels.

Download the source CSV first (multi-GB, not checked into this repo) into
data/raw/:
    curl -L -o data/raw/nasdaq_exteral_data.csv "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv"

Run:
    python -m scripts.extract_fnspid_corpus data/raw/nasdaq_exteral_data.csv [output.txt]
"""

import sys

import pandas as pd

CHUNK_SIZE = 100_000
# "Big Seven" mega-cap tech. GOOG and GOOGL are both included since it's
# unclear which Alphabet share class the CSV's Stock_symbol column uses.
# FB is included alongside META: Facebook traded as FB from its 2012 IPO
# until the June 2022 rebrand, and this dataset's ticker-tagged coverage
# turned out to be filed almost entirely under the old symbol (433 FB rows
# found vs. 0 for META during verification).
TICKERS = {"AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "FB", "TSLA"}
# Preference order: full article body first, falling back to precomputed
# extractive summaries, falling back to the headline alone. FNSPID's Article
# column is reportedly often empty (full-text scraping didn't always
# succeed), hence the fallbacks.
TEXT_COLUMNS_BY_PREFERENCE = ["Article", "Textrank_summary", "Lsa_summary", "Article_title"]
REQUIRED_COLUMNS = {"Stock_symbol", "Article_title"}


def _pick_text(row):
    for column in TEXT_COLUMNS_BY_PREFERENCE:
        value = row.get(column)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def extract_corpus(csv_path, output_path):
    rows_written = 0
    rows_scanned = 0

    with open(output_path, "w") as out:
        # dtype=str avoids a reported schema error for this CSV where some
        # string columns get misparsed as floats under pandas' default type
        # inference.
        for chunk_index, chunk in enumerate(pd.read_csv(csv_path, chunksize=CHUNK_SIZE, dtype=str)):
            if chunk_index == 0:
                missing = REQUIRED_COLUMNS - set(chunk.columns)
                if missing:
                    raise ValueError(
                        f"Expected columns {REQUIRED_COLUMNS} not found in {csv_path}; "
                        f"actual columns: {list(chunk.columns)}. FNSPID's schema may have "
                        "changed -- update TEXT_COLUMNS_BY_PREFERENCE/REQUIRED_COLUMNS to match."
                    )

            rows_scanned += len(chunk)
            filtered = chunk[chunk["Stock_symbol"].isin(TICKERS)]
            for _, row in filtered.iterrows():
                text = _pick_text(row)
                if text is None:
                    continue
                out.write(text.replace("\n", " ").replace("\t", " ") + "\n")
                rows_written += 1

            if chunk_index % 10 == 0:
                print(f"  ...{rows_scanned} rows scanned, {rows_written} matched so far")

    print(f"\nDone: {rows_written} matching rows written to {output_path} ({rows_scanned} total rows scanned).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.extract_fnspid_corpus path/to/nasdaq_exteral_data.csv [output.txt]")
        sys.exit(1)

    csv_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "data/raw/fnspid_corpus.txt"
    extract_corpus(csv_path, output_path)
