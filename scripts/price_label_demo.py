"""
Small manual sanity-check for prices.labels.get_price_label -- read the
output against a chart to trust the labels (this is exactly the price-side
of a Phase 1 hand-trace, project_summary.md Section 6).

Run:
    python -m scripts.price_label_demo
"""

from datetime import datetime

from prices.labels import MARKET_TZ, get_price_label


def _demo():
    ticker = "AAPL"
    cases = [
        # (T, horizon, deadband, note)
        ("2024-03-05", 1, 0.0, "date-only => as of 2024-03-05 close"),
        ("2024-03-05", 5, 0.0, "5 trading sessions ahead"),
        ("2024-03-05", 1, 0.01, "1% deadband -> small moves become 'flat'"),
        (datetime(2024, 3, 5, 11, 0), 1, 0.0,
         "mid-day T: today's close hasn't happened -> ref = prev session"),
        (datetime(2024, 3, 5, 16, 30), 1, 0.0,
         "after close: ref = same day (2024-03-05)"),
    ]
    print(f"Price-label self-test for {ticker} "
          f"(adjusted close, tz={MARKET_TZ.key}):\n")
    for T, h, db, note in cases:
        res = get_price_label(ticker, T, horizon_days=h, deadband=db)
        print(f"T={T!s:<20} horizon={h} deadband={db}")
        print(f"    # {note}")
        if res is None:
            print("    -> None (no leakage-safe label available)\n")
            continue
        print(f"    ref  {res['ref_date']}  close={res['ref_close']:.2f}")
        print(f"    fut  {res['future_date']}  close={res['future_close']:.2f}")
        print(f"    return={res['return']:+.4f}  label={res['label'].upper()}\n")


if __name__ == "__main__":
    _demo()
