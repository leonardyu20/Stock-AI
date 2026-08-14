"""
Guardrail 15 (phase_2b_summary.md Section 9): phase 1's news-timing logic and
phase 2a's price-timing logic must be VERIFIED to resolve the same calendar
date to the same instant, not assumed to.

Both pipelines were built and leakage-audited independently, against their own
data. Nothing before phase 2b required them to agree with each other, and a
silent timezone or market-close-boundary mismatch between them would be a new
leakage vector that neither pipeline's own verification could have caught.
These tests pin the agreement so a future change to either side fails loudly.

Deliberately pure: every assertion here uses the timing functions directly, no
database and no network, so this can never be skipped or made flaky by cache
state.
"""

import unittest
from datetime import date, datetime, timezone

import config
from pipeline.decision_dates import exclude_early_closes
from pipeline.time_windows import build_polygon_window_bounds, resolve_news_window
from prices.labels import (
    MARKET_CLOSE,
    MARKET_TZ,
    _resolve_reference_session_index,
    _to_market_dt,
)

# Trading days chosen to straddle both US DST transitions: EDT (UTC-4) in
# March/July, EST (UTC-5) in November. If either pipeline hardcoded an offset
# instead of using MARKET_TZ, exactly one of these would fail.
TRADING_DAYS = ["2023-03-15", "2023-07-05", "2023-11-06", "2024-01-10"]


class DecisionDateAlignmentTests(unittest.TestCase):
    def test_news_window_end_is_the_same_instant_as_the_price_as_of(self):
        # The core guardrail-15 claim. The news window's end (which is also
        # SentimentAggregator's recency reference) and the price pipeline's
        # "as of" instant must be the identical moment in time, not merely the
        # same calendar date.
        for decision_date in TRADING_DAYS:
            with self.subTest(decision_date=decision_date):
                news_end = build_polygon_window_bounds(decision_date, decision_date)[1]
                price_as_of = _to_market_dt(decision_date)
                self.assertEqual(news_end, price_as_of.astimezone(timezone.utc))

    def test_alignment_survives_dst_because_both_sides_use_market_tz(self):
        # Same wall-clock close, different UTC offsets -- the case a hardcoded
        # offset would get wrong. March is EDT (20:00Z), November is EST
        # (21:00Z), and both pipelines must move together.
        march = build_polygon_window_bounds("2023-03-15", "2023-03-15")[1]
        november = build_polygon_window_bounds("2023-11-06", "2023-11-06")[1]

        self.assertEqual(march.hour, 20)
        self.assertEqual(november.hour, 21)
        self.assertEqual(march, _to_market_dt("2023-03-15").astimezone(timezone.utc))
        self.assertEqual(november, _to_market_dt("2023-11-06").astimezone(timezone.utc))

    def test_both_sides_anchor_a_bare_date_at_market_close(self):
        anchored = _to_market_dt("2023-03-15")
        self.assertEqual(anchored.timetz().replace(tzinfo=None), MARKET_CLOSE)
        self.assertEqual(anchored.tzinfo, MARKET_TZ)

    def test_news_lookback_is_calendar_days_not_trading_days(self):
        # Phase 1's locked convention: a Monday decision date reaches back over
        # the weekend, so weekend news is included rather than skipped. Pinned
        # because "2 days" silently becoming trading days would change every
        # sentiment feature without changing any signature.
        monday_window_start = resolve_news_window("2023-03-13", lookback_days=2)
        self.assertEqual(monday_window_start.astimezone(MARKET_TZ).date(), date(2023, 3, 11))

    def test_reference_session_is_the_decision_date_itself_for_a_trading_day(self):
        # Synthetic session list, so this asserts the resolution rule rather
        # than whatever happens to be in the price cache.
        sessions = [date(2023, 3, 13), date(2023, 3, 14), date(2023, 3, 15), date(2023, 3, 16)]
        index = _resolve_reference_session_index(sessions, _to_market_dt("2023-03-15"))
        self.assertEqual(sessions[index], date(2023, 3, 15))


class DecisionDateHazardTests(unittest.TestCase):
    """The two ways the pipelines DO diverge. Neither fires under current use
    (decision dates come from get_trading_days as bare 'YYYY-MM-DD' strings),
    so these pin the constraint rather than a bug -- if a future caller starts
    passing something else, these tests say what breaks."""

    def test_timestamped_decision_date_desyncs_the_two_pipelines(self):
        # A decision date carrying a time-of-day is the leaky direction: the
        # news window ends at that time on T, while the price side resolves the
        # reference session BACKWARD to T-1's close (T's close hasn't happened
        # at 10:00). The label would then measure close(T-1) -> close(T) while
        # the features contain news published inside that very window.
        # Decision dates must stay date-only.
        timestamped = "2023-03-15T10:00:00"
        news_end = build_polygon_window_bounds(timestamped, timestamped)[1]
        price_as_of = _to_market_dt(timestamped)

        self.assertEqual(news_end, price_as_of.astimezone(timezone.utc))  # same instant...
        sessions = [date(2023, 3, 13), date(2023, 3, 14), date(2023, 3, 15)]
        index = _resolve_reference_session_index(sessions, price_as_of)
        # ...but the price side then steps BACK to the previous session, while
        # the news window still covers the morning of the 15th.
        self.assertEqual(sessions[index], date(2023, 3, 14))
        self.assertGreater(news_end.astimezone(MARKET_TZ).date(), sessions[index])

    def test_non_trading_decision_date_desyncs_conservatively(self):
        # A weekend decision date is the safe direction but still a mismatch:
        # the news window ends Saturday, while the price side resolves FORWARD
        # to Monday's session. The row's "decision date" would mean Saturday to
        # one pipeline and Monday to the other, silently dropping Sunday and
        # Monday news while using Monday's price action.
        saturday = "2023-03-18"
        news_end = build_polygon_window_bounds(saturday, saturday)[1]
        sessions = [date(2023, 3, 17), date(2023, 3, 20), date(2023, 3, 21)]
        index = _resolve_reference_session_index(sessions, _to_market_dt(saturday))

        self.assertEqual(news_end.astimezone(MARKET_TZ).date(), date(2023, 3, 18))
        self.assertEqual(sessions[index], date(2023, 3, 20))

    def test_early_close_sessions_still_use_1600_on_both_sides(self):
        # The underlying hazard, unchanged: 2023-07-03 closed at 13:00 ET but
        # MARKET_CLOSE is a flat 16:00, so the news window runs three hours
        # past the real close. Phase 2b handles this by EXCLUDING these dates
        # (see EarlyCloseExclusionTests below), not by fixing MARKET_CLOSE --
        # that fix would change phase 1's feature values and is planned for 2c.
        # Pinned so that making MARKET_CLOSE per-date is a visible change here.
        early_close_day = "2023-07-03"
        news_end = build_polygon_window_bounds(early_close_day, early_close_day)[1]
        self.assertEqual(news_end.astimezone(MARKET_TZ).timetz().replace(tzinfo=None), MARKET_CLOSE)


class EarlyCloseExclusionTests(unittest.TestCase):
    def test_known_early_closes_are_excluded(self):
        dates = ["2023-06-30", "2023-07-03", "2023-07-05", "2023-11-24", "2023-11-27"]
        self.assertEqual(
            exclude_early_closes(dates),
            ["2023-06-30", "2023-07-05", "2023-11-27"],
        )

    def test_every_configured_date_is_a_real_half_day_in_range(self):
        # Guards against the list drifting out of phase 2b's range or picking
        # up a hand-edited entry. Regenerate with exchange_calendars (see
        # config.EARLY_CLOSE_DATES' provenance note) rather than editing.
        swing_start = config.PHASE2B_SWING_DATE_BLOCKS["train"][0]
        swing_end = config.PHASE2B_SWING_DATE_BLOCKS["test"][1]
        self.assertEqual(len(config.EARLY_CLOSE_DATES), 9)
        for value in config.EARLY_CLOSE_DATES:
            date.fromisoformat(value)  # raises if malformed
            self.assertGreaterEqual(value, swing_start)
            self.assertLessEqual(value, swing_end)

    def test_spacing_happens_before_exclusion_not_after(self):
        # The ordering rule phase2b_decision_dates encodes. Spacing is
        # positional, so excluding first would shift every later decision date
        # and change the whole sample rather than dropping one contaminated
        # row. Here the half-day is at index 2 of the spaced series: correct
        # behaviour leaves the other spaced dates exactly where they were.
        calendar = ["2023-06-28", "2023-06-29", "2023-06-30",
                    "2023-07-03", "2023-07-05", "2023-07-06"]

        spaced_then_excluded = exclude_early_closes(calendar[::3])
        excluded_then_spaced = exclude_early_closes(calendar)[::3]

        self.assertEqual(spaced_then_excluded, ["2023-06-28"])
        # The wrong order silently keeps a different set of dates entirely.
        self.assertEqual(excluded_then_spaced, ["2023-06-28", "2023-07-05"])
        self.assertNotEqual(spaced_then_excluded, excluded_then_spaced)

    def test_spacing_anchor_keeps_blocks_on_one_shared_grid(self):
        # Blocks must sit on a single spaced calendar anchored at the track's
        # start. Restarting the [::h] phase per block places validation's first
        # date 1 session after train's last instead of `horizon`, which
        # QuantModelSearch's embargo would paper over rather than prevent.
        # Simulated here with a plain calendar so the test stays pure.
        # The block boundary must NOT fall on the spaced grid, which is the
        # general case and the one that diverges. (A boundary that happens to
        # land on the grid makes both orderings agree and proves nothing.)
        calendar = [f"2023-01-{day:02d}" for day in range(1, 21)]
        horizon = 5
        train_end, validation_start = "2023-01-12", "2023-01-13"

        shared = calendar[::horizon]
        train = [d for d in shared if d <= train_end]
        validation = [d for d in shared if d >= validation_start]
        restarted = [d for d in calendar if d >= validation_start][::horizon]

        self.assertEqual(train[-1], "2023-01-11")
        # Anchored: validation's first date is a full horizon after train's last.
        self.assertEqual(validation[0], "2023-01-16")
        # Restarted: only 2 sessions after train's last -- the label windows
        # overlap, and only the embargo would be standing between them.
        self.assertEqual(restarted[0], "2023-01-13")
        self.assertNotEqual(validation, restarted)

    def test_exclusion_is_a_filter_not_a_reindex(self):
        # Every surviving date keeps its original value and order -- the whole
        # point of choosing exclusion over redefining MARKET_CLOSE.
        calendar = ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05"]
        survivors = exclude_early_closes(calendar)
        self.assertEqual(survivors, ["2024-07-01", "2024-07-02", "2024-07-05"])


if __name__ == "__main__":
    unittest.main()
