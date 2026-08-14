# Project: Phase 2b — Quant + Sentiment Integration

**Status: CLOSED — 26/26 trials run, 0 cleared the pre-registered bar
(Section 7a), and a follow-up event study (Section 7b) explains why every
phase of this project returned a null: news sentiment is real but fully
priced by the opening bell.** The sealed test blocks were never touched, since
no candidate was ever locked from validation. Phase 2c is cancelled
(Section 11), the one remaining expansion was probed and found not feasible
on this data source (Section 12), and the project's open work is closed.

*Everything below Section 7a was written as the plan, before implementation,
and is left as written — the sections it pre-registered (the date-block split,
the success bar, the 26-trial grid, both architectures) were fixed in advance
and must stay legible as such.*

Phase 1 found no news-sentiment edge over "always predict up"
for the Big Seven, standalone or pooled. Phase 2a found no quant-only,
price-based edge either, across 93 trials spanning three timeframe tracks
(next-day, long-horizon, swing) — the sole exception (next-day trial #10,
`overnight_return`×XGBoost) cleared its own pre-registered bar but was
never acted on, for stated reasons (trial-count burden, IC above the
realistic range, regime-concentrated strength). **Phase 2b tests whether
combining the two modalities finds something neither found alone — and is
exploratory across the board, not scoped to trial #10 specifically.**
Trial #10 is one input among several to be tested like everything else,
not a settled foundation the rest of this phase is layered onto.

**Phase naming.** The project's overall phase 2 was planned in three parts:
**2a** — quant-only model (`phase_2_summary.md`, closed); **2b** — integrate
that quant work with phase 1's sentiment work (this document, closed); **2c**
— paper trading via Alpaca, **now cancelled (Section 11)**. This document is the phase-2b companion
to both `phase_1_summary.md` and `phase_2_summary.md` — same project, same
non-negotiable guardrails (Section 9 here carries both prior Section 9s
forward unchanged, plus what's new to combining two pipelines), same
walk-forward discipline. Conclusions from either prior phase are
referenced here, not re-derived.

---

## 1. Goal

Test whether combining phase 2a's price-based quant signals with phase
1's news-sentiment signals produces a directional or return edge that
neither modality found alone, using the same walk-forward discipline and
baseline bar as phases 1 and 2a.

**Hypothesis-first (guardrail 10), not "throw both feature sets at a
model and see"** — two distinct, pre-registered reasons combination might
succeed where either modality alone didn't:

1. **Different information channels.** Price-based features reflect
   already-priced-in history; news sentiment is thought to capture
   reaction to genuinely new information not yet fully reflected in
   price, concentrated in the *overnight* window specifically (phase 2a
   Section 1's refinement note, built but never re-tested against
   sentiment: "retail/news-driven sentiment is thought to concentrate in
   the overnight reaction... That makes the overnight component... the
   better-targeted label for re-testing sentiment against"). If this
   mechanism is real, quant and sentiment features aren't redundant with
   each other even though neither alone cleared the bar.
2. **Sentiment as a filter, not just another feature.** A quant signal
   might have real but inconsistent skill — right more often when
   *confirmed* by same-direction sentiment, wrong more often when
   contradicted by it. This is a genuinely different combination
   architecture from concatenating both feature sets into one model (see
   Section 2) — inspired by how 2a's volatility-squeeze signal combined a
   gate with a separate directional read, not a coincidence to repeat
   blindly, a design pattern worth testing again deliberately.

Both architectures are pre-registered now, before anything is built, per
guardrail 10 — neither is added after seeing how the other performs.

**Scope: next-day and swing tracks only, not long-horizon.** Already
decided and documented in `phase_2_summary.md`'s long-horizon section,
for two independent reasons that don't change here: Polygon's tier only
reaches ~5 years of news history (too short for long-horizon's full price
range and too short for enough independent 3-12-month samples even on its
own), and news-driven sentiment decays within days to weeks by mechanism —
pairing it with a multi-month horizon is a mechanism mismatch, not a
data-availability inconvenience alone. If long-horizon sentiment is ever
revisited, it isn't here.

This remains a research/backtesting project. No output should be
presented as investment advice, regardless of what any number shows.

---

## 2. Architecture

Three-stage, not end-to-end — same "debuggable, independently-validated
stages" reasoning as phase 1's own architecture (Section 2 there):

```
Quant features, per (ticker, decision_date)
  (phase 2a: QuantFeatureBuilder [next-day, 16 features] /
   SwingFeatureBuilder [swing, 15 features] -- reused as-is, no changes)
        │
        ├──────────────────────────────┐
        │                              ▼
        │                   Sentiment features, per (ticker, decision_date)
        │                     (phase 1: SentimentAggregator, reused as-is
        │                      for next-day's locked 2-day window; needs
        │                      the pending recency-half-life fix + its own
        │                      re-aggregation pass for swing's 5-20-day
        │                      window -- Section 8)
        │                              │
        ▼                              ▼
              Combined feature vector, per (ticker, decision_date)
                    (new: a CombinedDatasetBuilder merging both --
                     see Section 8. Verifying both builders resolve
                     "decision date T" identically is a new leakage-
                     relevant check neither pipeline needed alone,
                     Section 6)
                        │
        ┌───────────────┴───────────────┐
        ▼                                ▼
  Architecture A: feature-stacking  Architecture B: sentiment-as-filter
  (concatenate both feature sets    (quant model predicts as in 2a;
   into one regularized model,      sentiment only gates/confirms the
   same L1/XGBoost approach as 2a)  prediction, doesn't enter the model
                                     directly)
        │                                │
        └───────────────┬───────────────┘
                         ▼
              QuantModelSearch / SpacedSignalSearch
           (reused as-is -- both already horizon-agnostic
            by design, per their own module docstrings)
```

Key decisions already made and reasoned through:

- **Reuse phase 2a's feature builders and phase 1's sentiment pipeline
  unmodified where possible.** The only new code this phase needs is the
  combination layer itself (a dataset builder merging both feature
  sources) and, for swing, the half-life fix already identified but not
  yet built. Not rebuilding either upstream pipeline from scratch.
- **Two architectures, not one**, decided in advance (see Goal). Feature-
  stacking is the simpler, lower-risk default (mirrors every combination
  step in this project so far); sentiment-as-filter is a genuinely
  different mechanism worth testing on its own terms, not a fallback if
  stacking fails.
- **Stays simple** — same L1 logistic regression / XGBoost pairing as
  every prior phase, not a deep net. Nothing about combining two feature
  sources changes this project's standing preference for simple,
  interpretable models over more capacity.

---

## 3. Locked definitions

| Decision | Value | Notes |
|---|---|---|
| Ticker scope | **Big Seven, pooled** (AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA) | Both phase 1 and phase 2a already validated this pattern independently; no reason to start narrower here. |
| Tracks in scope | **Next-day (horizon=1) and swing (horizon = 5 only)** | Long-horizon explicitly excluded — see Section 1. Swing narrowed from {5,10,20} to {5} by the sample-floor arithmetic in Section 4: at h=10/h=20 no validation block this range can afford reaches guardrail 8's 20-distinct-dates-per-fold floor. |
| Quant features | Reused as-is from phase 2a: `QuantFeatureBuilder` (next-day, 16 features) / `SwingFeatureBuilder` (swing, 15 features) | No changes; both already pooled/leakage-safe. |
| Sentiment features | Reused as-is from phase 1 for next-day (`SentimentAggregator`, locked 2-day window); **needs the half-life fix + its own re-aggregation pass for swing** | `RECENCY_HALF_LIFE_HOURS = 24.0` is hardcoded for the 2-day window and would silently collapse a 5-20-day aggregation to "just today's articles" if left unfixed (already identified in `phase_2_summary.md`'s swing section, not yet built). |
| Deadbands | Reused as-is, matched to whichever horizon is in play: `config.DEADBAND`/`PEER_RELATIVE_DEADBAND` (next-day), `config.SWING_DEADBAND`/`SWING_PEER_RELATIVE_DEADBAND` (swing) | Deadbands are about the *label's* return scale, unaffected by which features feed the model — no new calibration needed for 2b itself. |
| Date-block split | **Locked, per track — `config.PHASE2B_NEXT_DAY_DATE_BLOCKS` / `config.PHASE2B_SWING_DATE_BLOCKS` (Section 4).** Does not reuse `PHASE2_DATE_BLOCKS`. | Two different binding constraints pull the two tracks to different ranges, which guardrail 2 already permits (independent per-track decisions on a shared calendar). Next-day is bounded by article *density*; swing is bounded by *distinct-date count*. See Section 4. |
| Combination architectures | **Both** feature-stacking and sentiment-as-filter, decided now (Section 1/2) | Neither added after seeing how the other performs. |
| Models | Same as phase 2a: L1 logistic regression + `StandardScaler` (classification), Lasso + `StandardScaler` (regression), XGBoost for both | No re-tuning without evidence it's needed, same reasoning phase 2a already used for reusing its own settings across tracks. |

---

## 4. Date-block split

**Locked, and per track.** Section 6's verification steps ran first (see
Section 7 for the scripts and the numbers); every date below comes from
measured coverage, not from an estimate.

### What the verification actually found

**Polygon's reachable depth is deeper than phase 1 recorded, and it does
not matter.** The oldest reachable article per ticker ranges from
2016-06-28 (MSFT) to 2018-11-18 (TSLA) — ~7.7 years for all seven, not the
~5 years phase 1's Section 3 recorded. But reachable is not usable: TSLA
returns *one* article for all of 2019 and 2 relevant ones for 2020, and
META has literally zero articles from 2022-02 through 2022-05. Depth was
the wrong question; density is the right one.

**Density, not depth, sets the floor: 2022-07-01.** It is the first month
where all seven tickers simultaneously reach phase-1-comparable density
(100% non-empty 2-day windows; mean relevant articles per window 6.4-26.6
against phase 1's usable-era ~8.7). META is the binding ticker — its
coverage begins 2022-06-10 and only reaches usable density in July.

**Coverage holes are per-ticker and non-monotonic in time.** META's
Feb-May 2022 hole sits inside a span where AAPL, NVDA, AMZN and TSLA were
all at 100% density. So no single verified boundary date certifies the
interior, and "coverage improves going forward" is false at ticker level.
This is guardrail 14's cross-sectional hazard arriving through data
coverage rather than through feature construction.

**There are two density regimes inside the fetched range, and the break is
datable.** Pooled across all seven tickers, mean relevant articles per
2-day window runs 9.8 (2022 H2), 9.7 (2023), 8.3 (2024), then **4.2
(2025)** and **4.3 (2026)**. Monthly resolution puts the break at
**2024-08** (8.8 in June 2024 → 3.0 in August, never recovering). A
second, separate break hits the relevance filter's keep-rate around
2025-07 (~30% → ~15%) *while raw article counts rise*.

**The 2025+ degradation is severely non-uniform by ticker.** Mean relevant
articles per 2-day window, 2025 onward: NVDA 10.5, AMZN 6.1, TSLA 4.6,
MSFT 3.7, META 2.3, GOOGL 1.5, **AAPL 0.9**. The ticker phase 1 built
everything on is the worst affected.

**The cause is upstream, not a bug here — and it means the locked
relevance rule is not era-stable.** AAPL's tagged article flow fell from
5,166 (2023) to ~1,200/year (2025-26), *and* the share tagged with ≤1
other ticker fell from 27.7% to 6.4%. Polygon's article mix shifted toward
multi-company roundups, so `filter_relevant_articles`'s strict ≤1-other
rule now selects a materially different slice of the feed than it did when
phase 1 validated it. Relaxing to ≤3 others would recover AAPL to 47% in
2025 but only 29% in 2026 — and phase 1 already tested the loose rule and
found it *hurt* downstream accuracy (49.39% vs 54.27%), so relaxing it is
not a free fix. **Not changed here**: re-deriving relevance would reopen a
locked phase 1 decision and needs its own pre-registration.

**Longer news windows partly undo the thinness, which is why the two
tracks get different ranges.** AAPL over 2025-08..2026-08, by lookback:
2-day 0.9 mean/40% non-empty; 5-day 1.4/60.1%; 10-day 2.6/79.6%; 20-day
5.1/96.2%. Mechanically, a wider window aggregates ~10x more articles.

### The locked blocks

**Next-day track — `config.PHASE2B_NEXT_DAY_DATE_BLOCKS`.** Confined to
the dense era, because 2-day windows do not survive past mid-2024 for AAPL
or GOOGL. Daily sampling means 25 months is still ample:

| Block | Dates | Distinct decision dates |
|---|---|---|
| train | 2022-07-01 – 2023-07-31 | 271 |
| validation | 2023-08-01 – 2024-03-31 | 167 (55/fold at `N_FOLDS=3`) |
| test (sealed) | 2024-04-01 – 2024-07-31 | 85 |

**Swing track (h=5 only) — `config.PHASE2B_SWING_DATE_BLOCKS`.** Uses the
full news range, because swing's binding constraint is the opposite one:
non-overlapping decision dates (`dates[::horizon]`) are scarce, and
`min_samples_per_fold=20` counts *distinct dates*, so pooling seven
tickers does not help satisfy it. The validation block is deliberately
allocated a larger share than phase 1's or 2a's in order to clear that
floor:

| Block | Dates | Spaced decision dates (h=5) |
|---|---|---|
| train | 2022-07-01 – 2024-07-31 | 105 |
| validation | 2024-08-01 – 2025-12-31 | 71 (23/fold — clears the floor of 20) |
| test (sealed) | 2026-01-01 – 2026-08-13 | 31 |

**Why swing is h=5 only.** Under the same split, h=10 yields 11 distinct
dates per fold and h=20 yields 5 — both below the floor, and no
reallocation of a 4.1-year range fixes it (h=20 needs ~4.8 years of
validation block *alone*). This is the identical argument Section 1
already used to exclude long-horizon, now measured rather than assumed.

### Provider evaluation — settled: stay on Polygon

Asked and answered with measurements, so it doesn't get re-opened on
intuition later. Re-ran phase 1's Step-0 spike
(`scripts/api_spike_test.py`, now taking `--stock/--start/--end/--providers`
instead of requiring constant edits between runs) against Marketaux, Alpha
Vantage, Finnhub and Polygon, on a recent window (2026-06) and a deep one
(2015-06), using AAPL — the ticker whose Polygon coverage collapsed hardest.

- **Recent density: the thinning is Polygon-specific, not industry-wide.**
  Finnhub returned 246 AAPL articles covering ~5 days (~49/day) against
  Polygon's 232 raw for the whole month (~7.7/day, and just 19 surviving the
  strict relevance rule — ~0.63/day). Marketaux is capped at ~3/request.
  Alpha Vantage disqualifies itself on relevance, not volume: an `AAPL`
  query returns headlines about Netflix, Nio, Axon and Edwards Lifesciences.
- **Historical depth: nobody beats Polygon.** At 2015-06, Marketaux,
  Finnhub and Polygon all return nothing; Alpha Vantage returns 13 articles,
  about Netflix and Facebook. So the distinct-date scarcity that forces
  swing to h=5 (and that Section 1 already used to exclude long-horizon) is
  **not fixable by switching** at these tiers.
- **The decisive fact: Finnhub has no history.** Probed directly — nothing
  at 2025-06, 2023-06, or 2022-07; its free tier holds roughly the last
  year. So the one provider that fixes recent density cannot supply the
  training era, which rules out the only clean switch (same corpus for
  train and serve) and leaves only train-on-Polygon/serve-on-Finnhub. That
  configuration is rejected: `article_count` and `sentiment_dispersion` are
  provider-defined quantities, and Finnhub's company-news endpoint carries
  no per-article ticker tags at all, so `filter_relevant_articles`'s strict
  rule could not run — the features would measure a different thing at
  serve time than at train time, and 2c's "live trading is the final check"
  would be testing two changed variables at once.
- **A paid Polygon tier does not provide more data** (confirmed by the
  project owner), so that avenue is closed too.

**Decision: Polygon end-to-end.** (Written when 2c was still planned; with 2c
cancelled the deployment half is moot, but the reasoning is kept because any
future live work faces the same choice.) Deployment-era
density is handled per ticker instead of per provider — the 2025+ collapse
is highly non-uniform (NVDA 10.5, AMZN 6.1, TSLA 4.6 held up; META 2.3,
GOOGL 1.5, AAPL 0.9 did not), so restricting live/paper trading to the
tickers whose feed survived is a far smaller distribution shift than
changing corpus, and costs nothing. Caveat carried forward to 2c: a model
trained on the dense era still faces a real train/serve skew even on the
surviving tickers, and that skew should be quantified before any 2c
conclusion is drawn.

**Known, accepted confound on the swing track.** Its train block sits
entirely in the dense era while its validation and test blocks sit in the
thin one (5-day windows there: AAPL 60.1% non-empty, mean 1.4). A null
swing result therefore cannot distinguish "no combined edge" from
"sentiment features degraded between train and validation." This is
recorded in advance, not discovered afterwards: the swing track is being
run with its interpretive ceiling known, as a documented negative-capable
result rather than a conclusion-generating one. Reported fold exclusions
are part of its expected output, not a failure of the run.

---

## 5. Success bar

Same standard as phases 1 and 2a, decided now, per track — not left
qualitative and not "same as before" by reference alone (guardrail 6):

1. **50/50 random** predictor.
2. **"Always predict up"** — the baseline every result in this project has
   had to beat, and hasn't, in either modality alone.
3. **Price-only momentum baseline** and **sentiment-only baseline**
   (whichever of phase 1's/2a's own baselines matches the track) — a
   combined model must beat *both* individually, not just the always-up
   floor, or "combination" isn't actually adding anything over the better
   of its two inputs.

**Classification targets:** positive min-delta over all three baselines
above, across every walk-forward fold — same worst-case-fold-first
discipline as every prior phase. Next-day's realistic ceiling (~52-56%
accuracy) applies if next-day's own always-up rate stays near 50% as it
historically has; swing reuses its own qualitative "hunt for a bug if
spectacular" standard from `phase_2_summary.md` Section 5, for the same
reason stated there (always-up's rate swings too widely by regime for a
fixed accuracy ceiling to transfer).

**Regression targets:** identical IC bar to every prior phase — positive
min-fold IC, realistic **0.02-0.05**, **>0.10** flagged as a leakage
red flag, not a stronger result. Reused as-is; IC doesn't need
recalibrating for a combined feature set any more than it needed
recalibrating across horizons in phase 2a.

**Trial-count discipline (guardrail 3) applies across both architectures
combined, not each counted separately** — 2 architectures × 2 tracks ×
however many targets/models is the real trial count once Section 8's
build is scoped, and must be locked before running, exactly like every
prior phase's grid.

### Locked trial grid: 26 trials

Decided and written down **before a single trial was run**, with both
dataset builders complete and no results in existence. Models are phase 2a's
unchanged: classification = L1 logistic regression + `StandardScaler` and
`XGBClassifier`; regression = Lasso + `StandardScaler` and `XGBRegressor`.

**Architecture A — feature-stacking (18 trials).** Input is
`CombinedDatasetBuilder.stacked_features()`: the track's price features plus
the 6 non-collinear sentiment features.

| Track | Targets | × models | Trials |
|---|---|---|---|
| Next-day | `label_direction`, `label_peer_relative` | 2 | 4 |
| Next-day | `return`, `peer_relative_return`, `overnight_return` | 2 | 6 |
| Swing (h=5) | `label_direction`, `label_peer_relative` | 2 | 4 |
| Swing (h=5) | `return`, `peer_relative_return` | 2 | 4 |

**Architecture B — sentiment-as-filter (8 trials), classification only.**

| Track | Targets | × models | Trials |
|---|---|---|---|
| Next-day | `label_direction`, `label_peer_relative` | 2 | 4 |
| Swing (h=5) | `label_direction`, `label_peer_relative` | 2 | 4 |

**What was excluded from the naive 40, and why it's mechanism and not
convenience:**
- **Architecture B on regression targets (−12).** B's hypothesis is that
  sentiment *confirms or contradicts a direction*. Gating a continuous
  return prediction is not that mechanism — it would require inventing a
  second rule (scale the prediction? zero it?) that no stated hypothesis
  motivates. Testing an unmotivated rule is exactly what guardrail 10 exists
  to prevent.
- **`intraday_return` (−2).** It is the arithmetic complement of
  `overnight_return` within the same day's return, and Section 1's
  hypothesis 1 specifically motivates the *overnight* window as where news
  reaction concentrates. Including the complement adds no hypothesis, only a
  target to shop among (guardrail 9).

**Architecture B's gate rule, locked — one rule, no variants.**
`sign(mean_sentiment)`: if the quant model predicts "up" while
`mean_sentiment < 0`, or "down" while `mean_sentiment > 0`, the prediction is
overridden to "flat"/no-trade; otherwise it passes through unchanged. Chosen
over `recency_weighted_sentiment` (a monotone transform of the same signal)
and over a confidence-gated variant (which would introduce a threshold needing
either arbitrary pre-registration or tuning, and tuning a gate against results
is forbidden). **Any other gate — a different signal, a threshold, a
magnitude requirement — is a NEW trial and must be added to this count, not
substituted into it.**

**Row set: every trial and every baseline is evaluated on the
`has_sentiment` subset.** Architecture A cannot consume a row whose sentiment
half is absent (`stacked_features()` returns None rather than imputing), so
that subset is forced for A — and if the baselines or architecture B ran on a
larger set, the comparison Section 5 demands would be between models measured
on different samples. The excluded fraction is reported per block alongside
results (next-day ~0-5%, swing validation ~5.2% as built). This is what makes
Section 6's third check meaningful rather than nominal.

**Baselines are not trials.** 50/50 random, always-up, price-only momentum
and sentiment-only are reference points run through the same evaluation code
on the same rows, not candidates competing for a win.

**How a winner among 26 gets treated, decided now rather than after seeing
one.** With 26 trials, one clearing a per-trial bar is unremarkable on its
own — that is arithmetic, not pessimism. Any trial that clears Section 5's
bar is **provisional** until it passes the same follow-up phase 2a applied to
next-day trial #10: a regime-concentration check (is the edge confined to one
period?), an IC-plausibility check (>0.10 is a leakage red flag, not a
stronger result), and a bug hunt on the assumption that a spectacular result
is a defect. A phase-2b "win" reported without those checks is not a win.

---

## 6. Verification requirements

Leakage-safety for each individual modality is inherited directly from
phase 1's Section 6 (news/price alignment, timestamp immutability,
settled-session logic) and phase 2a's Section 6 (the price-signal side) —
neither needs re-auditing on its own. What's new to *combining* them:

- [ ] **Reconfirm Polygon's current oldest-reachable date, per ticker.**
  Phase 1's original check (Section 6 there, Step 0) is over a year old
  by now; don't assume it's unchanged. This gates Section 4's date-block
  split and should run first, before anything else in Section 8.
- [x] **Confirm both pipelines resolve "decision date T" identically.**
  **Verified — they agree exactly, for the only form of decision date the
  pipelines actually use** (bare `'YYYY-MM-DD'` trading days from
  `get_trading_days`). The news window's end — which is also
  `SentimentAggregator`'s recency reference — and the price pipeline's "as
  of" instant resolve to the *identical moment*, because both route through
  `MARKET_CLOSE` in the same `MARKET_TZ` object rather than through separate
  offset arithmetic. Checked across both DST transitions (2023-03-15 →
  20:00Z under EDT, 2023-11-06 → 21:00Z under EST): both sides move
  together, which is the case a hardcoded offset on either side would have
  broken. Pinned by `tests/test_pipeline_alignment.py` (8 tests, pure — no
  DB, no network), so a future change to either clock fails loudly instead
  of silently skewing every combined row.

  Three divergences found and documented rather than fixed, none of which
  fire under current use:
  1. **A decision date carrying a time-of-day would desync them in the
     leaky direction.** The news window would end at that time on T while
     the price side steps *back* to T-1's close, so the label would measure
     close(T-1)→close(T) with features containing news published inside that
     window. Decision dates must stay date-only; the test pins this.
  2. **A non-trading decision date desyncs them conservatively.** The news
     window ends Saturday while the price side steps *forward* to Monday's
     session — the row's "decision date" would mean Saturday to one pipeline
     and Monday to the other, dropping weekend and Monday news while using
     Monday's price action. Safe direction, still a mismatch.
  3. **Early-close sessions: both pipelines agree with each other, and both
     are wrong about the market.** `MARKET_CLOSE` is a flat 16:00, but ~3-4
     sessions a year close at 13:00 ET (2023-07-03, day after Thanksgiving,
     Christmas Eve). On those days news published 13:00-16:00 — after the
     real close, and after the price a trade would have filled at — lands in
     that date's feature window. This is genuine look-ahead, inherited from
     phase 1's own timing rather than introduced by 2b, and it affects
     roughly 1.3% of next-day rows. **Handled by exclusion (plan A below),
     not by changing `MARKET_CLOSE`** — see the two plans that follow.

### Early closes: plan A (done, this phase) and plan B (before 2c)

**Plan A — exclude the affected dates. Implemented.**
`config.EARLY_CLOSE_DATES` lists the 9 NYSE half-days in 2b's full range, and
`pipeline/decision_dates.py`'s `phase2b_decision_dates()` filters them out of
both tracks' decision dates. Chosen over fixing `MARKET_CLOSE` because it is
a **filter, not a redefinition**: every surviving row's features stay
bit-for-bit identical to what phase 1 and 2a produce, which matters directly
because Section 5's bar compares a combined model against phase 1's own
sentiment-only baseline. Changing `MARKET_CLOSE` mid-phase would silently
move the basis of a closed phase's published numbers.

Cost measured, not estimated: next-day loses 4 decision dates of 523
(train 271→269, validation 167→166, test 85→84); swing loses 1, and its
validation block still yields 23 distinct dates per fold against the floor
of 20. Nothing is put at risk by the exclusion.

Two implementation details that are easy to get wrong, both pinned by tests
in `tests/test_pipeline_alignment.py`:
- **Spacing before exclusion.** Spacing is positional (`dates[::horizon]`),
  so dropping a half-day from the underlying calendar *first* would shift
  every later decision date and change the whole sample instead of removing
  one contaminated row.
- **One shared spaced calendar across blocks.** Spacing is anchored at the
  track's range start, not each block's, so validation's first decision date
  sits a full horizon after train's last (verified: 5 sessions at both block
  boundaries). Restarting the phase per block would place them 1 session
  apart and leave `QuantModelSearch`'s embargo to paper over a sampling grid
  that was simply built wrong.

The date list is **generated, not hand-written** (exchange_calendars 4.13.2,
XNYS). Not pedantry: the rules have edge cases easy to get confidently wrong
— 2026-07-03 is *not* an early close because July 4 falls on a Saturday that
year (full holiday), and 2022-12-23 is not one either. The library is not a
runtime dependency; the generated list is baked into config.
**Regenerate when the range extends past 2026-08-13.**

**Plan B — make market close per-date. DEFERRED INDEFINITELY: its driver was
2c, which is cancelled (Section 11).**

*Update after 2c's cancellation.* Plan B was sequenced "before 2c" because
live execution is where a flat 16:00 stops being a data-hygiene detail and
starts misstating when an order can fill. With no live execution planned, that
driver is gone and plan B is now optional cleanup rather than a prerequisite:
plan A's exclusion already removes the contaminated rows from any backtest, at
a measured cost of 4 next-day and 1 swing decision dates. It is retained below
as written, because anyone resuming live work needs it and needs the reasoning
— but it should not be done "for tidiness" ahead of the open items in
Section 11, and doing it would invalidate exact reproduction of phase 1's and
2a's numbers for no current benefit.

The original reasoning, unchanged:
The real fix: replace `prices/labels.py`'s flat `MARKET_CLOSE = time(16, 0)`
with a per-session lookup, so `_to_market_dt`, `_session_close_dt` and
`build_polygon_window_bounds` all resolve a half-day to 13:00 ET and the news
window stops at the real close instead of three hours past it.

Sequenced after 2b deliberately, for three reasons:
1. **It changes feature values on those dates**, so phase 1's and 2a's
   published numbers would no longer reproduce exactly. Doing it between
   phases, with a deliberate re-run to confirm the conclusions still hold, is
   honest; doing it mid-phase is not.
2. **2c is where it actually bites.** In a backtest the ambiguous days can
   simply be skipped (plan A). In live or paper trading the flat 16:00
   misstates *when an order can fill*, which exclusion cannot paper over —
   you cannot skip a day you are holding a position through.
3. **The blast radius is wide**: every price signal routes through
   `_to_market_dt`, so this wants its own change with its own test pass, not
   a footnote inside a modelling phase.

Concrete steps when it is done: add `exchange_calendars` to
`requirements.txt`; introduce a `session_close(date)` helper and route
`MARKET_CLOSE`'s call sites through it; keep the flat 16:00 as the fallback
for dates outside the calendar's range; re-run phase 1's and phase 2a's
headline results to confirm the ~1.3% of changed rows moves nothing; then
retire `config.EARLY_CLOSE_DATES` and its filter, since exclusion stops being
necessary once the clock is correct.
  Phase 1's news-timing logic and phase 2a's price-timing logic were each
  built and verified independently, against their own data — nothing
  before now required them to agree with each other on the same calendar
  date. A subtle timezone/market-close-boundary mismatch between the two
  would be a new leakage vector neither pipeline's own verification would
  have caught alone (the same class of risk guardrail 14 already flags
  for cross-sectional pooling, here between two *pipelines* instead of
  between tickers).
- [ ] Run "always predict up," the momentum baseline, and the sentiment-
  only baseline through the *same* evaluation code used for the combined
  model, on the same validation dates — confirm each still scores in its
  already-known range before trusting the combined model's own number
  (mirrors phase 1's Phase 3 verification exactly).
- [ ] Sample-size sanity: phase 1's own multi-stock pooling session
  already found that "a pooled validation set's effective sample size is
  closer to its distinct-date count than its raw row count" — the same
  lesson phase 2a's long-horizon feature builder re-discovered the hard
  way. `QuantModelSearch`'s `min_samples_per_fold` floor already checks
  distinct dates, not rows (fixed in phase 2a) — confirm this still holds
  once rows also carry sentiment features, not just quant ones.

---

## 7a. Results — 26/26 trials run, 0 cleared

All 26 pre-registered trials ran on validation only; the sealed test blocks
were never built (`scripts/build_phase2b_datasets.py` constructs train and
validation exclusively). Datasets: next-day 3,045 rows / 99.1% with
sentiment; swing 1,232 rows / 97.9%. Full per-fold output in
`data/results/phase2b_trial_results.json`.

**Nothing cleared the bar. Combining the two modalities did not find an edge
that neither found alone.** This is the third consecutive negative result in
this project (phase 1: no sentiment edge; phase 2a: no quant edge across 93
trials; phase 2b: no combined edge across 26), and it is reported the same way
the other two were.

Best classification results, all still short of always-up on the worst fold:
next-day architecture A peaked at 0.4948 min-fold accuracy (−0.0586 vs
always-up); swing architecture A reached 0.5820 (−0.0252 vs always-up) while
beating momentum (+0.0574) and sentiment-only (+0.0588) — beating two of three
baselines is explicitly not the bar (guardrail 17). Regression: every
XGBoost arm had a negative min-fold IC.

**Three findings that matter more than the headline:**

1. **Architecture B is mathematically identical to the sentiment-only
   baseline, and could never have cleared the bar.** Every one of its 8
   trials scored *exactly* +0.0000 against sentiment-only, on all 23 folds,
   to floating-point equality. The reason is structural: the gate keeps a
   prediction only when it agrees with `sign(mean_sentiment)`, so every
   surviving prediction *is* `sign(mean_sentiment)` — the sentiment-only
   baseline restricted to a subset. Section 5 requires beating that baseline,
   so 8 of the 26 trials were incapable of passing by construction. **This is
   a flaw in the pre-registered gate rule, not in the code**, and it was
   invisible on paper: "sentiment confirms the quant prediction" sounds like
   a combination, but confirmation-filtering cannot produce a prediction the
   confirming signal wouldn't have made alone. A future filter architecture
   has to let the quant model's prediction survive *disagreement* in some
   form (e.g. sizing, or gating on confidence rather than sign) to be a
   distinct predictor at all.

2. **The gate does help against the *quant* model, but only on next-day, and
   not enough.** Gated vs ungated accuracy on the same traded rows: next-day
   +0.020 to +0.039 (at 39-59% coverage), swing −0.013 to −0.022. So on
   next-day, sentiment agreement does identify a subset where the price model
   is more accurate — the mechanism hypothesised in Section 1 is faintly
   visible — but the resulting predictor is still below always-up, and by
   finding 1 it is not adding anything over sentiment alone.

3. **All 5 Lasso regression arms were degenerate, not negative.** `Lasso()`
   at its default `alpha=1.0` on standardised features against daily returns
   (~0.01 scale) shrinks every coefficient to zero, producing a constant
   prediction and an undefined IC — reported as `degenerate`, not as a null.
   Two of them initially surfaced as "CLEARS" on a min-fold IC of ~5e-18,
   pure floating-point noise from that constant; the verdict logic now
   rejects any trial with a non-computable fold. **The alpha was not
   changed**: phase 2a locked `Lasso()` defaults (its decision C) and tuning
   a model after seeing results is precisely what the guardrails forbid.
   Note this implies phase 2a's own Lasso arms were degenerate too — worth
   confirming there rather than assuming. Re-running these 5 with a
   calibrated alpha would be 5 NEW trials requiring their own
   pre-registration.

**Trial count: 26 run, 26 recorded, 0 excluded from reporting.** One swing
architecture-B fold was dropped by the sample floor (below 20 distinct dates
post-gating) and is reported as such rather than silently averaged away.

---

## 7b. Event study — the finding that makes all three nulls interpretable

Run after 2b closed, because 2b's null was uninformative on its own: only 13
of its 26 trials were capable of a signal, and those had ~55 distinct dates
per fold against a 6.7pp standard error — a design that returns a null whether
or not an edge exists. `scripts/news_event_study.py` (design pre-registered in
its docstring before the first run) asks the prior question directly, on the
mechanism's own terms, with an estimator that keeps the information the
classifiers threw away: the continuous return, no always-up baseline to
out-run, and events aligned on publication time instead of averaged across a
2-day window.

It separates two failure modes phases 1, 2a and 2b could not tell apart.

**Q1 — validity (not tradeable): sentiment vs the overnight move CONTAINING
the article.** 13,159 after-hours events over 3,917 ticker-days, sealed blocks
and early closes excluded.

| View | Pearson | 95% CI | p |
|---|---|---|---|
| Event-level | **+0.0576** | [+0.0405, +0.0746] | 3.9e-11 |
| Clustered by ticker-day | **+0.0385** | [+0.0072, +0.0697] | 0.016 |

Positive-sentiment articles sit against a +0.188% overnight move, negative
ones −0.057% — a **24.5 bp** difference. Top-minus-bottom sentiment quintile
spread +0.43% event-level, +0.21% clustered. The CI excludes zero even under
the conservative clustered estimate.

**Q2 — predictive (tradeable): same articles, same scores, measured
`open -> close`, strictly after the first moment a trade could have filled.**

| View | Pearson | 95% CI | p |
|---|---|---|---|
| Event-level | +0.0062 | [−0.0109, +0.0233] | 0.48 |
| Clustered | −0.0059 | [−0.0372, +0.0254] | 0.71 |

Positive vs negative mean return: **+0.00010** (one basis point). Quintile
spread **+0.00000**. Intraday-published articles agree (+0.0013, p=0.93).

### The conclusion

**The sentiment signal is real, and it is fully priced by the opening bell.**

That one sentence explains every null in this project. Phase 1 found no
sentiment edge, 2a no quant edge, 2b no combined edge — not because the
sentiment measurement was broken, and not because the pipeline was wrong, but
because the information is genuinely present and genuinely gone by the time a
daily-close strategy can act. The 24.5 bp lives entirely inside the window
that contains the article.

This is a far stronger negative than 2b produced. The 95% CI bounds the
tradeable relationship at roughly +0.025 correlation — the bottom edge of the
0.02-0.05 band Section 5 pre-registered as realistic. It does not prove
exactly zero; it excludes everything the project was looking for.

**Caveat recorded against Q1, not left to flatter it.** Part of that
correlation is reporting rather than anticipation: an article headlined "X
beats earnings" published at 6am describes a move the pre-market has already
made, and FinBERT scores the description. So Q1 is weaker evidence of
"sentiment anticipates impact" than its p-value suggests. What it establishes
solidly — which is what was needed — is that the scores track genuine
price-relevant events rather than noise.

**What follows from it.** Not another daily-close model. This result is what
cancelled phase 2c (Section 11): paper trading exists to check a validated
candidate against reality, and there is no candidate — nothing cleared
validation, and the one signal the project can measure is spent before the
opening bell, which is the moment a daily strategy would act. Section 10
covers the one expansion that attacks this finding rather than restating it;
Section 11 lists everything else still open.

---

## 7. What's implemented so far

**Built for phase 2b so far** (Section 8 steps 1-3 complete; the data
gathering step 4 depends on is done):

- **`scripts/verify_news_history_depth.py`** — one Polygon request per
  ticker (ascending sort, so the oldest reachable article comes back in a
  single call rather than a binary search over windows) reporting
  oldest-reachable date per ticker. Deliberately does *not* go through
  `PolygonNewsClient`: its `record_fetch()` would stamp a decades-wide
  window into the coverage ledger, after which multi mode would treat that
  whole span as fetched. Writes nothing to `pipeline.db`.
- **`scripts/verify_news_density.py`** — the same shape of probe, but
  measuring what actually matters: the fraction of trading days whose news
  window is non-empty *after* `dedupe_articles` + `filter_relevant_articles`,
  using the production window functions so a "day" means what it means in a
  real run. Handles page saturation by sorting ascending and refusing to
  score days whose window extends past the last observed article. Its
  closing guidance records the lesson that year-level cells are a screening
  tool only — coverage ramps steeply enough inside one year (META 2022: 1
  relevant article in January, ~350 raw/month by July) that a yearly
  fraction averages an unusable start against a usable end and names
  neither.
- **`scripts/backfill_phase2b_articles.py`** — the fetch driver. Month-
  aligned chunks with shared boundary dates (so the ledger merges them
  instead of leaving 8-hour gaps), ledger-checked for resumability, paced on
  *requests actually made* rather than chunks (a dense month paginates
  internally and each page is its own request), with 429 backoff. **Run
  complete: 158 requests, 41,772 article rows, 0 failures, 0 unfetched
  ticker-months across 2022-07-01..2026-08-13 for all seven tickers.** 192
  of the 350 ticker-months were already covered by phase 1's fetches.
- **`scripts/report_article_coverage.py`** — the same density calculation
  reading `pipeline.db` instead of HTTP, so the coverage map is free to
  recompute and can be run at any lookback (`--lookback 5/10/20`) and chunk
  width. This is what produced Section 4's regime findings.
- **`SentimentAggregator`'s recency half-life is fixed** (Section 8 step 3).
  `RECENCY_HALF_LIFE_HOURS = 24.0` is now the fallback, with
  `recency_half_life_hours(lookback_days)` deriving it as half the lookback.
  Two properties made that specific fraction the right one rather than a
  tuned choice: it reproduces the locked 24.0 *exactly* at the 2-day
  next-day window (so no phase 1 or 2a result moves — there is a test
  asserting precisely this), and it makes the weight at the far edge of the
  window invariant across lookbacks (an article a full lookback old always
  weighs 0.25), so `recency_weighted_sentiment` means the same thing on both
  tracks. It is a per-*call* argument on `aggregate()`, not a constructor
  one, because `GridSearchRunner` mutates `config.LOOKBACK_DAYS` mid-run
  while a `DatasetBuilder` holds one aggregator for its lifetime — a
  half-life fixed at construction would silently keep the pre-sweep value.

**Noted for whoever revisits phase 1's lookback sweep:** that sweep
(`[1, 2, 3, 5, 7]`) was run under a *fixed* 24-hour half-life, so it varied
window length while holding decay constant — longer windows were penalized
twice over. The locked 2-day choice is unchanged bit-for-bit, but the
comparison that selected it is not reproducible under the scaled rule, and
re-running it would be a fresh set of trials under guardrail 3, not a free
re-check. Out of scope for 2b.

**Sentiment model for this phase:** `ProsusAI/finbert`, phase 1's locked
choice (its Section 3). The fine-tuned checkpoint
(`models/finbert-finetuned-sentiment`) exists in the score cache and is a
better *classifier*, but phase 1 already found it didn't help downstream —
not reopened here.

What already exists and is expected to be reused, not rebuilt:

- **From phase 1**: `PolygonNewsClient`, FinBERT scoring
  (`pipeline/sentiment.py` or equivalent), `pipeline/dedup.py`,
  `pipeline/relevance.py`, `SentimentAggregator` (locked 2-day window,
  `RECENCY_HALF_LIFE_HOURS=24.0`), already fetched/scored/aggregated for
  all seven Big-Seven tickers (phase 1's multi-stock-expansion session) —
  **correcting an earlier, imprecise note in `phase_2_summary.md`**: this
  data already covers all seven tickers, not just AAPL.
- **From phase 2a**: `QuantFeatureBuilder`, `SwingFeatureBuilder`,
  `QuantDatasetBuilder`, `SwingDatasetBuilder`, `QuantModelSearch`,
  `SpacedSignalSearch`, all the locked deadbands (`config.DEADBAND`,
  `PEER_RELATIVE_DEADBAND`, `SWING_DEADBAND`, `SWING_PEER_RELATIVE_DEADBAND`),
  `PHASE2_DATE_BLOCKS` (superseded for this phase's own split, Section 4,
  but the pattern it established is reused).

---

## 8. Immediate next steps, in order

1. ~~**Reconfirm Polygon's oldest-reachable date per ticker**~~ **DONE** —
   `scripts/verify_news_history_depth.py`. Depth reaches 2016-2018 per
   ticker, deeper than phase 1 recorded, and it turned out not to be the
   binding question (Section 4).
2. ~~**Lock 2b's own date-block split**~~ **DONE** — density, not depth,
   set the floor. Two splits, one per track, in `config` (Section 4).
3. ~~**Fix `SentimentAggregator`'s recency half-life**~~ **DONE** —
   `recency_half_life_hours(lookback_days)`, half the lookback, which
   reproduces the locked 24.0 exactly at the 2-day window so no prior
   result moves (Section 7). No separate re-aggregation pass was needed:
   aggregation happens inside the dataset build, which is new code.
4. ~~**Build the combined dataset builder** for next-day~~ **DONE** —
   `pipeline/combined_dataset.py`.
5. ~~**Build the combined dataset builder** for swing~~ **DONE** — it
   required no second implementation; swing is a configuration of the same
   layer (`build_swing_dataset`), which is what Section 2 anticipated.
6. ~~**Decide and lock the exact trial grid**~~ **DONE — 26 trials**,
   enumerated in Section 5, locked before any trial was run.
7. **Run, report honestly** — win or lose, same discipline as 93/93
   trials in phase 2a. ← **next**
8. **Sealed test block stays untouched** until a candidate is locked from
   validation alone — no exceptions, not even to "just check."

Two verification steps also completed alongside the above (Section 6): both
pipelines were confirmed to resolve decision date T to the identical
instant, and the early-close leakage that check uncovered is handled by
excluding those 9 sessions (plan A), with the real per-date-close fix
(plan B) sequenced before 2c.

Out of scope for this phase: 2c's paper-trading mechanics (cancelled outright
after step 7's result — Section 11), long-horizon
sentiment (Section 1), and rebuilding either upstream pipeline beyond the
one fix in step 3.

---

## 9. Non-negotiable guardrails (apply at every step above)

**Carried over from phase 1's Section 9 and phase 2a's Section 9,
unchanged** — both full guardrail sets apply here exactly as written
there (no-look-ahead leakage; never tune against the sealed test block;
walk-forward over single-split; unexpectedly great results get a bug hunt,
not a celebration; horizon-driven embargo; per-track sealed test blocks,
independent decisions on a shared calendar (clarified in
`phase_2_summary.md` Section 9, guardrail 2); trial-counting across
everything combined; regularization over manual testing; no target-
shopping; each track's own pre-registered numeric bar; realistic-
expectation calibration for return metrics too; distinct-date sample
floors, not raw row counts; regime-concentration checks; hypothesis-first,
enforced retroactively; transaction costs eventually matter; record every
trial, win or lose; live/paper trading remains the final check;
cross-sectional pool averages computed fresh per date, never globally).

**New to this phase, since it's the first to combine two independently-
built pipelines:**

15. **Two pipelines' own "decision time T" logic must be verified to
    agree, not assumed to.** Phase 1's news-timing resolution and phase
    2a's price-timing resolution were each built and leakage-audited
    against their own data alone — nothing before this phase required
    them to resolve the *same* calendar date identically. A silent
    mismatch here (e.g. a timezone or market-close-boundary
    inconsistency) would be a new leakage vector distinct from anything
    either pipeline's own verification checked for (Section 6).
16. **Sentiment's shorter history caps this phase's usable date range —
    never let it silently expand to quant's longer one.** Phase 2a's
    train block spans back to 2012; Polygon's tier reaches back roughly
    5 years. The combined dataset's train/validation window must be sized
    to whichever modality's coverage is shorter (Section 4), not to
    whichever is more convenient to reuse from phase 2a's existing config.
17. **"Combination" must beat both individual baselines, not just
    always-up.** A model matching the better of its own two inputs isn't
    evidence combination helped — Section 5's bar requires beating the
    momentum-only *and* sentiment-only baselines, not just the shared
    always-up floor both prior phases already used.

---

## 10. Would a wider stock universe be a suitable next phase?

Raised after Section 7b's result. Assessed here rather than answered
off-hand, because the naive version of the argument is wrong in a way this
project has already learned once.

**The naive case fails: more stocks is not more statistical power.** The
binding constraint measured in phase 2b was *distinct dates*, not rows —
which is exactly why `min_samples_per_fold` counts dates and guardrail 8
exists. Going from 7 tickers to 100 adds rows on the *same* dates, and
same-date rows are correlated through market-wide moves. It would multiply
the row count by ~14 and the effective sample size by far less. Anyone
proposing the expansion on "more data" grounds is re-making the mistake the
long-horizon feature builder already made once.

**The real case is a mechanism, and it is a good one.** Section 7b found that
sentiment is real but priced by the open *for the seven most-covered stocks
on earth*. The obvious next hypothesis is that the speed of incorporation is
a function of attention: a company followed by thousands of participants and
dozens of analysts prices a headline in seconds, while a lightly-covered
mid-cap may not. That predicts something specific and falsifiable — **Q2's
tradeable correlation should be ~0 for mega-caps and positive for
low-coverage names** — and it is testable with the event-study machinery
already built, no new modelling required.

**The tension that decides it, and it is measurable up front.** The stocks
where the mechanism should be strongest are the stocks with the least news
data. Polygon's coverage for AAPL had already collapsed to ~0.9 relevant
articles per 2-day window by 2025; for a $2B company it may be near zero.
Phase 2b's central lesson was that *reachable is not usable* — depth said
2016, density said 2022-07. The same check applies here and is cheap:
`scripts/verify_news_density.py` already does it, and a sample of 20-30
candidates across coverage tiers would cost ~30 API calls and settle
feasibility before any commitment.

**Two costs to size honestly before starting:**
- **Fetching.** 7 tickers × 50 months took 350 requests and ~40 minutes at
  the 5/min limit. 100 tickers is ~5,000 requests (~17 hours of paced
  fetching); 500 is several days. Feasible unattended, but it is the pole.
- **Survivorship bias, which gets worse not better.** The Big Seven were
  selected *because* they won — the current universe is already biased. Any
  expansion must use a **point-in-time** constituent list (index membership
  as of each date, including names later delisted or removed), or it will
  bake in a stronger version of the same flaw while appearing more rigorous
  for being broader.

**If it is done, the order should be inverted from phases 1-2b.** Those built
a model first and learned what the data could support afterwards. Section
7b's event study answered more in one run than 26 walk-forward trials did, at
a fraction of the effort. A universe-expansion phase should be:
density feasibility probe → event study across coverage tiers → and only
build a model if Q2 is positive somewhere.

**Verdict: suitable, conditionally.** It is the correct next hypothesis given
7b, and the only one that attacks the finding rather than restating it. It is
not worth starting until the density probe shows the low-coverage tier
actually has news to score — and if it does not, that is itself the answer,
for the same reason and by the same measurement that set 2b's start date.

---

## 11. Phase 2c — cancelled — and what remains open

### Phase 2c (paper trading via Alpaca) is cancelled

**Reason: there is nothing to trade.** Paper trading exists in this project's
plan as the final check on a candidate locked from validation (guardrail 13 in
`phase_2_summary.md`). Across three phases — phase 1's sentiment models, phase
2a's 93 quant trials, phase 2b's 26 combined trials — no candidate was ever
locked. 2c was always conditional on one existing, and the condition was never
met.

**And Section 7b explains why it would not have helped to try anyway.** The
one relationship this project can measure between news and price (+0.0385
clustered correlation, 24.5 bp between positive and negative sentiment) lives
entirely inside the overnight window *containing* the article, and is gone by
the open: the tradeable correlation is +0.006 event-level, −0.006 clustered,
with a quintile spread of +0.00000. A paper-trading harness acting at daily
open or close would be executing on a signal already bounded above at ~0.025
correlation — below transaction costs, before any implementation detail.
Building the harness would have measured the harness, not the strategy.

**What this cancels, concretely:** the Alpaca integration, the live/paper
execution loop, and plan B's per-date market close (Section 6), whose only
real driver was live execution timing.

**What it does not cancel:** the guardrail itself. "Live/paper trading is the
final, strongest check" stays true and stays in force — this project simply
never produced anything worth putting through it. If a future phase does, 2c
should be revived, not skipped.

### Open work, in the order it is worth doing

1. ~~**Density feasibility probe for a wider universe**~~ **DONE — the
   expansion is not feasible. See Section 10's verdict.** 24 tickers across
   four coverage tiers, June 2025, 24 requests. Polygon's coverage turns out
   to be concentrated on a handful of tech mega-caps and essentially absent
   everywhere else: JPM returned 16 raw articles for the whole month, P&G,
   Goldman Sachs and Lowe's returned **zero**, and the mid- and small-cap
   tiers averaged well under one relevant article per month. The hypothesis
   that lightly-covered names might price news more slowly cannot be tested
   on this data source, because those names have no news in it to score.
2. ~~**Audit phase 2a's Lasso arms**~~ **DONE — and it found more than
   expected.** Confirmed: 8 of phase 2a's regression trials were degenerate
   (0 of 16 Lasso coefficients non-zero, every prediction equal to the
   training mean). But the audit also found **32 further trials that
   evaluated zero folds** — every fold below the distinct-date floor,
   including *all 24* long-horizon model-search trials. Of 60 model-search
   trials across 2a's three tracks, **20 (33%) produced a usable number**.
   The conclusion there is unchanged (nothing hides a positive; both failure
   modes are non-measurements), but the evidence is materially weaker than
   "93 trials" implies. Recorded in `phase_2_summary.md`'s audit section.
3. **Event-time work inside the overnight window**, if the data ever exists.
   Section 7b localised the entire measurable effect to
   close -> open. Testing whether any part of it is capturable needs
   pre-market/intraday execution data — quotes or minute bars — that this
   project does not have and Polygon's tier does not provide. Listed for
   completeness, not as a plan.
4. **Re-running the 5 degenerate Lasso trials with a calibrated alpha.**
   Low value: XGBoost already covered those same targets and returned
   negative min-fold ICs. Would be 5 NEW trials under guardrail 3, needing
   their own pre-registration.

### Deliberately not on the list

- **More architecture variants on daily rows.** The fixed version of
  architecture B, other gate rules, other feature subsets. All cheap, all
  well-motivated-sounding, and all fated to return uninterpretable nulls
  against ~55 distinct dates per fold and a 6.7pp standard error (Section 7a).
  The power problem has to be fixed first or not at all.
- **Deeper models.** Nothing in three phases suggests the bottleneck is model
  capacity; Section 7b suggests it is that the information is already priced.

---

## 12. Universe-expansion probe — result: not feasible, project complete

Section 10 said the expansion was worth doing only if a density probe showed
the low-coverage tier had news to score, and that if it did not, "that is the
answer". The probe was run: 24 tickers across four coverage tiers, one month
(2025-06), 24 requests, `scripts/verify_news_density.py`.

Relevant articles per month, after dedup and phase 1's strict relevance rule:

| Tier | Tickers | Raw articles/month | Non-empty 2-day windows |
|---|---|---|---|
| Mega-cap non-tech | JPM 16, WMT 18, XOM 13, JNJ 9, **PG 0**, HD 5 | 0-18 | 0-53% |
| Large-cap | ADBE, NKE, CAT, TGT 5-20; **GS 0, LOW 0** | 0-20 | 0-68% |
| Mid-cap | ETSY 2, CROX 2, FIVE 5, WING 2; **YETI 0, PLNT 0** | 0-5 | 0-16% |
| Small-cap | UFPT 2, CALM 1; **HELE 0, WDFC 0, LNN 0, JBSS 0** | 0-2 | 0-16% |

For comparison, AAPL in a comparable month: 232 raw articles.

**The finding is not "small caps are thin" — it is that Polygon's coverage is
concentrated on a handful of tech mega-caps and is close to absent
everywhere else.** JPMorgan, Procter & Gamble, Goldman Sachs and Home Depot
are among the largest companies in the world, and Polygon's news feed carries
0-18 articles a month on them against AAPL's 232. This is a property of the
data source, not of the market's attention: these companies are covered
exhaustively by the financial press. Polygon simply does not carry it at this
tier.

**Consequence: the expansion hypothesis cannot be tested here.** Section 10's
mechanism — that lightly-covered names may price news more slowly, so Q2's
tradeable correlation might be positive where it is zero for mega-caps — is a
good hypothesis and remains untested. It cannot be tested on this data source,
because the names it concerns have no news in it. A different provider with
genuine breadth would be a prerequisite, and Section 4's provider evaluation
already found none among the tiers available to this project.

**This closes the project's open work.** Every item Section 11 listed is now
resolved or ruled out:
- the universe expansion — not feasible (this section);
- the 2a Lasso audit — done, and it found 40 of 60 model-search trials
  produced no measurement (`phase_2_summary.md`'s audit section);
- overnight-window event-time work — needs intraday execution data this
  project's data sources do not provide;
- the calibrated-alpha reruns — low value, since XGBoost already covered those
  targets and returned negative min-fold ICs.

**Final position.** Three phases, no tradeable edge, and one clean mechanistic
explanation for why: news sentiment is real and measurable — it moves with the
overnight session containing the article, 24.5 bp between positive and
negative — and it is fully priced by the opening bell (Section 7b). The
project's output is that finding, the negative results supporting it, and a
leakage-audited pipeline that produced them under pre-registered discipline.
Both are worth more than a fourth null would have been.
