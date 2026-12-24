# Pre-registration: Pragyam's Trend Reversal in VAAYDO's book

Written 24 Dec 2026, before T was computed against VAAYDO's returns or book. Changes after this point are listed at
the bottom with the reason.

## The style, exactly as Pragyam defines it (thebullishvalue/Pragyam, nco.py, `anumaan_trend`, `trend_reversal_weights`)

T, Anumaan's trend tape: for each stock, the mean of its 63-, 126- and 252-session log moves, each divided by
σ̂·√horizon, where σ̂ = √(0.25·EMA₅ + 0.40·EMA₂₂ + 0.35·EMA₂₅₂) of squared daily log returns (undefined for the first
252 sessions). Trend Reversal holds the names with T furthest **below** the universe's average. Pragyam's own
research (CHANGELOG, research/tape_atlas2.py, vyapti_exit.py, sip_four.py): an edge on washout purchases **held for
years**; behind the other styles on round trips of 36-82 days, on monthly rebalancing and over one year. VAAYDO holds
futures about 11 sessions, long and short, so the prior is against it: this test is whether it transfers anyway.

Prices: VAAYDO's shipped daily closes (data/history.parquet: every F&O stock, Nov 2019 on), known at each close.

## Variants (all inside VAAYDO's book: same bands 5% / 15%, stops, rolls, bans, one lot each)

| | The ranking the book trades |
|---|---|
| V0 | VAAYDO's score (the live book) |
| R1 | **Trend Reversal alone:** rank by −T (long the weakest trends, short the strongest), smoothed 10 sessions like the score |
| R2 | **Combined:** the equal-weight average of the score's percentile and −T's percentile |
| R3 | **Agreement filter:** the live book, but a new long only if the stock's T is below the day's average, a new short only if above |

Also reported, not tested for adoption: the IC of −T against the 10- and 63-session futures return (market-neutral,
volatility-scaled), to show where on the horizon it carries information.

## Split and pass rule (the standard of docs/PREREGISTRATION_EXECUTION.md)

* **Discovery: Jul 2024 – Dec 2025. Holdout: 2026 (to 22 Dec)**, once, only for a discovery pass.
* One-lot net daily returns. **Passes discovery:** Sharpe ≥ V0's + 0.10 and the daily difference positive with
  block-bootstrap p < 0.10 (10-session blocks). **Passes holdout:** net return not below V0's.
* **Before any adoption**, a pass must also hold on Nov 2020 – Jun 2024 (the long record's book, rebuilt from NSE's
  archives): return not below V0's and Sharpe not lower. Three variants: a single pass is moderate evidence.

## Changes after registration

(none)
