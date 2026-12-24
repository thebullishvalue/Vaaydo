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

## Result (24 Dec 2026): Trend Reversal does not beat VAAYDO's book. Nothing changes.

T reproduces Pragyam's `anumaan_trend` exactly (RELIANCE, 30 Jun 2026: −0.995885 both); the research simulator
without a gate reproduces the live book exactly.

| | Discovery Jul 2024 – Dec 2025: Sharpe (return / yr), net long | Holdout 2026 |
|---|---|---|
| V0, VAAYDO's score | 1.28 (7.6%), +16% | 0.22 (+1.4% / yr) |
| R1, Trend Reversal alone | 0.37 (4.0%), −23%: fails (−0.92) | not computed |
| R2, combined with the score | 1.57 (11.3%), −13%: fails (+0.29, p 0.257) | not computed |
| R3, entries only where T agrees | 1.57 (12.8%), −10%: passes (+0.29, p 0.092) | **−0.62 (−5.5% / yr): fails** |

Where T carries information (IC of −T against the market-neutral, volatility-scaled futures return, chained across
rolls; reported, not tested): 10 sessions +0.003 (t 0.1) and −0.021 (t −0.8) in 2024–25 and 2026; 63 sessions
+0.027 (t 0.4) and +0.014 (t 0.4); 126 sessions +0.014 (t 0.2) and +0.040 (t 1.8). Its information builds with the
holding period, as Pragyam's research found (an edge held for years, none over one year or on 36–82-day round trips).
VAAYDO's book holds about 11 sessions, where T says nothing. R3's discovery pass was the 2024–25 market, not T: in
2026 the same filter lost 5.5% a year. Trend Reversal stays a long-horizon accumulation style in Pragyam.
