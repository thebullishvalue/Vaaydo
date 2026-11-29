# Pre-registration: VAAYDO entries alongside Vyapti's NIFTY 500 breadth

Written 29 Nov 2026, after building Vyapti's NIFTY 500 reading and before running the book with it. Changes
after this point are listed at the bottom with the reason.

## Question

Does the F&O Stocks book earn more if a new entry is taken only when Vyapti's NIFTY 500 breadth agrees with it?

## Breadth

Vyapti's own pipeline (thebullishvalue/Vyapti, breadth/indicators.py, unchanged): NIFTY 500, current constituents,
Yahoo daily closes (499 of 501 printed), known at each session's close. Readings: **Zone** (Relative Breadth
< 0.40 oversold, > 0.50 overbought), **Direction** (Custom vs Relative Breadth: improving / deteriorating),
**Momentum** (Relative A/D Ratio, 3-session mean: positive / negative), **Breadth trend** (A/D line vs its
50-session average: rising / falling). Caveat: current constituents, so earlier sessions lean slightly to survivors.

## Variants (new entries only; open positions, exits, stops and rolls are untouched)

| | A new LONG is taken only when | A new SHORT is taken only when |
|---|---|---|
| V0 | always (the live book) | always |
| V1 zone | breadth is not OVERBOUGHT | breadth is not OVERSOLD |
| V2 direction | IMPROVING | DETERIORATING |
| V3 trend | RISING | FALLING |
| V4 momentum | POSITIVE | NEGATIVE |

A blocked entry is skipped that day and taken on a later day if the signal still holds and breadth then agrees
(the book's ordinary membership rule). The reading of day t gates the entry decided at t's close (filled at t+1's open).

## Split and pass rule (the execution standard, docs/PREREGISTRATION_EXECUTION.md)

* **Discovery: 8 Jul 2024 – 31 Dec 2025. Holdout: 1 Jan – 20 Nov 2026**, computed once, only for a discovery pass.
* One-lot book, daily net return. **Passes discovery:** Sharpe at least 0.10 above V0's, and the daily difference
  positive with block-bootstrap p < 0.10 (10-session blocks). **Passes holdout:** the variant's net return is not
  below V0's. Net long exposure is reported beside each: a gate that only tilts the book long in a rising market
  is a market bet, not an improvement.
* Four variants: a single pass is moderate evidence. A variant that passes both is proposed to you, not shipped.

## Changes after registration

**29 Nov 2026, after V1 passed discovery and holdout, before this was computed:** a third, earlier period is added
as a confirmation for **V1 only**: **Jan 2019 – Jun 2024**, the long track record's book (scripts/track_record.py,
same rules), with Vyapti's NIFTY 500 reading built the same way back to 2018 (current constituents, so the
survivorship caveat is stronger here). V1 is confirmed there if its net return is not below V0's and its Sharpe is
not lower. Reported whatever it shows.

## Result (29 Nov 2026): V1 passes 2024–26 but **fails the 2019–24 confirmation**. Not adopted.

| | V0 live | V1 zone | V2 direction | V3 trend | V4 momentum |
|---|---|---|---|---|---|
| Discovery Jul 2024 – Dec 2025: Sharpe | 1.29 | **1.90** (+0.60, p 0.059) | 0.36 | 0.84 | 0.98 |
| return / yr | 7.7% | 13.1% | 2.7% | 11.6% | 6.4% |
| net long | +16% | +6% | +16% | −14% | +14% |
| Holdout 2026: Sharpe / return a year | 0.19 / 1.2% | **0.41 / 2.8%** (passes) | | | |
| **Confirmation Jan 2019 – Jun 2024: Sharpe** | **0.87** | **0.04** (fails) | | | |
| return / yr, worst drawdown | 7.9%, −14.2% | 0.4%, −32.4% | | | |

By year 2019–24, V0 / V1: 2019 +11.8% / +16.0%, 2020 +15.5% / **−16.4%**, 2021 +15.6% / +13.2%, 2022 +6.7% / +4.9%,
2023 −1.6% / **−11.2%**, 2024 H1 −4.5% / −3.4%. (V0 here reproduces data/track_record.parquet exactly.)

Reading: blocking new longs while NIFTY 500 breadth is overbought helped in 2024–26, a stretch when overbought
breadth preceded weakness; over 2019–24, a longer and more varied record (including 2020's rebound, when breadth
was overbought for months), the same rule cut the book's return from 7.9% to 0.4% a year and doubled its drawdown.
A rule that works only in the period it was found in is the classic false discovery. The survivorship caveat is
stronger before 2024, but a fall from 0.87 to 0.04 Sharpe is far beyond what it could explain.

V2–V4 failed discovery. **VAAYDO's entries are unchanged.**
