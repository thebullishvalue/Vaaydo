# Diagnosis: is the 2026 weakness a flat patch or decay?

Written 23 Dec 2026 before the numbers below were computed. This is a diagnosis, not a new hypothesis: nothing in
the live book changes because of it. Its answer decides what the health monitor (next) must watch.

## What is measured (shipped data, Jul 2024 – 22 Dec 2026)

* The book's monthly one-lot returns, and its closed trades' rupees by side (long / short) and year.
* For the score and each of its six readings (put/call volume, put/call OI, put skew, −call skew, −call-put IV
  spread, net option flow; each signed as in the score): the daily cross-sectional Spearman IC against the
  10-session futures return (next open to the close 10 sessions later, active contract, market-neutral,
  ÷ trailing 63-session volatility × √10), with Newey-West t (lags 10), for **Jul–Dec 2024, 2025, 2026**.
* The cross-sectional dispersion of 10-session returns per period (an edge that ranks stocks earns less when they
  all move together).

## Classification (fixed now)

* **Flat patch:** the score's 2026 IC is still positive, and at least four of the six readings keep their sign.
  The signal still ranks stocks the right way; the book had a weak stretch, as in 2023.
* **One reading broken:** one reading's 2026 IC has the wrong sign with |t| ≥ 2 while the score stays positive.
* **Broad decay:** the score's 2026 IC is ≤ 0, and three or more readings have the wrong sign.

Reference for 2019–22, recorded before (docs/PREREGISTRATION.md): put/call volume t 4.9, put/call OI 3.6, skew 3.5,
−call skew 3.5, net option flow 3.1 at 5 sessions, about half the 2024–25 strength.

## Result (23 Dec 2026): **a flat patch by the rule, on a weakening trend**

IC (Newey-West t) against the 10-session futures return:

| | Jul–Dec 2024 | 2025 | 2026 |
|---|---|---|---|
| **Score** | **+0.064 (2.9)** | **+0.048 (1.8)** | **+0.009 (0.5)** |
| Put/call volume | +0.077 (3.1) | +0.036 (1.5) | +0.011 (0.5) |
| Put/call OI | +0.000 (0.0) | +0.037 (1.7) | +0.011 (0.7) |
| Put skew | +0.017 (0.6) | +0.046 (1.7) | −0.003 (−0.1) |
| −Call skew | +0.058 (2.2) | +0.028 (1.5) | **+0.039 (2.6)** |
| −Call-put IV spread | +0.070 (2.3) | +0.003 (0.1) | −0.021 (−0.9) |
| Net option flow | −0.027 (−2.1) | +0.033 (2.6) | +0.007 (0.6) |
| Sessions | 61 | 188 | 174 |
| Dispersion of 10-session returns | 4.95% | 4.81% | 5.38% |

**Classification:** flat patch. The score's 2026 IC is positive; four of six readings keep their sign (put/call
volume, put/call OI, −call skew, net option flow); no reading has the wrong sign with |t| ≥ 2.

**What the rule does not hide:** the score's strength has fallen each period, 0.064 → 0.048 → 0.009, and 2026's is
indistinguishable from zero (its standard error, about 0.018, spans both zero and 2025's 0.048). 2026 alone
cannot separate "a weak year" from "fading". Two things narrow it: stocks did not move together more in 2026
(dispersion rose), so the market did not take the edge away; and −call skew held (t 2.6) while the call-put IV
spread, strong in 2024, has been flat to negative since. One year cannot settle which.

The book's year: +0.6% (2024 +0.6%, 2025 +6.1%; 2023, the last flat patch, −1.6%).

**Consequence:** nothing changes in the live book. The health monitor watches exactly this: the score's
rolling IC with its uncertainty band, each reading's, and live returns against the backtest's normal range, so the
next six months answer what this year could not. The January review examines the six readings with that evidence.

## Correction (25 Dec 2026): measured on every session, the weakness is milder and has passed

The fifth audit (docs/AUDIT.md, M1) found that the outcome above stayed in the fill day's futures contract, so the
sessions 5-9 before each expiry, when that contract expires inside the 10-session window, were dropped: 75% of
sessions were measured, always the same part of the expiry cycle. With the outcome rolled across expiries as the
book rolls, every session counts (560 of 560). The table above is kept as first computed; on every session:

| | Jul–Dec 2024 | 2025 | 2026 |
|---|---|---|---|
| **Score** | **+0.046 (2.0)** | **+0.047 (2.0)** | **+0.019 (1.0)** |
| Put/call volume | +0.069 (3.2) | +0.040 (1.9) | +0.024 (1.1) |
| Put/call OI | +0.001 (0.0) | +0.038 (1.9) | +0.019 (1.2) |
| Put skew | +0.004 (0.1) | +0.039 (1.7) | +0.004 (0.2) |
| −Call skew | +0.033 (1.4) | +0.023 (1.4) | +0.030 (2.0) |
| −Call-put IV spread | +0.050 (1.5) | +0.008 (0.3) | −0.001 (−0.1) |
| Net option flow | −0.024 (−2.3) | +0.028 (2.2) | +0.007 (0.7) |
| Sessions | 81 | 248 | 231 |

**Classification unchanged: a flat patch** (the score positive; five of six readings keep their sign; none wrong
with |t| ≥ 2). But the "weakening trend" was partly the measurement: 2024 and 2025 are equal (0.046, 0.047), and
2026's dip sits in its first half: the score's IC over the last six months is +0.057, above its research level
(+0.047 on every session). The call-put IV spread remains the one reading that has gone flat since 2024.
