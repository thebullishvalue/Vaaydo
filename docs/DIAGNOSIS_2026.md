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

## Result

(pending)
