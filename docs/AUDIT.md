# Audit of VAAYDO v4.x (the pilot) — why it was rebuilt

The pilot's goal was right: one screen that says which F&O trade to put on, in which
name, at what size. Its engine could not do that, for reasons that no amount of tuning
would fix.

## Fatal: it never looked at an option price

| What the pilot called it | What it actually was |
|---|---|
| `ATMIV` | 20-day realised vol × 1.08–1.18 (a fixed "VRP factor") |
| `IVPercentile` | percentile of *realised* vol over the past year |
| `PCR` | down-day volume ÷ up-day volume of the stock |
| every premium | Black-Scholes price of the synthetic IV above |

An options screener that never reads option prices cannot find mispriced options.

## Fatal: the edge was manufactured

Premiums were priced at `RV × 1.12` and then simulated at `sim_vol ≈ RV × 1.05`, with a
constant +7% annual drift in every Monte Carlo path. Selling premium, especially bull put
spreads, therefore showed positive expected value **by construction**. The "139 of 204
stocks = Bull Put Spread" concentration that the v4 architecture document complained about
was this artefact, not a market signal.

## Wrong market structure

* Defaulted to a **weekly Thursday expiry** for stock options. Single-stock F&O in India
  is monthly only, expiries have been on Tuesday since Sep 2025 (earlier on holidays),
  and stock options are **physically settled**.
* Lot sizes came from a hardcoded table that was stale (RELIANCE 250; it is 500).
* Strike intervals came from a price-bucket rule instead of the listed strikes.
* Allowed naked short strangles and straddles on single stocks.

## Bugs that changed outputs

* The NseKit (live data) path was dead: `st.session_state.use_nse = False` ran
  unconditionally right after the data-source radio button.
* "Regime stickiness" smoothed each stock's regime with **the previous stock in the
  loop**, so a stock's regime depended on its alphabetical neighbour.
* The engine was calibrated once per server process and never again.
* Iron butterfly Greeks were computed with the wings at the body strike (net Greeks ≈ 0).
* The cost model passed a breakeven price as "spot" (zero slippage on call spreads) and
  used the pre-Oct-2024 STT rate.

## "Adaptive intelligence" that did nothing

Edge half-life, drawdown sensitivity, Thompson sampling and IC tracking were defined but
never called: no outcome was ever recorded. The validation tab ran a 17-test suite on
`_score_proxy`, a stub that returned a hardcoded in-sample Sharpe of 2.0 and
`conviction = 50 + 5·z`. Walk-forward was run on a single day's cross-section. "Zero
hardcoded thresholds" coexisted with dozens of hardcoded sigmoid slopes, affinity vectors
and Beta parameters.

## What the rebuild keeps

The intent, the name, the trader-facing summary (one plan, sized, with reasons), and the
instinct that a system should watch itself. Here, "watching itself" means a journal
that compares predicted to realised on every trade, and a walk-forward backtest on real
prices that anyone can rerun.

## Coherence audit, 18 Nov 2026

Question: does every trade the system shows correspond to something that could actually have
been traded, in the contract shown, at the price shown, on the date shown?

**Method.** Every leg of every position the ledger has booked since Jul 2024 (1,361 positions,
2,200 legs) was checked against the exchange files: the contract was listed on the entry day
and printed on every day held; the fill is that contract's actual open (fills) or close (rolls);
the first leg is the rule's contract on the fill day; no leg is held past its expiry; roll
chains are continuous (exit at the old close, entry at the new close, same day); each leg's lot
is its contract's lot; entry is the session after the signal. Twelve past-dated runs were
compared with the full replay on the same date (positions, legs, contracts, prices, and that no
later data is read). The backtest simulator and the live ledger were compared day by day
(97 checkpoints).

**Found and fixed.**
1. *Tickets mixed contracts.* A held position showed its current contract (e.g. FUT Nov) next to
   the first leg's entry date and price (paid in, e.g., the June contract). Tickets now show what
   was first traded (contract, date, exchange price), the contract held now (since its last roll,
   at that roll's price), P&L across every leg, and the next roll. Closed trades show the entry and
   exit contracts. Leg tables show the actual exchange fill, and the adjusted equivalent after a
   split or bonus.
2. *Stocks leaving F&O.* When NSE listed no next contract (11 cases: PVRINOX, CHAMBLFERT, BSOFT,
   IRB, ABFRL, CESC, TATACHEM, HFCL, IRCTC, SYNGENE, SAMMAANCAP), both engines held the expiring
   contract past expiry; the ledger then "exited" with no price and the trade fell out of the
   statistics. Now: when the roll falls due and no later contract is listed, the position closes
   at that close, as a roll would.
3. *Contracts terminated early* (IDFC merger, GMRINFRA rename): closed at the last exchange print.
4. *Post-stop re-entry differed between the engines.* The ledger kept a stopped name out while its
   signal stayed in the band (the registered rule); the simulator built the band from its trading
   book and re-entered early. The simulator now tracks signal membership like the ledger. The
   two engines now hold identical books at all 97 checkpoints.
5. *Exchange holidays beyond the last session.* Sessions-to-expiry beyond the calendar counted
   plain weekdays, so a holiday inside the last four sessions (e.g. 25 Dec 2026) would roll a day
   late live and announce the wrong date. Both engines now count NSE sessions: past holidays from
   the files, announced ones in data/nse_holidays.csv, and holidays implied by NSE moving a listed
   expiry off its last Tuesday (24 Nov 2026, 26 Jan 2027).
6. *Rolls announced in advance.* A roll executes at the close three sessions before expiry, after
   which the evening run is too late to act. Tickets now show each position's next roll date and
   whether a next contract is listed, and the Signals tab lists the rolls due at the next close.
7. *Past-dated runs showed later performance.* The track record is now cut at the run's date.
8. *Precedent look-ahead (index research).* One session; fixed; verdicts unchanged.
9. *Interface.* Picking a position (Book), a scan (Contracts) or an index (desk) reran the page and
   returned to the first tab; these controls now rerun only their own block. Option contracts are
   labelled with their full expiry date.

**After the fixes.** 0 leg issues in 2,200 legs; 0 closed trades without a return; 12/12 past runs
identical to the full replay with no later data read; 97/97 checkpoints identical between engines.
Track record regenerated: model book Sharpe 0.80 (was 0.74), 20 names 0.74, 12 names 0.70,
6 names 0.24.

## System audit, 18 Nov 2026 (every layer)

**Data.** (1) NSE answers a request for a holiday's equity file with the previous session's
file under the new date: 22 such copies sat in the equity store (doubling those days in delivery
features) and 23 fake sessions in the breadth history. Both fetchers now reject a file whose own
trade date is not the date asked for; the copies were removed. (2) 30 Mar 2021 is a real session
missing from NSE's own F&O archive (404): recorded as a known one-session gap, and removed from
the derived holiday list where it had been counted as a holiday. (3) Symbol renames (17 since
2019: ZOMATO → ETERNAL, MCDOWELL-N → UNITDSPR, SRTRANSFIN → SHRIRAMFIN, LTIM → LTM, …) are
detected from the futures file (same expiries, same lot, continuous price on consecutive
sessions) and mapped to one identity in every layer, live and in the backtest: positions are no
longer cut at the rename and the signal no longer restarts; past legs show the name they traded
under. (4) Pragyam's levels depended on where the computation started (median 0.34% of price in
stop distance, up to 3.7%): every run now starts at one fixed date, so a session's level is the
same however it was computed. (5) A regression had dropped the fill of Yahoo's late bars from
NSE's equity file: restored in the history loader, so no stock loses its level for a day.
Checked and clean: no duplicate rows in any shipped file; every F&O session has inputs, futures
and levels; no inverted stop ratios; no thin sessions; Yahoo-adjusted and NSE prices join without
jumps.

**Execution rules.** (6) Rolls during an F&O ban (7 cases): a roll opens the next contract, which
the ban forbids; the contract is now held and rolled on the first unbanned session, or settles at
expiry if the ban outlasts it. (7) Positions without a stop (5): a missing Pragyam level now falls
back to the last level within 5 sessions, else the day's median stop distance. (8) Capital-limited
sizing valued every past decision at today's contract size; it now uses each day's own price and
lot in the contract the order fills in.

**Presentation.** (9) Skew and call skew were shown with a % sign; they are differences of implied
volatilities and are now shown in vol points. (10) Index desk "basis" was the carry over the
risk-free rate; it is labelled so, and blanked inside 5 days of expiry. (11) Counts said "in the
book" while including tomorrow's unfilled entries; every count now says "after next open". (12)
The NIFTY trade evidence was typed into the page and had gone stale after a correction; it is now
read from the file the research script writes. (13) Margin is labelled as a rough guide.

**Operations.** (14) The nightly refresh never updated the index futures history the precedent
read draws its outcomes from: added. A replay of the refresh (drop the last session from a copy of
every shipped file, refresh, compare) now rebuilds all eight files exactly; the refresh warns by
name if any stock lacks a level. (15) The app cached "latest" for 6 hours, so a run before NSE's
evening file kept serving the previous session: the cache now turns over hourly.

**After the fixes.** 0 leg issues (2,198 legs, now also checking: no entry or roll during a ban,
no position without a stop); past runs identical to the full replay; simulator and ledger
identical at 97 checkpoints; the nightly refresh reproduces every shipped file. Track record
regenerated: model book Sharpe 0.76 (was 0.80) with a deeper worst drawdown, −17.4% (was −13.4%);
20 names 0.69; 12 names 0.80; 6 names 0.36. NIFTY verdicts unchanged on the cleaned data.
Reproduce: scripts/audit/{data,legs,asof,equiv,refresh}.py.

## Third pass, 18 Nov 2026: one lot per position, rupee reconciliation

**Capital sizing removed.** Every position is one lot; the book is the whole model book. The
sizing rail, the capital-limited replay and its helpers are gone.

**The track record now measures what is traded.** The backtest weighted every name equally in
rupees; one lot of each is not equal rupees. The simulator now also books every position at
its lot and reports the one-lot book's return on gross exposure and its rupee P&L. NSE's F&O
file before Jul 2024 has no lot size: lots for 2019 – Jul 2024 are estimated from traded value
and contracts on each contract's busiest day (within 1%: INFY 302 vs 300, SBIN 1,504 vs 1,500),
used only as weights (scripts/rebuild_legacy.py). Without them the first five years of the
one-lot book were silently zero.

**Found by reconciling rupees between the engines** (ledger legs vs simulator, ₹50.3 L of P&L,
Jul 2024 – Nov 2026): (1) on 1 Nov 2024 NSE revised the lots of six contracts already trading
(PETRONET 3,000 → 1,500, COFORGE 150 → 75, …) with no price change. A held position keeps its
shares; the simulator re-read the lot daily and booked the wrong quantity. It now carries the
quantity, changed only by a split/bonus or a roll; tickets show the quantity and, when NSE's
current lot differs, what it is in today's lots. (2) An exit decided at the previous close now
takes precedence over a same-day forced close of a stock leaving F&O (AARTIIND, Jul 2025).
After the fixes the engines agree to the rupee (difference 0) as well as in holdings.

**Found in the nightly refresh:** (3) the refresh appended Yahoo's still-forming bar for the
current day (220 rows dated the next session); every Pragyam computation is now capped at the
session being built. (4) Yahoo sometimes skips a day in the middle of a series while already
showing the next; the NSE fill only filled gaps at the end, so 31 stocks lost a level. The fill
now covers any missing session in the last 10 weekdays. (5) Renamed stocks are refreshed under
their current names.

**Holidays.** NSE's 2025–26 holiday circular dates (from the option-hub repo's table) match
VAAYDO's own derivation on all 29 dates; 2027 dates are carried as provisional and the refresh
warns until NSE's circular replaces them.

**Results.** One lot of every name: Sharpe 0.85, 7.1% a year on gross, worst drawdown −14.2%,
one losing year of eight; net long 12% of gross on average, beta 0.04, Sharpe 0.81 without it.
Equal rupees (reference): 0.76, −17.4%.
**Checks:** data audit clean; 0 leg issues in 2,198; past runs identical to the full replay
(stocks and index desk, nothing read after the run date); holdings identical at 97/97
checkpoints; rupee P&L identical; 30 invariants of the screen, tickets, book and index desk
hold; the nightly refresh rebuilds every shipped file exactly.

## Fourth pass: what the app shows, read as a user (Nov 2026)

Every screen in both universes was read twice: as a newcomer placing tonight's orders and as a
practitioner checking the numbers. A reading had to answer what it is, what unit it is in,
whether it is a trade or only context, and where it belongs.

| Where | Finding | Change |
|---|---|---|
| Top bar | It said "signals" and "positions" without saying what to do tonight. | A mode-specific bar: Tonight's orders (buy · sell · exit) and the book after the next open. Range mode shows From / To / Size. Notices are hidden in range mode. |
| Ban notice | It listed banned names without saying whether they mattered. | It says whether any banned name is in the book or tonight's orders. |
| Signals | The cards counted signals, and the open book was repeated here. | Order tickets: exact BUY/SELL text (quantity, contract, market at the next open), exits with their reason and P&L, and rolls announced with the session they happen on. Holdings live on Book only. |
| Book | The industry table mixed signed and unsigned figures. Tickets repeated a "Why" column. | The table shows Long and Short (unsigned) and Net (signed), sorted by \|net\|. Leg tables show quantity per leg. The KPIs say what they cover (before charges, rough margin). |
| Watchlist | Gaps were shown as raw score differences, and a stopped name gave no date or re-arm rule. | Ranks and gaps are in percentile points. The stopped table shows Was / Stopped on / Score rank now / Re-arms when. |
| Flow | No horizons were stated, colours had no meaning, and nothing linked the flow to the book. | Every column names its horizon. Build-up colours are semantic. Option flow lists names in the book first, with an "In VAAYDO" column. A header says none of it is a signal. |
| Screen | Score columns had no horizon. | Score rank (10-session), Today's rank (1 session), Event priced. |
| Range mode | Trades were filtered by signal date, so P&L by month mixed periods. | Trades are filtered by exit date, months are by exit in rupees for one lot, and positions still open are stated separately. |
| Index desk | Max pain read like a target, the gamma chip read like a call, "days" were ambiguous, and precedent mixed two statistics. | "Max pain (not a target: tested, no pull)". The chip reads "Dealer gamma positive/negative". The desk shows calendar days to expiry. The precedent shows the analogs' average move vs usual, plus a separate hit rate; all analogs are shown. |
| Breadth | "+nan" regime, RSI and strength (RSI seeded on NaN; missing valuation; NIFTY 2013–15 rows lost to the "CNX Nifty" name). | RSI is seeded on valid data, the valuation term is neutral when missing, and 664 rows were refilled. |
| Evidence | Code-like column names. | Plain reading names; periods are spelt out (Spot 2006–12 … Futures all). |

## Fifth pass: the whole system, 25 Dec 2026 (v7.5.5)

Repository, data, engines, app, operations, security and documents, each checked against a primary source.

### Passed

| Check | Result |
|---|---|
| Tests | 45 of 45 pass |
| Legs against NSE's files (scripts/audit/legs.py) | 2,299 legs of 1,410 positions, 0 issues |
| Live ledger = simulator (equiv.py) | 101 checkpoints, 0 mismatched |
| No look-ahead (asof.py) | 0 problems |
| Invariants (invariants.py) | 30 of 30 hold |
| Nightly refresh = rebuild from NSE (refresh.py) | every file identical (largest difference 0); one Pragyam row short in the rebuild only, from a local Yahoo cache lock between two of the audit's own processes |
| Shipped data | futures, option inputs, Pragyam, history, index panel, VIX, track record complete to 24 Dec 2026: 0 missing sessions, 0 duplicate keys; no negative stop distances |
| App | all 19 screens (F&O Stocks 7, Historical Range 3, Indices 7, landing, Refresh data): 0 exceptions, 0 browser errors |
| Nightly job | 30 of 30 runs since 18 Nov succeeded; the health line runs |
| Secrets and private data | 155 commits scanned: no tokens, no secrets file, no workbook data, no Dhan data ever committed |

### Findings

| # | Severity | Finding | Evidence |
|---|---|---|---|
| H1 | High (latent) | **Demergers are invisible to the live ledger and the nightly replay.** NSE keeps the futures contract (same ID, same lot, unadjusted previous close) and replaces the whole option strike grid. VAAYDO's factor detector keys on a lot change, so a held position would book the demerger gap (−40% to −66%) as profit or loss, and its stop would fire on it. The research engine handled demergers; the live engines did not. | SIEMENS 7 Apr 2025, ABFRL 22 May 2025, TATAMOTORS 14 Oct 2025, VEDL 30 Apr 2026: strike overlap with the day before 0% (all ten genuine crashes since Jul 2024: 68-93%). None was held, so no past P&L is affected. |
| H1b | High (latent) | The same gap enters the price history Pragyam reads, so for about two weeks after a demerger its stop distances are meaningless (a long's stop up to 78% below the price). | 34 of 167,704 rows, in ABFRL, VEDL, TMPV (and POLICYBZR, TRENT after real crashes). |
| H2 | High (time-bound) | **The 2027 holiday list is still provisional** (8 estimated dates; the first, 26 Jan, a month away). Holidays decide roll dates. | Every nightly log since 23 Dec warns; check_inputs: ACTION. Needs NSE's 2027 circular. |
| M1 | Medium | **The health monitor and the 2026 diagnosis measured the score's IC on 75% of sessions:** the outcome used the contract active on the fill day, which expires inside the 10-session window 5-9 sessions before each expiry, so those sessions were dropped instead of rolled. | 135 of 560 sessions missing, all 5-9 sessions before an expiry. |
| M2 | Medium | **The health signal flickers** at its boundary: amber, green, amber on consecutive nights (6-month IC +0.028, +0.031). | Nightly logs 22-24 Dec. |
| L1 | Low | NSE's special Saturday session of 1 Feb 2025 (Budget day) is absent from the bundle: the downloader skips weekends. | Its F&O file exists at NSE (1.1 MB). |
| L2 | Low | Yahoo's stale bar on the NSE holiday of 15 Jan 2026 is in the price history and Pragyam levels (a fake zero-return session). | RELIANCE 1452.09 on 14 and 15 Jan; the holiday list has 15 Jan. |
| L3 | Low | Documents drifted: the README's equal-rupees row (0.76 / 5.5% / 2 of 8 losing years; now 0.78 / 5.7% / 1 of 8) and signal.py calling 2026 a losing year (one-lot +0.9%). | track_record.parquet to 24 Dec. |
| L4 | Low | The nightly job, scheduled 19:47 IST, has started up to 17 hours late (GitHub's scheduler). The app fills missing sessions itself, but slower. | Run start times, 18 Nov – 24 Dec. |
| I1 | Info | NSE never published the 6 May 2025 ban list (404 at its archive). Not recoverable. | |

### Resolutions (7.6.0, 25 Dec 2026)

| # | Resolution | Verified |
|---|---|---|
| H1 | vaaydo/corporate.py detects resets (an option expiry's strikes all replaced, futures gap ≥ 15%), leaves splits and bonuses to the lot factor (the 25 match it to within rounding) and marks the rest demergers (exactly the four). The ledger and the simulator close a position held into a demerger at the last close before it; the signal re-enters it. Shipped as data/corporate_events.parquet; the nightly refresh and the live run detect new ones. | tests/test_corporate.py (detector; both engines book no gap; without the rule the stop fires); equiv 101/101 |
| H1b | Pragyam's history is back-adjusted across a demerger; levels recomputed from Jan 2025. ABFRL (left F&O, no history to recompute) loses its 69 post-demerger rows and falls back to the day's median stop. | stops more than 40% away: 34 rows → 6, all after genuine crashes (POLICYBZR, TRENT) |
| H2 | **Open.** Needs NSE's 2027 holiday circular from the owner (`panchang`). | |
| M1 | The health outcome rolls across expiries like the book. | 560 of 560 sessions measured (was 425); docs/DIAGNOSIS_2026.md corrected |
| M2 | A shown health status changes only after the new verdict holds 5 sessions; the card shows today's reading when it differs. | tests/test_health.py |
| L1, L2 | Bars on weekends and listed holidays are dropped from Pragyam's history (623 rows: 14 Nov 2020, 1 Feb 2025, 15 Jan 2026); the special weekend sessions are left out everywhere, consistently. | data audit: no non-session dates |
| L3 | README's table and signal.py's 2026 note updated from the data. | |
| L4 | Backup nightly run at 06:47 IST, serialised with the first. | |

Effect on the book (live period, Jul 2024 – 24 Dec 2026, from the cleaned Pragyam stops; no demerger was held):
Sharpe 0.815 → 0.795, return 4.99% → 4.88% a year, worst drawdown −6.34% → −6.36%; 116 of 609 days differ, by at most
0.21%. The shipped track record (2019 – 24 Dec 2026: Sharpe 0.85, 7.0% a year) is unchanged.

After the fixes: 50 of 50 tests; legs 2,302 / 0 issues; equiv 101 / 0; as-of 0; invariants 30 of 30; refresh 0
problems; all 19 screens without an error.

## Sixth pass (v7.6.0, 25 Dec 2026)

Everything re-checked, starting with the code 7.6.0 added. The standing checks all pass (51 tests; legs 2,302 / 0
issues; equiv 101 / 0; as-of 0; invariants 30 of 30; refresh 0 problems; 19 screens without an error). They did not
catch the findings below: no demerger was ever held, and none of them compares the shipped track record with the engine.

| # | Severity | Finding | Evidence |
|---|---|---|---|
| H1 | High | **The shipped track record is not what the engine produces, and it leaves out a real loss.** scripts/track_record.py loads an extra list of "corporate actions" (ca_extra.pkl). On 24 Sep 2026 the record skips POLICYBZR's crash: ₹2.32 lakh on one lot. Over Jul 2024 - 24 Dec 2026 it shows Sharpe 0.92; the engine gives 0.80 (2024 +6.6% / +6.1%, 2025 +6.1% / +5.3%, 2026 +0.9% / +0.2%). With that period recomputed, 2019 on is Sharpe 0.82, 6.8% a year, not 0.85 and 7.0%. | 226 of 609 days differ by over 1 bp. Treating the crash as a corporate action reproduces the shipped figure for 24 Sep (to 0.04%); the other days are only partly explained (levels recomputed since, warm-up). 2019 - Jun 2024 uses the same list and cannot be checked without rebuilding the research store. |
| H2 | High | **Demergers are handled a day late.** NSE force-expires every contract on the evening before the ex-date and lists new ones. The app says nothing that evening, and on the ex-date evening tickets an exit for a contract that no longer exists. | NSE circular 49/2026 (VEDL: all contracts expired 29 Apr 2026). On the last session before each demerger every expiry settles at the spot price. |
| H2b | High | Two demergers missed, their gaps being under 15%: ITC (6 Jan 2025) and Hindustan Unilever (5 Dec 2025). | The settlement signature fires on 8 of 125,724 stock-days: the six demergers, IDFC's merger, and one coincidence (OIL, two contracts listed). |
| H2c | High | With an exit or a stop due at the open of the ex-date, the ledger books the whole gap and the simulator books none; after such a stop they also disagree on re-entry. | Synthetic cases: ledger −400, simulator 0. |
| H2d | High | The live run cannot detect a new demerger on Streamlit Cloud: the session to compare with is not on its disk. | Empty store, VEDL 30 Apr 2026: nothing found; with the session before on disk, found. |
| H3 | High | **Special dividends are booked as losses.** NSE carries futures forward at settlement less the dividend; VAAYDO books the ex-date fall. Longs are understated, shorts overstated, and a stop can fire on it. | NSE Clearing CMPT77224 (INFY, ₹26), CMPT77348 (ONGC, ₹8), equal to the shift read from the strikes. 52 ex-dates; 12 with a position held: net ₹1.42 lakh missing from a ₹50.95 lakh P&L. A lower bound: a dividend equal to a strike step leaves the strikes overlapping. |
| M1 | Medium | A ban list that fails to download is saved as "no bans", permanently and without a warning. | Fault injection. |
| M2 | Medium | A session's participant file or VIX that fails to download is never retried; a missing participant file is not even reported. | Fault injection; the next run says "nothing new". |
| M3 | Medium | Diwali, 29 Oct 2027, is loaded as a holiday, but NSE trades a Muhurat session and publishes a file, as on 1 Nov 2024 and 21 Oct 2025. The history would drop it, and sessions to expiry would be one short. | sessions_only and sessions_after on that date. |
| M4 | Medium | A past-dated run shows today's health, not what was known that evening. | app.py, health_state() takes no date. |
| M5 | Medium | Trent's history before 1 Jan 2026 lacks its 3:2 split, so a false 33% drop widened its stops to 47% in January 2026. The fifth pass wrongly called these rows a genuine crash. Never held then. | NSE closes 4,279.00 and 4,297.40; history 4,272.69 and 2,860.71. |
| L1 | Low | The health status restarts from a sliding 40-session window, so a long enough flicker would still show. | Synthetic; 0 of 435 real nights differ. |
| L2 | Low | Rights-issue adjustments under 10% are ignored (TATACONSUM, UPL, M&MFIN, INOXWIND, ADANIENT). None held. | Lot 450 to 456, and so on. |
| L3 | Low | Two requests to niftyindices.com use a browser user agent, against the project's rule. | bundle.py, universe.py. |
| L4 | Low | README, the app's Definitions and ledger.py still say a demerger rescales the position; health.py says the track record agrees day for day with the engine. | |
| L5 | Low | Repeated Yahoo bars on 18 Mar 2025 for several stocks (BSE, PAYTM, POLICYBZR, CAMS, CDSL and others). | NSE close for BSE 4,146.70; history repeats 17 Mar. |

Correction to the fifth pass: "the shipped track record is unchanged" was true only because it was never recomputed.

### Resolved in 7.7.0

* **H1.** The track record is rebuilt from 2019 on NSE's archive (1,379 old-format files downloaded again,
  scripts/rebuild_legacy.py) by the live engine, with the live event rule and no list of days to skip. The crash is
  in. So are the dividends of H3, which the old record had left out, and the two nearly cancel:

  | One lot of every name, 2019 - 24 Dec 2026 | Shipped before | Rebuilt |
  |---|---|---|
  | Sharpe, return a year, volatility | 0.85, 7.0%, 8.3% | 0.86, 7.1%, 8.2% |
  | Worst drawdown, losing years | -14.2%, 1 of 8 | -14.3%, 1 of 8 |
  | 2019, 2020, 2021, 2022 | +11.8%, +15.5%, +15.6%, +6.7% | +11.4%, +15.6%, +14.4%, +6.5% |
  | 2023, 2024, 2025, 2026 | -1.6%, +0.6%, +6.1%, +0.9% | -0.1%, +1.6%, +5.8%, +0.3% |

  The estimate above (0.82, 6.8% a year) corrected the crash but not the dividends. Equal rupees, the reference book,
  is 0.75 (was 0.78) with two losing years. The two records correlate 0.992 day to day; what still differs in
  2019 - 2024 besides events is rebuilt stop levels: 24 stocks Yahoo no longer serves take the day's median stop.
  Studies that quote the older record (PREREGISTRATION_VYAPTI.md) compared books on the same inputs and stand.
* **H1, kept so.** scripts/audit/track.py and the nightly refresh recompute every session since Jan 2025 and warn when
  one differs by more than 1 bp: 0 of 489 today.
* **H2, H2b - H2d, H3, L2.** One rule reads every event from NSE's own file (vaaydo/corporate.py). Settled: every
  expiry settles at the stock's price that evening. Dividend or ratio: a strike with open interest vanished, and one
  shift or one ratio maps the old strikes onto the new. Over Jul 2024 - Dec 2026 it finds 7 settlements, 65 special
  dividends (the audit's scan had 52; those equal to a strike step were checked against NSE's
  corporate-action list) and 32 ratios, every one mapping 100% of the strikes. 2019 - Jun 2024: 12 settlements, 88
  dividends, 48 ratios. The simulator and the ledger book them identically, tested around every edge (exit due, stop
  hit, entry that morning). On held positions since Jul 2024: 15 dividends, +₹1.81 lakh, and one settlement (IDFC).
* Found while fixing: a position filled on the very morning of a split was rescaled although its fill was already
  post-split (both engines). None in the live period.
* A position NSE or the calendar has already closed is no longer ticketed as an exit order; the screen says so.
* **M1, M2.** bundle.fill_gaps: a missing file is reported and tried again for 15 sessions; an unread ban list is never
  stored as "no bans", and the live run says when it could not read one.
* **M3.** The holiday loader marks a Muhurat holiday, and the calendar counts it as a session.
* **M4, L1.** Health takes a date and grades only outcomes known by then; its hysteresis runs from the first window.
* **M5, L5.** The price history was cleaned once against NSE's closes (scripts/repair_history.py: 57 stale bars, 5
  misdated steps, 1 missing bar). The nightly refresh and the live run now extend it with NSE's bars through one
  function and no longer download it from Yahoo, except for a stock new to F&O. scripts/audit/refresh.py rebuilds the
  last session, and three sessions across BOSCHLTD's split, with no difference in price or level. (GAIL's levels in
  that replay differ by up to 0.02 because the shipped history already carries its dividend.)
* **L3, L4.** One honest user agent everywhere, and the wording above corrected.
