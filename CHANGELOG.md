# Changelog

All notable changes to **VAAYDO** are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

VAAYDO shares its interface with the Pragyam family (Tattva, Nishkarsh, Nivesa, Pragyam,
Arthagati, Vyāpti, Anumaan, Samhita, Swing, Sanket): one stylesheet, one set of components, one way a panel,
a table, a chart or a number looks. A change to that shared layer lands in every member.

---

## [7.15.1] — 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [7.15.0] — 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [7.14.0] — 2026-12-29
### Changed
- **The appearance changes in one cut.** Colours, cards and charts turned over one by one; now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [7.13.1] — 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the date it now gives tonight's orders and what is held after the open; over a range, its two dates.
  On a phone they stand on two short lines.
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [7.13.0] — 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the name of the app, and once the
  summary bar has scrolled away it shows the stocks being read, the date and the kind of run,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.

## [7.12.1] — 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [7.12.0] — 2026-12-28
Every line on the pages was read against the code behind it. No signal, stop, order or figure of the book changes.
### Fixed
- **A stock in the F&O ban is marked in the table of orders.** The table told the reader to buy or sell it at the next open; only a notice said
  otherwise. A "Wait" column now stands beside such an order.
- **A filter that could not be applied says so.** When NSE's index list could not be read, the page showed every stock under the filter's name.
- **The index desk no longer says that its five paper ideas are tracked.** Nothing kept a record. It shows where each would stand at the
  close, and says that no result is kept.
- **"Both pass the statistical bar" was not so.** Precedent passes over 5 and 10 sessions, Agreement only over 10. The sentence is now made from
  the saved tests. A missing reading is no longer shown as a disagreement.
- **System Data keeps to its own dates and stocks.** Health and the track record always cover every F&O stock, but carried the filter's name; a past date
  drew health measured after it; the track record named a last day that it had not reached.
- **The start page** said 1 to 4 orders on most evenings: it is usually 3 to 6. It gave July 2024 as the first date: the calendar starts in October.
- "Unclear" in the contract scanner was put down to premium and open interest disagreeing. It is a premium that moved by 0.5% or less,
  open interest that did not change, or a contract that did not trade the session before.
- The contract scanner no longer offers indices, for which it had nothing to show, and gives the full number of contracts.
- The 80% range is where the close 10 sessions later should fall, not a range the price stays inside for 10 sessions.
- A wall at 152.5 read as 152. "1 calendar days" is "1 day". The same 30 positions were counted twice in one sentence.
- A put's bar is drawn downwards, and its hover read as a minus. It gives the open interest.
- Green and red are for gains, losses and sides: the gamma flip and breadth cards wore them, and red when nothing was measured.
### Changed
- **Every note stands in the panel it is about**, and what each term means is at that panel's foot.
- **Evidence in plain words.** Each reading has a name in place of a code, the verdict stands beside it, the periods have one set of names, and each table
  says what it takes to pass and when it was measured.
- Every input has a help text. A failed run says what happened in a sentence, and that the page below is the last run that worked.
- "Run harvest" is "Run history".

## [7.11.1] — 2026-12-28
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

## [7.11.0] — 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page,
  event, result, time taken, facts. Visits, pages, runs, each data file and what was used when one was missing, exports and
  failures. A click that changes nothing adds no line, and nothing private is written.
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time.

## [7.10.2] — 2026-12-27
### Fixed
- **"Today" is India's date in the last places that took the server's**, which is a day behind from midnight to 05:30 IST: the nightly data
  update, the `sync` command and the check of the inputs. The app's own pages had it right already.

## [7.10.1] — 2026-12-27
### Fixed
- **From and To stand one under the other in the rail.** Side by side, each date was cut to "2025/12/2". They read day first.
- **On a closed day the desk says so**: "NSE was closed on 27 Dec; showing its last session, 24 Dec 2026". It had said that the file was not out yet.
- The Rollover chart names a month it has no bar for, and why. The labels of the spot, flip and max pain lines have
  a space of their own above the bars.
- "P&L (all legs, before charges)" is "P&L", with the condition in the table's heading strip: four columns are back in view.
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- On a phone the year stands under its month on a weekly chart. Beside it, the dates were tilted.
- The signal board runs on Python 3.10 and 3.11, as the README says. One line needed 3.12.
- The upload box is as tall as its words, which had run out of it.

---

## [7.10.0] — 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- **An index tapped again stays chosen.** The page had gone back to the first index, with none marked. So do Paper and Slate.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [7.9.4] — 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, also when its tab was in the background at the turn. It now takes the window's own size in one step.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [7.9.3] — 2026-12-27
### Fixed
- **Section titles are drawn at the weight they were made for.** They asked for 650, which was not loaded, and came out as 700.
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [7.9.2] — 2026-12-27
### Fixed
- An error or a warning has no coloured edge, like the other messages. Four kinds had kept theirs.
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [7.9.1] — 2026-12-27 — *A second look*
### Changed
- Reference lines are named in the legend or the heading. On the plot the line ran through the name.
- The two books of the track record are blue and grey. Blue and violet could not be told apart.
- In closed trades, the name a stock traded under has its own column. In the symbol's cell it was wider than a phone.
- "+0.0%" reads "0.0%".
- **The family skill** has what this pass taught.

### Fixed
- **On a phone the rail closes when you press Run.** It stayed open over the page, so the result was hidden behind it.
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

---

## [7.9.0] — 2026-12-27 — *Clear Sight*
### Changed
- **Easier to read, in both appearances.** Text stands at 7:1 or more against what it sits on (it was 4.5:1).
  Nothing is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are a little longer
  for it.
- **Cards you can see the edge of.** They stand clearly off the page in Slate and in Paper.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. A
  direction is never colour alone: the figure carries its sign or arrow as well.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts
  in a row of cells under it. On a wide desk all of it is one line. The parts used to drop wherever the room
  ran out.
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner, and a
  line of phrases breaks at a dot.
- **One ring on a list you are using.** A small blue pill stood beside the chosen values: the focus ring of
  the hidden typing field.
- **The family skill** has these rules, and a check for each fault found by eye.

### Fixed
- On a phone, figures stand two to a row, the first across both when the number is odd.
- A table longer than its panel ends half-way down a row, so it is plain there is more.

---

## [7.8.2] — 2026-12-26 — *The market you left it on*
### Changed
- **A refresh keeps the universe and its filter.** It used to come back at the default. Unlike a date it stays
  until you change it.

### Fixed
- **"Today" is India's date, at any hour.** It was the server's, so where the server keeps UTC the app opened
  on yesterday until 05:30.

---

## [7.8.1] — 2026-12-25 — *Where you left it*
### Changed
- **A refresh keeps the analysis mode and its dates**, the single date and both ends of the range. They come
  back after a change of mode too. The dates last until the end of the day they were chosen on: tomorrow the
  app opens on tomorrow's date, not on an old one.

---

## [7.8.0] — 2026-12-25 — *The December look*
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.
- **The four exports** stand together in one panel.

### Fixed
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables: about 700 amounts on
  the Book and System Data tabs had a hyphen.
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- The README's badge said 7.6.0.

---

## [7.7.0] — 2026-12-25 — *The sixth audit: the record is the engine's own*
### Fixed
- **The track record is rebuilt from 2019 and now matches the engine.** The published one skipped days on a list of
  price jumps, one of them a real crash (POLICYBZR, 24 Sep 2026, ₹2.32 lakh on a lot). Rebuilt from NSE's archive with
  no such list: Sharpe 0.86, 7.1% a year, worst drawdown −14.3% (was 0.85, 7.0%, −14.2%). The crash lowers it and the
  special dividends below raise it. 2026 so far is +0.3%, not +0.9%. The nightly refresh now recomputes every session
  since 2025 and warns if one differs.
- **Special dividends are no longer booked as losses.** NSE carries an open future forward less the dividend; VAAYDO now
  takes it off the entry and the stop. Fifteen on held positions since Jul 2024: +₹1.81 lakh, and no false stops.
- **Demergers are booked on the right evening.** NSE closes every contract the evening before the ex-date. VAAYDO sees
  it that evening, on Streamlit Cloud too, closes the position at NSE's settlement price, and re-enters in the new
  contract if the signal holds. 7.6.0 did this a day late, missed ITC and Hindustan Unilever, and could book the gap when
  an exit was already due. Rights issues now rescale a position as NSE does.
- **No order for a position that is already closed.** A contract closed by NSE, or at its last roll, is a note and a
  closed trade, not an exit ticket for the next morning.
- **A file NSE fails to serve is never read as "nothing happened".** A missing F&O ban list, participant file or VIX is
  reported and tried again for 15 sessions; an unread ban list had been stored as a day without bans.
- **Stops come from a cleaned price history.** Checked against NSE's closes: 57 repeated bars, 5 misdated adjustments
  (Trent's stop had sat 47% away in January 2026) and a missing bar. The nightly refresh extends it with NSE's own bars
  and no longer downloads it from Yahoo each night.
- **A past date shows the health known that evening**, not today's; and the status can no longer flicker.
- Diwali 2027 counts as a session (Muhurat trading). Every request states who it is from.
### Added
- scripts/audit/track.py (record against engine), scripts/rebuild_legacy.py (the 2018 – 2024 store from NSE's archive).

---

## [7.6.0] — 2026-12-25 — *The fifth audit: demergers, a full health measure, no flicker*
### Fixed
- **Demergers no longer read as profit or loss.** NSE keeps the futures contract running unadjusted through a
  demerger (same id, same lot, unadjusted previous close) and replaces the option strike grid; VAAYDO keyed only on
  lot changes, so a position held into one would have booked the 40-66% gap and fired its stop on it. A new
  detector (vaaydo/corporate.py) finds the reset from NSE's own files (an expiry's strikes all replaced, the
  futures price gapping 15%+), leaves splits and bonuses to the lot factor, and the ledger and the simulator both
  close a position held into a demerger at the last close before it; the signal re-enters it. Four since Jul 2024
  (Siemens, ABFRL, Tata Motors, Vedanta); none was held, so no past result changes. data/corporate_events.parquet
  holds every reset (25 splits and bonuses, 4 demergers); the nightly refresh and the live run add new ones.
- **Pragyam's stops after a demerger are sane.** Its price history is back-adjusted across a demerger, so the gap
  is not read as volatility (a long's stop had sat up to 78% below the price for weeks).
- **The health monitor measures every session.** Its 10-session outcome now rolls across expiries as the book
  does; it had dropped the sessions 5-9 before each expiry (25% of them). On every session the score's 6-month IC
  is +0.057 against a research level of +0.047: green. docs/DIAGNOSIS_2026.md carries the corrected 2026 table.
- **The health status no longer flickers.** A colour changes only after the new verdict has held 5 sessions; the
  card shows today's reading when it differs.
- **No fake sessions in Pragyam's history.** Bars on weekends and listed holidays are dropped (Yahoo's repeated bar
  on the 15 Jan 2026 holiday; the special Saturday sessions are left out everywhere, as the rest of the bundle
  does). Pragyam's levels are recomputed from Jan 2025 on the cleaned history: the live-period book's Sharpe moves
  from 0.815 to 0.795 (116 of 609 days differ, by at most 0.21% a day).
### Changed
- **NSE's holiday list is fetched by the system.** `scripts/panchang.py --fetch-holidays`, run nightly, finds NSE's
  "Trading holidays for the calendar year" circular on nsearchives (honest user agent) whenever a year is missing
  or provisional, from October for the next year, and loads it. 2027 is loaded from NSE/CMTR/78111 (22 Dec 2026):
  10 trading holidays. Muharram is 16 Jun, not the estimated 15th, and Mahavir Jayanti (19 Apr) was missing.
- The nightly refresh has a backup run at 06:47 IST, serialised with the first, for nights GitHub starts it late.
- README's track-record table and signal.py's note on 2026 brought up to date.

---

## [7.5.5] — 2026-12-25 — *The corner, lined up*
### Fixed
- **The read card's corner lines up at tablet width.** With the rail open on a tablet, the corner (the record
  chip, what to do, and why) wrapped under the signal to the left edge, right-aligned inside its own width:
  the chip sat centred over left-set prose. It now keeps to the right edge, as on a desktop. Desktop and phone
  are unchanged.
- **Aarambh joins the family.** The README's family table lists twelve applications, Aarambh among them: fair
  value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth.

---

## [7.5.4] — 2026-12-24 — *A bar named by default*
### Fixed
- **The shared default hover names a bar lying down.** A horizontal bar with no hover of its own was given the
  shared default, which formats the y value: on a bar lying down that is its name, so the hover printed "—"
  where the holding belonged (Samhita's Risk & Return Contribution read "— · −0.10%", fixed there in its own
  chart). The default now reads the figure from x and names the bar, "GOLDIETF: −0.28", so a chart added later
  without a hover cannot fall into it. Upright bars and hand-written hovers are unchanged.

---

## [7.5.3] — 2026-12-24 — *A bar hovers as itself*
### Fixed
- **A bar lying down hovers as itself.** A chart of horizontal bars took the shared x hover, which is headed
  by the x value: on a bar lying down that is its own length, so a hover read "7.237" over "Agriculture:
  7.2%". Such a chart now hovers one bar, named. A series named beside its hover reads "Read: −20", as every
  other line does, not Plotly's "Read : −20". Both rules sit in the shared chart helpers. The Flow tab's
  futures-build bars are one of them.

---

## [7.5.2] — 2026-12-23 — *Hovers in the family's hand*
### Fixed
- **A chart's hover reads as the family writes.** A date in a hover read as Plotly writes it, "Aug 11, 2026";
  it now reads "11 Aug 2026", "Mar 2026" for a monthly series, with the time for an intraday one, on every
  chart whose axis does not name its own format. A value that rounds to zero no longer carries a sign: "−0.00"
  and "+0.0%" read "0.00" and "0.0%", as in the family's tables. A value in the default hover keeps its
  thousands separator, "13,294.10" as on its axis, not "13294.10". The rules sit in the shared chart helpers,
  so every chart passes through them; they come from Vaaydo 7.5.1's Health chart.

---

## [7.5.1] — 2026-12-23 — *Health, in the family's hand*
### Fixed
- **The Health chart reads like the desk's other charts.** It was drawn without the desk's axes, so its ticks were
  faint, its gridlines black and a solid red zero line ran across it. It now takes the desk's axes, with the axis's
  own quiet zero line and the research level dotted in slate, as the desk draws a reference.
- **Its hover gives the figures as the table prints them.** Plotly's own read "Aug 11, 2026", "−737.1125μ" and
  "−0.03971636", with the name cut to "Score IC, 6 ..."; it now reads "11 Aug 2026 · Score IC, 6 months: −0.001
  (90%: −0.040 to +0.038)", and the band no longer shows a hover of its own. A value that rounds to zero carries no
  sign.
- **An amber Book health notice is in the caution colour,** as the Signal card paints amber; it read as routine
  news in the info colour. A red one already was.

---

## [7.5.0] — 2026-12-23 — *Health: is the edge still working?*
### Added
- **Health** opens System Data: two checks every evening, green / amber / red, neither of which changes a rule.
  **Signal:** the score's 6-month rank correlation (IC) with the next 10 sessions' market-neutral futures returns,
  against its research level (Jul 2024 – Dec 2025), with a 90% band and its 12-month value. **Returns:** the one-lot
  book's last 6 months against every 6-month stretch since 2019. A chart of the rolling IC against the research
  level, and a table of each of the score's six readings (6-month IC, t, research IC, whether its direction holds).
- **A notice at the top** of every Single Date run whenever either check is not green.
- **docs/DIAGNOSIS_2026.md:** the 2026 weakness classified, by a rule fixed before computing, as a flat patch
  on a weakening trend (the score's IC 0.064 → 0.048 → 0.009 across H2 2024, 2025, 2026; four of six readings
  keep their sign; the call-put IV spread is the one that turned).
### Fixed
- **The track record no longer stops at 17 Nov 2026.** The nightly refresh now extends it with each new session,
  replaying the same engine on the shipped data (which agrees day for day with the research book where they
  overlap in Q4 2026); it never rewrites the sessions it already holds. data/health.parquet is refreshed with it.

---

## [7.4.16] — 2026-12-16 — *Whole words on a button*
### Fixed
- **A button keeps its words whole.** A button's label broke anywhere once its column was narrower than one of
  its words, so a squeezed row could read "REFRES / H", "POSITI / ONS" or "BANKNI / FTY". A label now breaks only between
  words; a column holding a button may still shrink, but never below that button's longest word, and when a
  word cannot fit, the row wraps instead of squeezing it. The rule sits in the family's shared block, measured
  under every app's theme at 320, 390, 834 and 1024px in Paper and Slate.

---

## [7.4.15] — 2026-12-16 — *Checkbox on the line*
### Fixed
- **A checkbox's box sits level with its option.** Streamlit sets the box 4px under the top of its label,
  which centres a 16px box on a 24px line; the family's options are 12px type on an 18px line, so the box hung
  3.5px below its text and below the option's (?) mark. It now sits on the centre of the option's first line,
  1px down, worked out from the option's type size, with the option's line height set to match; a toggle's
  track moves the same way, and an option that wraps keeps its box on the first line.

---

## [7.4.14] — 2026-12-15 — *Legends under the chart*
### Fixed
- **Legends stay under the chart on a phone.** A legend was placed a fixed distance under the axis, in a 58px
  strip that holds one row. When it wrapped to two or three rows (a phone, and above all a phone turned to
  landscape) Plotly pulled it back inside the figure, over the lowest pane and its dates, and after a turn it
  kept the room it had made at the old width. It now stands on the figure's bottom edge, and Plotly keeps room
  for every row it is drawn with, at every width and after every turn: one row sits where it did, just under
  the dates; more rows take their height from the plot.
- **No room kept for an x title that is not there.** Every chart without an x title was given an empty one,
  and Plotly keeps about 40px under the axis for any title but its own default, an empty one too. That room is
  gone: a chart ends under its dates as its margin says, and a legend sits just under them.

---

## [7.4.13] — 2026-12-15 — *One input set*
### Fixed
- **One input set across the family.** Each app styled only the inputs it used, and any other input fell to
  Streamlit's static dark base: a near-black slab on Paper (a date picker in four apps, a multi-select in
  eight, a number's − and + in eight, a notes box in nine). The inputs an app did style disagreed between
  apps: white or grey fills (Vyāpti's As of was grey under a white Judge against), 34 to 40px tall, values at
  11, 12 or 16px. The shared block now carries one set for every app, used yet or not. A field is one bordered
  box, white on Paper and the recessed well on Slate, 40px tall, its value in the data face at 11px, the
  accent on focus; a number's − and + sit inside its box; a multi-select's values are quiet chips; the
  calendar is painted from tokens; a checkbox or toggle names its option in the reading face, with no square
  behind its (?). The set sits in a cascade layer, so no app's own field rule repaints a field, and Paper's
  white is a new `--well` token in LIGHT_TOKENS. In Vaaydo the rail's dropdowns and date boxes are white (they
  were grey) and the date boxes are 40px (34px).

---

## [7.4.12] — 2026-12-15 — *The help mark at the label's scale*
### Fixed
- **The help mark at the label's scale.** Streamlit draws the (?) that a `help=` puts beside a control's label
  at 16px: a 13px ring beside the family's 9-10px uppercase labels, more than twice their capitals and the
  largest thing in a rail of quiet labels (Vyāpti's Judge against and As of showed it). It is drawn at 12px,
  the size of the family's own (?) on a metric card, centred on the label's line.

---

## [7.4.11] — 2026-12-14 — *Alerts in the family's type and colours*
### Fixed
- **An alert reads in the family's type.** Streamlit's alerts (an error, a warning, a note, a success) were
  given the family's type on their box, sans at the small size, but the message inside is Streamlit markdown,
  and its wrapper sets Streamlit's own 16px Source Sans between the box and the text, so every message read in
  Streamlit's type, off the scale. The message now takes the box's type.
- **An alert shows its kind.** The rules that colour an alert by kind keyed on a `kind` attribute Streamlit
  does not set (it marks the kind on an inner element), so none of them matched: every alert wore the same
  neutral edge and fill, and an error read like a success. They key on the inner mark now: an error takes the
  short colour, a warning the caution colour, a note the system colour, a success the long colour.

---

## [7.4.10] — 2026-12-08 — *Zero reads as zero*
### Fixed
- **A figure that rounds to zero reads as zero.** A table coloured a signed cell by its unrounded value:
  +0.004 printed as 0.00 took the gain colour, and a column of zeros could read as a split between gains and
  losses (Pragyam's Style Attribution showed one). A cell that shows zero now takes no colour and no sign
  ("−0.00" is "0.00", "+0.0%" is "0.0%"), in the shared table and in every column it sign-colours.

---

## [7.4.9] — 2026-12-04 — *Every number signed with a minus*
### Fixed
- **Every signed number carries the typographic minus** (−0.97, not -0.97), as the family writes them. It
  is applied where numbers reach the screen rather than at each f-string that makes one: Streamlit's
  markdown (`ui.theme.typographic_minus`, installed once; HTML-aware: only text and title tooltips change,
  never a style or script, never a hyphen after a digit or letter, so dates and tickers keep theirs),
  the shared table's cell formatter, and the chart panel (hover values, bar and heatmap text, legend names,
  annotations; a hover field Plotly would print with a hyphen is formatted in Python instead).
- **Streamlit's Deploy button and ⋮ menu are gone** (`toolbarMode = "minimal"`), as across the family.

---

## [7.4.8] — 2026-12-01 — *A panel title keeps its words*
### Fixed
- **A panel title keeps its words.** A short title beside a long context shrank with it, so on a phone and an
  iPad the title broke mid-phrase (Sanket's *Sell · 3* read *Sell* above *· 3*; here and in Samhita, Swing and
  Arthagati too) while the context took the row. The title keeps its natural width; the context fills the rest of
  the row, or drops under the title when too little room is left. An empty right-hand slot no longer wraps onto a
  row of its own, which added 16px of empty band under the header. The shared fidelity block, in every member.

---

## [7.4.7] — 2026-11-30 — *A table's header on its panel*
### Fixed
- **A table's header sits on its panel's header band.** The table iframe began with 2px of top padding, a
  guard from before the panel header drew its own rule; it showed the panel's surface as a white strip
  between the grey header band and the grey column-header row of every table (plain on a phone: Vyāpti's
  Daily Breadth). The padding is gone from table_shell_css, so every bespoke table loses it too; the band's rule is the one line between them.

---

## [7.4.6] — 2026-11-29 — *Every closed trade on System Data, and as a CSV*
### Added
- **System Data lists every closed trade** since July 2024 under its summary figures, newest exit first: symbol
  (with the name it traded under if since renamed), side, entry price, date and contract, exit price, date and
  contract, sessions, legs, return and rupees for one lot, and the exit reason. Until now the list was only in
  Historical Range mode; Single Date showed the figures alone.
- **Closed trades (CSV)** joins the exports: plain numbers and ISO dates (signal, entry and exit dates and prices,
  both contracts' expiries, sessions, legs, quantity, return %, rupees for one lot, exit reason), ready for a
  spreadsheet. It follows the universe filter, as the table does.
### Fixed
- **A download no longer jumps the page back to Signals.** Clicking an export re-ran the app, which reset the tabs;
  every export now downloads without a re-run.
## [7.4.5] — 2026-11-25 — *Text keeps its size on an iPhone*
### Fixed
- **Text keeps its size on an iPhone.** iOS Safari enlarges the text of a block it judges too wide to read
  ("text autosizing"): a table that scrolls sideways with long lines in it was drawn with its prose
  columns, and their headers, at twice the size of the rest (found on Nivesa's Audit Trail). The page and
  every table's own iframe now keep the type scale as written (the shared fidelity block, and table_shell_css, which every table's iframe uses).

---

## [7.4.4] — 2026-11-24 — *The help icon, in step*
### Changed
- **The family's fidelity block, in step.** It gains the rule that makes a help icon's (?) follow its colour:
  Streamlit strokes the ring near-white at 60% whatever colour it is given, which all but hid it on Paper in
  Vyāpti, Pragyam, Arthagati, Nivesa and Anumaan. No widget here shows a help icon today; the block stays
  identical in every member, so the next one reads.

---

## [7.4.3] — 2026-11-24 — *The family's tab icon*
### Fixed
- **The browser tab carries the family's mark.** The tab showed a "⚡" emoji while every other
  member shows Tattva's cobalt ring-and-line icon; it now uses the same bytes as theirs, so the
  family's tabs read as one set.

---

## [7.4.2] — 2026-11-20 — *Pragyam Levels in its phase; one box per tooltip*
### Fixed
- **The progress card puts Pragyam Levels in Book & Flow.** 7.4.0 gave the levels their own run step
  but not a place in the card's phase table, so the card fell back to the step's percentage and
  showed it under Positioning ("Phase 2 of 4"). The levels are the stops and ranges the book replays
  with: the step now reads "Phase 3 of 4 · Book & Flow", ahead of the ban list and the replay. The
  phase table and the step table list the steps in the order the run takes them (the ban list
  before the replay, as 7.4.0 reordered them).
- **A tooltip is one box, in the family's note type.** Every `help=` tip, the rail's refresh hint
  among them, drew a box inside a box: the tooltip rule styled the tip and the wrapper Streamlit
  nests in it alike, so it had two borders, two shadows and its padding twice. Its words kept
  Streamlit's own markdown type (Source Sans, 14px), so a two-sentence hint stood 250px tall in a
  narrow column. The wrapper is plain again and the words take the 10px mono note tier the rule
  always asked for: the same hint is one box, about half as tall, with every line inside it.
### Docs
- The README's version badge reads the current release (it still read 7.3.8).

---

## [7.4.1] — 2026-11-20 — *Reset book withdrawn*
### Removed
- **Reset book** (added in 7.4.0) is withdrawn: the rail control, the `?book=` link setting,
  `scripts/reset_book.py` and `data/book.json`, the "Book since" line and Book-tab summary, and the
  ledger's start-date hook. The book is again the one model book since Jul 2024. Everything else in
  7.4.0 stays: Refresh data, stops without Yahoo, reported carried levels, India VIX from NSE, and
  the run-log changes.

---

## [7.4.0] — 2026-11-20 — *Refresh, reset, and stops without Yahoo*
### Added
- **Refresh data** (rail, after a run): looks for NSE sessions published since the run, re-reads the
  F&O ban list, index lists and holiday list, and runs again with the same settings; a notice says
  whether a newer session arrived.
- **Reset book** (rail, F&O Stocks, Single Date): the book starts flat at a chosen session's close and
  takes every name the model holds at the next open; P&L, closed trades and stops count from there,
  signals keep their history. Stopped-out names waiting to re-arm stay out. Saved in the page link
  (`?book=YYYY-MM-DD`); `scripts/reset_book.py` sets the app's default (`data/book.json`).
- **`data/history.parquet`**: the daily OHLC Pragyam's levels are computed from (stocks in F&O, from
  Nov 2019), written by the nightly refresh from the same frame it computes the levels with.
### Fixed
- **Stops for a session after the bundle no longer depend on Yahoo.** Between NSE's evening file
  (~18:00 IST) and the nightly refresh, a run computed that session's Pragyam levels by downloading
  ten years of Yahoo history for every symbol ever scored: a minute on a fresh container, and on
  Streamlit Cloud Yahoo often refused (HTTP 429 / 401). The refusal was swallowed and the previous
  session's levels carried silently under "✓ done". Levels now come from the shipped history plus
  NSE's own bar for the session (about 11 s, no Yahoo), for the stocks in F&O that day only.
- **A level that cannot be computed is said**: a warning in the run log, a note on the screen, and a
  "Stop levels" line in the result card naming the session whose levels carry.
- **India VIX comes from NSE, not Yahoo.** The desk called Yahoo for VIX on every run, even with the
  bundle current, and the nightly refresh rewrote the whole series from it. Both now read India VIX
  from NSE's daily index-close file (the one the breadth panel already reads), appending only new
  sessions; a session whose VIX cannot be read is noted on the desk. The shipped series had 18
  sessions missing (2019–2026) and a blank 19 Nov 2026 (Yahoo's not-yet-posted bar): all filled
  from NSE, which matches the existing values exactly where both exist.
### Changed
- The run log has its own **Pragyam Levels** step (the time it took was reported under "Replaying the
  Book"). The result card says "Closed trades … since Jul 2024" (or since the reset), "Orders … at the
  next open", and a separate "Next roll" line.

---

## [7.3.8] — 2026-11-19 — *The appearance switch at the foot*
### Changed
- **The appearance switch sits at the foot on every screen.** Streamlit ends the rail with 96px of
  padding, so the switch "pinned to the foot" floated well above it on every screen, and on a rail
  taller than the screen it sat below the fold. The rail now ends 16px under the switch (plus a
  phone's home-bar inset), and the switch is pinned: where the rail scrolls, it stays at the foot
  on the rail's own ground and the controls pass behind it. A rail that carries the page list pins
  it on a desktop at least 820px tall; on a smaller screen it is the rail's last item, 16px from
  its end, so a long page list never leaves it half-hidden over the controls.

---

## [7.3.7] — 2026-11-19 — *The landing page in three segments*
### Changed
- **The landing page reads as Arthagati's.** Below the masthead and the claim, three segments in
  one order: **Engines** (the three parts of the system, each a plain paragraph on what it does
  and why it matters, then three short facts), **Inputs & Scope** (what it can be pointed at and
  the history behind it) and **Run Outputs** (the four things a run puts on screen). It ran
  Coverage, System, What a Run Returns: scope before the system it bounds. Each section now opens
  with one sentence saying what it holds.
- **Plain words.** The copy says what each part does and why it matters, without the internal
  shorthand it carried ("Sharpe 0.85" (now the record as a yearly return), four-row fact lists). A
  method's name stays only where it helps the reader.
- **One height, one row.** The three panels are one grid, so they stand at one height with their
  facts on one baseline (as Streamlit containers each sized to its own copy, the longest panel
  stood taller); the four output cards sit in one row, then two by two, then one per row on a
  phone (they wrapped three and one, the fourth alone on its row).

---

## [7.3.6] — 2026-11-18 — *The family console*
### Changed
- **One console, shared by the family.** `vaaydo/logger_config.py` is now the family console, the same file
  in all nine apps, as the fidelity block of `theme.css` is for the page. Seven consoles had grown
  from one design (five copies of the same module, two more embedded in Samhita and Swing) and
  drifted: rules 60 and 70 wide, phases written three ways, timers rounded to whole seconds
  ("[0s]"), colour codes written into captured logs, a second run id printed under the first.
- **One grammar.** The product's banner once per process; a run's masthead (title, version, one
  run id, its start); its inputs in a labelled block; numbered phases with their time; numbered
  steps that close with what they produced and how long they took; labels in one column, long
  values wrapping under it at 72 columns; ✓ ⚠ ✗ ℹ in their colours; result cards; and a closing
  line, RUN COMPLETE or RUN FAILED, with the run's time and its warning and error counts.
- **Library output joins the run.** yfinance's HTTP errors (`HTTP Error 401: Unauthorized{"finance":
  …}`), its "possibly delisted" notices and Python warnings (a pandas RuntimeWarning with its full
  site-packages path) printed raw into the middle of a run. Each now arrives as one dimmed ⚠ line
  naming its source, once per run, counted as a warning.
- **Colour only on a terminal**, so a captured log is plain text (`NO_COLOR` / `FORCE_COLOR` honoured).
- **VAAYDO wrote nothing of its own to the terminal** (only yfinance's raw errors). Every computed
  run, screener or index desk, is now a family run: its request, each engine step numbered and
  timed, a result card (orders, book, watchlist, contracts, closed trades, the ban list, renames;
  the desk's readings and tests) and the engine's notes. A run served from the hour's store
  prints nothing.

---

## [7.3.5] — 2026-11-18 — *A progress bar that moves*

An audit of the run's progress card against every member's, step by step on real runs.

### Fixed
- **The bar moves on the first run of the hour.** A run of the latest session, and every index
  desk run, was cached by decorating the engine, and a decorated engine cannot take the progress
  callback: the card sat on "loading the bundle · 3%" (the desk on "reading the index chains ·
  5%") for the whole computation, then jumped to 100%. Finished runs are now kept by hand, for
  the hour as before, so the first run reports every step and a repeat is instant. A past date is
  kept the same way (it was recomputed on every click).
- **Every step has the family's detail line**, saying what the step is working on: "Fetching
  NSE Files · F&O bhavcopy · the sessions the bundle lacks", "Replaying the Book · fills, rolls,
  stops · one lot each", "Option Chains · OI by strike · dealer gamma · IV smile". The card was
  the family's without its third line (78px against every member's 97).
- **The desk's steps run forward.** "Verdicts · 90%" was reported before "Market Breadth ·
  85%"; it now follows the breadth read, where its work is.
- **The phases name the work and never step back.** The desk's steps were unknown to the phase
  table, so its card guessed a phase from the percentage; it now reads Data → Readings →
  Evidence → Final Assembly. The screener's ban-list check (55%) was filed under Positioning,
  after the book replay (45%) had already moved the card to phase 3; it is part of Book & Flow.
  A phase no step reported ("reading option chains") is gone.
- A table's label column is never re-read as a numeric column, whatever its values; the rule
  now goes to every family member.

---

## [7.3.4] — 2026-11-18 — *Paper first*

### Changed
- **Paper is the first-run appearance**, as in Tattva, Nishkarsh, Nivesa, Pragyam, Arthagati,
  Samhita and Swing; the switch reads PAPER · SLATE. VAAYDO had inherited Sanket's Slate-first
  order. A choice once made is kept for the session, as before. Streamlit's native layer stays
  on the dark base, as in every member: the stylesheet is built Slate-first and Paper's tokens
  reclaim the natives.

---

## [7.3.3] — 2026-11-18 — *The index picker without its label*

### Changed
- **The NIFTY · BANKNIFTY picker has no visible label**, as no segmented control in the family
  does (the chart-window strip, the appearance switch). The options name themselves, and every
  chart under the picker names its index. Shown, the "INDEX" label sat inside the control's
  bordered track, so the box carried an empty band above and to the right of the buttons; the
  track now wraps the two buttons alone. The label is kept for screen readers.

---

## [7.3.2] — 2026-11-18 — *Sides in their ink, positions by the day they opened*

An audit of every table for the order its rows come in and for how it says a side.

### Changed
- **Positions newest first, by the day each was opened.** The book came in the engine's order:
  entries, then every long A–Z, then every short A–Z, so a position opened yesterday sat
  wherever its letter put it (and the subtitle claimed "the positions held longest"). Every
  position-like table now reads newest first: tomorrow's entries, then each position by its
  entry date, the stronger signal first on a tie. The orders to enter, exit and roll, and the
  contract-legs picker, follow the same rule. Long and short are no longer grouped; the side is
  told by its ink. The engine's own order (and the CSV exports) are unchanged.
- **A side in its ink, written one way.** ▲ LONG in the long ink and ▼ SHORT in the short ink,
  BUY and SELL likewise in the order cells (both words in a roll), and the ▲ / ▼ of every state
  (▲ NEW, READY ▼) in Option flow and the Screen. Only the token is inked, and the glyph and the
  word stay, so a side is never told by colour alone; P&L keeps its own sign colour. The side
  was written four ways ("▲ LONG", "LONG", "long ▲", "long"); it is "▲ LONG" / "▼ SHORT" in
  every table, the index desk's paper side included.
- **Stopped out: most recent stop first** (it came in the screen's order). By Industry says
  its order (largest net first).

### Fixed
- **One minus sign.** Rupee amounts printed "−" (U+2212) beside percentages, prices and points
  printing "-", in the same rows; every number now uses one.
- **The evidence table in its registered order** (H1, H1b, H2 … H10, H11, H12): read as text it
  ran H1, H10, H11, H12, H1b, H2.
- **NIFTY before BANKNIFTY** in the paper-candidate and premium-selling tables, as everywhere
  else on the desk (alphabetical put BANKNIFTY first).

---

## [7.3.1] — 2026-11-18 — *The family's cold start*

7.3.0 brought the analysis pages into the family and left the landing page as it was; set
beside the others it was plainly a different product's front door. It is now built the way
Sanket's, Tattva's and Nishkarsh's are.

### Changed
- **The masthead.** The page opened straight on its claim; it now opens, as every member's
  does, on the wordmark (VAA·YDO in the accent) over its mono subtitle and a rule: "F&O Trade
  Screener · Option Positioning · Stock Futures".
- **One line on what to do**: "Pick a universe, a mode and a date in the rail, then Run." The
  two universes are now the first two Coverage cards.
- **Three sections, the family's three.** Coverage (F&O stocks, the index desk, history),
  System (signal, risk, book) and What a Run Returns (tonight's orders, the book, the market
  around it, the record). The five-card "What It Takes" strip that led the page is gone as a
  section: its numbers are the system panels' spec rows (the record and the worst drawdown
  computed from the track record, as before), so the three panels carry four rows each and
  stand at one height.
- **The family's footer**: "© 2026 VAAYDO · @thebullishvalue · v7.3.1 · the time drawn, IST"
  on every page. The line it replaced ("decision support, not investment advice") is a note
  under System Data's definitions.
- A failed run is reported under the masthead on the cold start and under the command bar on
  a loaded page, as in Sanket (it printed above everything).

---

## [7.3.0] — 2026-11-18 — *One family*

VAAYDO's design system already came from Sanket's, file for file; what had not come with it
was the way the family composes a page. Every view was measured against the family's
changelogs and rebuilt where it differed, then scanned as the family is: every page and tab
at 1440, 834 and 390px in Slate and Paper for clipped, overlapping or unreadable text, every
chart's tooltips for raw numbers, and every text element for its face, size and case. Nothing
the engines compute changed.

### Changed
- **Every table is a panel.** Twenty-seven tables sat bare under a section header, without the
  family's header band. Each now sits in a panel whose band carries its context (universe ·
  as-of date · units, or what the table is), as every chart already did.
- **Numbers read as numbers.** A table of prices, P&L and percentages arrives pre-formatted as
  text (₹ lakh, signs, units), and the table read text as prose: left-aligned in tertiary ink,
  so "1,901.70" and "+₹25,575" looked like labels. A column whose every value is a written
  number is now a numeric column, right-aligned in the primary ink, and a signed one (P&L,
  return, change, net) takes its sign's colour.
- **The tickets lead with what a trader acts on.** Positions read quantity, last, P&L, return,
  stop and risk first, then where the position came from; exits read P&L and return before the
  reason. Order cells carry side, shares and contract ("BUY 325 · FUT 29 Dec 26"); "market,
  next open" and "both at the close" are each table's context, not every row's.
- **Tabs carry their counts**, as Sanket's do: Signals · tonight's orders, Book · positions
  after the next open, Watchlist · names near an entry; Trades · n in a range.
- **Every tab opens with a section header and a one-line subtitle**, and every section title is
  in Title Case ("What It Takes, What to Expect", "By Industry", "Futures Build-Up, Five
  Sessions", "Rejected Myths"). Copy that floated between blocks became the family's note
  under the block it explains, or the subtitle of its section.
- **The appearance switch is the family's**: a Slate / Paper segmented control at the foot of
  the rail, held in a durable session key and read before anything is styled (it was a radio
  in Streamlit's own sans, under the run button, re-run from a widget key).
- **The index picker is a segmented control** (NIFTY · BANKNIFTY) on Gamma & OI, Volatility
  and Futures; it was a radio in Streamlit's own 16px sans.
- **The Long / Short / Exits cards** take the family's tones: the long card's rule and ▲ in
  the long ink, the short card's in the short ink.
- The run button reads RUN DESK for the index desk in either mode (a range read RUN HARVEST).
- The position picker on Book is a third of the width; the leg table sits under a one-line
  summary of the position.

### Fixed
- **Charts on Paper have readable axes.** No chart was given the family's axis grammar
  (`style_axes`), so every axis kept Plotly's dark-theme defaults: on Paper the tick labels were
  near-white on white and the gridlines heavy black. All nineteen charts now take it: hairline
  grids, the type scale's ticks, the crosshair, in both appearances.
- **Reference-line labels no longer collide.** A label whose line sits within an eighth of the
  axis of the previous one drops a row, so max pain, the gamma flip and spot stack instead of
  printing over each other ("flipspot" at full width, "max pain" over "gamma flip" on a tablet).
- The track record's shaded validation period is labelled "validation period"; what it means
  moved to the section's subtitle (the long label ran 149px past the plot on a phone).
- The futures build-up chart reads top to bottom in the order its states are listed.
- A missing reading in the Screen's rank column is a dash, explained in a note, not a sentence
  in a numeric column.

### Shared with the family (the fidelity block in `ui/theme.css`)
- **The appearance switch reaches the rail's foot.** The rail's content column was only as
  tall as its content, and Streamlit 1.52 wraps a keyed container in a layout wrapper, so the
  switch stayed under the run button in every app with a short rail.
- A set card keyed by a side's glyph (`side`) inks the glyph in that side's colour.

---

## [7.2.0] — 2026-11-18 — *Audits*
- Coherence, system and UX audits: every leg checked against the exchange files, the simulator
  and the live ledger made identical, one lot per position (no capital sizing), orders-first
  Signals, a ranked watchlist, horizon-labelled flow, rupee range mode, desk wording.
- `panchang`: the input-update routine (holiday list, sector map, data freshness).

## [7.1.0] — 2026-11-18
- NIFTY breadth from NSE's own files; NIFTY evidence at Nishkarsh's standard of inference.

## [7.0.0] — 2026-11-17
- The index desk (NIFTY, BANKNIFTY): chain, gamma, volatility, futures, participants and the
  evidence; F&O ban-list realism.

## [6.2.0] — 2026-11-17
- A Sanket-style F&O trade screener on the family's Graphite design system: order blotter,
  real entries, trailing stops (stop look-ahead fixed).

## [6.0.0] — 2026-11-17
- The option-positioning futures curator.

## [5.0.0] — 2026-11-17
- An evidence-gated F&O desk on real NSE prices.
