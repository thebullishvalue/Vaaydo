"""
The data that ships with the repo, so the app starts in seconds on Streamlit Cloud:

    data/opi_inputs.parquet    option-positioning inputs per stock per session
    data/futures.parquet       every stock future's open/close/lot per session (the ledger's prices)
    data/pragyam.parquet       Pragyam's levels per stock per session (stop ratios, range, trend, regime)
    data/sectors.parquet       symbol -> industry (NSE NIFTY 500 list)

All from July 2024 on. `refresh()` appends sessions published since the bundle ends
(run nightly by .github/workflows/refresh.yml). The app fills anything newer itself.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .clock import today_ist
from .config import UA
from .data import bhavcopy

ROOT = Path(__file__).resolve().parent.parent / "data"
START = pd.Timestamp("2024-07-08")
FUT = ROOT / "futures.parquet"
PRG = ROOT / "pragyam.parquet"
SECT = ROOT / "sectors.parquet"
INPUTS = ROOT / "opi_inputs.parquet"
PRAGYAM_ANCHOR = START - pd.Timedelta(days=1700)      # 11 Nov 2019: the warm-up start of the shipped levels
HIST = ROOT / "history.parquet"     # daily OHLC of the stocks in F&O, from PRAGYAM_ANCHOR: what Pragyam runs on


def sessions_only(h: pd.DataFrame) -> pd.DataFrame:
    """Drop bars on weekends and listed NSE holidays: Yahoo repeats the previous bar on some holidays (15 Jan 2026),
    which Pragyam would read as a zero-return session. (NSE's rare special weekend sessions, such as the Budget-day
    Saturday of 1 Feb 2025, are left out everywhere in the bundle, so the calendar stays one calendar.)"""
    if h is None or h.empty:
        return h
    from . import nse_calendar
    d = pd.to_datetime(h["date"])
    hol = set(pd.to_datetime(list(nse_calendar.listed())))
    return h[(d.dt.weekday < 5) & ~d.isin(hol)]


def extended_history(symbols, until, events=None, renames: dict | None = None, yahoo_for_new: bool = False) -> pd.DataFrame:
    """The shipped price history carried to `until` with NSE's own bars, and made continuous across the splits,
    bonuses, rights issues and special dividends since it ends (vaaydo/corporate.py). One function for the nightly
    refresh and the live run, so both compute the same levels. The shipped history was cleaned once against NSE's
    closes; downloading it again would bring back Yahoo's misdated adjustments. `yahoo_for_new`: a stock that has
    just joined F&O gets its past from Yahoo."""
    from . import corporate as C
    from .data import history
    until = pd.Timestamp(until)
    h = pd.read_parquet(HIST)
    h["date"] = pd.to_datetime(h["date"])
    if renames:
        h["symbol"] = h["symbol"].replace(renames)
    h = h[h["symbol"].isin(set(symbols)) & (h["date"] <= until)].drop_duplicates(["symbol", "date"], keep="last")
    end = h["date"].max()
    gap = len(pd.bdate_range(end + pd.Timedelta(days=1), until)) + 2
    old = history.fill_from_nse(h, sorted(set(h["symbol"])), until, lookback=max(10, gap))
    old = C.back_adjust(old, events if events is not None else C.default_events(), after=end)
    new = sorted(set(symbols) - set(h["symbol"]))
    if new and yahoo_for_new:
        y = history.load(new, refresh=True, until=until)          # already carries its own past adjustments
        old = pd.concat([old, y[[c for c in y.columns if c in old.columns]]], ignore_index=True)
    return old.reset_index(drop=True)


def write_history(h: pd.DataFrame, symbols) -> None:
    """Ship the price history Pragyam's levels were computed from, so a live run computes the
    sessions after the bundle from it plus NSE's own bars, with no call to Yahoo."""
    x = sessions_only(h[h["symbol"].isin(set(symbols))]).copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x[x["date"] >= PRAGYAM_ANCHOR][["date", "symbol", "open", "high", "low", "close"]]
    x.sort_values(["symbol", "date"]).to_parquet(HIST, index=False, compression="zstd")


def futures_rows(days) -> pd.DataFrame:
    f = bhavcopy.load_range(list(days), columns=["date", "inst", "symbol", "expiry", "open", "close", "lot"],
                            filters=[("inst", "==", "STF")])
    if f.empty:
        return f
    f = f.drop(columns="inst")
    f["date"] = pd.to_datetime(f["date"])
    f["expiry"] = pd.to_datetime(f["expiry"])
    f["symbol"] = f["symbol"].astype(str)
    for c in ("open", "close"):
        f[c] = f[c].astype("float32")
    f["lot"] = f["lot"].astype("int32")
    return f


def pragyam_rows(symbols, since: pd.Timestamp, until: pd.Timestamp | None = None, history_df=None,
                 events=None) -> pd.DataFrame:
    """Pragyam's daily levels, as ratios to the close, for dates in [since, until]."""
    from . import pragyam as PG
    from .data import history
    from . import corporate as C
    h = history_df if history_df is not None else history.load(sorted(symbols), until=until)
    h = C.back_adjust(sessions_only(h), events if events is not None else C.default_events())   # demerger gaps are not volatility
    out = []
    for s, d in h[h["symbol"].isin(symbols)].groupby("symbol"):
        d = d.set_index("date").sort_index()[["open", "high", "low", "close"]]
        if until is not None:
            d = d[d.index <= until]
        # Pragyam calibrates adaptively, so its output depends on where the run starts: start every
        # run at one fixed date (the bundle's own warm-up start) so a session's level is the same
        # whether it was computed in the original build, a nightly refresh or a live run
        d = d[d.index >= PRAGYAM_ANCHOR]
        if len(d) < 300:
            continue
        R = PG.run(d)
        R = R[R.index >= since]
        c = d["close"].reindex(R.index)
        out.append(pd.DataFrame({
            "date": R.index, "symbol": s, "close": c.values.astype("float32"),
            "stopL_r": (R["stopL"] / c).values.astype("float32"), "stopS_r": (R["stopS"] / c).values.astype("float32"),
            "lo_r": (R["lower"] / c).values.astype("float32"), "up_r": (R["upper"] / c).values.astype("float32"),
            "trend": R["T"].values.astype("float32"), "reg": R["reg"].values.astype("float32"),
            "sig": R["sig"].values.astype("float32")}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def sectors() -> pd.DataFrame:
    import io
    import requests
    r = requests.get("https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
                     headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    x = pd.read_csv(io.StringIO(r.text))
    return x.rename(columns={"Symbol": "symbol", "Industry": "industry", "Company Name": "name"})[["symbol", "name", "industry"]]


def build_all(progress=print) -> None:
    from . import signal
    from .data import store
    days = [d for d in bhavcopy.available_days() if pd.Timestamp(d) >= START]
    futures_rows(days).to_parquet(FUT, index=False, compression="zstd")
    progress(f"futures: {len(days)} sessions")
    syms = sorted(set(pd.read_parquet(INPUTS)["symbol"]) | set(pd.read_parquet(FUT)["symbol"]))
    pragyam_rows(syms, START).to_parquet(PRG, index=False, compression="zstd")
    progress("pragyam done")
    sectors().to_parquet(SECT, index=False)
    progress("sectors done")


def refresh(progress=print) -> None:
    """Append sessions published after the bundle ends (inputs, futures, Pragyam)."""
    from . import signal
    from .features import day_features
    have = pd.read_parquet(INPUTS)
    have["date"] = pd.to_datetime(have["date"])
    last = have["date"].max().date()
    new_days = []
    d = last + timedelta(days=1)
    while d <= today_ist():
        if d.weekday() < 5 and bhavcopy.fetch_day(d) is not None:
            new_days.append(d)
        d += timedelta(days=1)
    if not new_days:
        progress(f"nothing new after {last}")
        fill_gaps(progress)                 # a file that failed on an earlier night is tried again
        return
    rows = []
    for d in new_days:
        f = day_features(d)[["date", "symbol", *signal.INPUTS]]
        for c in signal.INPUTS:
            f[c] = f[c].astype("float32")
        rows.append(f)
    pd.concat([have, *rows], ignore_index=True).drop_duplicates(["date", "symbol"], keep="last") \
        .to_parquet(INPUTS, index=False, compression="zstd")
    F = pd.read_parquet(FUT)
    pd.concat([F, futures_rows(new_days)], ignore_index=True).drop_duplicates(["date", "symbol", "expiry"], keep="last") \
        .to_parquet(FUT, index=False, compression="zstd")
    from . import corporate as C           # corporate events of the new sessions; a failure here stops the refresh:
    prev = last if bhavcopy.fetch_day(last) is not None else None      # a missed demerger or dividend is a wrong book
    if prev is None:
        raise RuntimeError(f"NSE's file for {last} could not be read: corporate events cannot be checked")
    ev = C.detect(new_days, bhavcopy.load_day, prev=prev)
    if len(ev):
        old_ev = pd.read_parquet(C.EVENTS) if C.EVENTS.exists() else ev.iloc[0:0]
        pd.concat([old_ev, ev], ignore_index=True).drop_duplicates(["date", "symbol", "kind"], keep="last") \
            .to_parquet(C.EVENTS, index=False)
        progress(f"corporate events: {', '.join(f'{s} {k} {v:g}' for s, k, v in zip(ev['symbol'], ev['kind'], ev['value']))}")
        for x in C.unexplained(ev).itertuples():
            progress(f"WARNING: {x.symbol} {x.date:%d %b %Y}: strikes changed in a way neither a dividend nor a ratio explains")
    C.default_events.cache_clear()
    P = pd.read_parquet(PRG)
    Fb = pd.read_parquet(FUT, columns=["date", "symbol"])
    Fb["date"] = pd.to_datetime(Fb["date"])
    recent = sorted(Fb["date"].unique())[-60:]
    from . import renames as RN
    ren = RN.detect(pd.read_parquet(FUT))
    syms = sorted({ren.get(x, x) for x in Fb.loc[Fb["date"].isin(recent), "symbol"]})   # in F&O now, current names
    events = C.load(ren)
    h = extended_history(syms, new_days[-1], events, ren, yahoo_for_new=True)
    newp = pragyam_rows(syms, pd.Timestamp(new_days[0]), until=pd.Timestamp(new_days[-1]), history_df=h, events=events)
    write_history(h, syms)
    have = set(newp.loc[pd.to_datetime(newp["date"]) == pd.Timestamp(new_days[-1]), "symbol"]) if len(newp) else set()
    lost = sorted(set(syms) - have)
    if lost:
        progress(f"WARNING: no Pragyam level on {new_days[-1]} for {len(lost)} stocks: {', '.join(lost[:20])}")
    pd.concat([P, newp], ignore_index=True).drop_duplicates(["date", "symbol"], keep="last") \
        .to_parquet(PRG, index=False, compression="zstd")
    progress(f"bundle now ends {new_days[-1]}")
    refresh_index(new_days, progress)
    try:                                   # the book's health and the track record's new sessions (never fails the refresh)
        from . import health
        health.refresh(progress)
    except Exception as e:
        progress(f"WARNING: health not refreshed ({type(e).__name__}: {e})")


def refresh_index(new_days, progress=print) -> None:
    """Append the index desk's readings, participant OI, the F&O ban list and India VIX."""
    from . import indices as I
    p = ROOT / "index_panel.parquet"
    if p.exists():
        P = pd.read_parquet(p)
        rows = [r for d in new_days for r in I.day(d)]
        if rows:
            pd.concat([P, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["date", "symbol"], keep="last") \
                .to_parquet(p, index=False, compression="zstd")
    fx = ROOT / "index_futures.parquet"
    if fx.exists():
        X = pd.read_parquet(fx)
        add = [I._fut_day(d) for d in new_days]
        add = [a for a in add if len(a)]
        if add:
            X = pd.concat([X, *add], ignore_index=True)
            X["date"] = pd.to_datetime(X["date"])
            X["lot"] = X["lot"].where(X["lot"] > 0)
            X.drop_duplicates(["date", "symbol", "expiry"], keep="last").to_parquet(fx, index=False)
    br = ROOT / "breadth_nse.parquet"
    if br.exists() and p.exists():
        from . import breadth as BR
        raw = pd.read_parquet(br)
        P = pd.read_parquet(p)
        spot = P[P["symbol"] == "NIFTY"].assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")["spot"]
        BR.extend_live(raw, spot, [pd.Timestamp(d) for d in new_days]).to_parquet(br, index=False, compression="zstd")
    fill_gaps(progress)
    progress("index desk data refreshed")
    # the holiday list drives sessions-to-expiry beyond the last file: warn while it is provisional
    hol = pd.read_csv(ROOT / "nse_holidays.csv")
    prov = hol[hol["source"].astype(str).str.startswith("PROVISIONAL")]
    nxt_year = str(today_ist().year + (1 if today_ist().month == 12 else 0))
    if len(prov) or not hol["date"].astype(str).str.startswith(nxt_year).any():
        progress(f"WARNING: data/nse_holidays.csv has {len(prov)} provisional dates; update it from NSE's holiday circular")


GAP_SESSIONS = 15           # how far back a missing file is tried again


def fill_gaps(progress=print) -> None:
    """Participant OI, the F&O ban list and India VIX: append every recent session a file lacks, the new ones and any
    whose download failed on an earlier night. What NSE still does not serve is reported and stays missing: a ban list
    that could not be read is never stored as a day without bans."""
    from . import banlist, indices as I
    F = pd.read_parquet(FUT, columns=["date"])
    recent = sorted(pd.to_datetime(F["date"]).unique())[-GAP_SESSIONS:]

    def lacking(path):
        x = pd.read_parquet(path)
        x["date"] = pd.to_datetime(x["date"])
        have = set(x["date"])
        return x, [pd.Timestamp(d) for d in recent if d not in have]

    def participant(d):
        x = I.participant_day(d.date())
        return None if x is None or x.empty else x

    def bans(d):
        x = banlist.day(d.date())
        return None if x is None else pd.DataFrame({"date": d, "symbol": [*x, ""]})      # "" records that it was read

    def vix(d):
        x = I.vix_nse([d])
        return None if x.empty else x.rename("vix").rename_axis("date").reset_index()

    for name, label, read in (("participant_oi", "participant OI", participant), ("banlist", "F&O ban list", bans),
                              ("vix", "India VIX", vix)):
        p = ROOT / f"{name}.parquet"
        if not p.exists():
            continue
        x, need = lacking(p)
        got, failed = [], []
        for d in need:
            try:
                r = read(d)
            except Exception:
                r = None
            got, failed = (got + [r], failed) if r is not None else (got, failed + [d])
        if got:
            pd.concat([x, *got], ignore_index=True).drop_duplicates().sort_values("date", kind="stable").to_parquet(p, index=False)
        if failed:
            progress(f"WARNING: {label} missing for {', '.join(f'{d:%d %b %Y}' for d in failed)}; tried again tomorrow")
