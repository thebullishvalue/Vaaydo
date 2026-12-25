"""
Corporate events that NSE's futures file does not adjust for: demergers.

On a split or bonus NSE adjusts the running futures contract (lot ÷ f, price × f), which book.corporate_action_factors
reads from the lot change. On a demerger it does not: the futures contract keeps its id, its lot and its unadjusted
previous close, and the price simply opens at the ex-demerger level (40-66% lower in 2025-26). What does change is
the option chain: every strike is replaced by a new grid around the new price. A genuine crash keeps most strikes
(68-93% on the ten worst days since Jul 2024); each demerger kept none (docs/AUDIT.md, fifth pass).

A reset is therefore: for an option expiry listed on both sessions, no strike survives, and the near futures
contract's close moved by at least 15%. The book closes a position held into a reset at the last close before it
(the gap is not profit or loss: SEBI's framework keeps a holder's position value across a corporate action), and
the signal's ordinary rules re-enter it. Pragyam's price history is back-adjusted across it, so its volatility does
not read the gap as a move.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data"
EVENTS = ROOT / "corporate_events.parquet"
MIN_GAP = 0.15


def detect_day(prev: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Resets on `cur`'s session against the session before. Inputs: one day's slim F&O bhavcopy each
    (columns inst, symbol, expiry, strike, otype, close)."""
    out = []
    opt = lambda x: x[x["otype"].isin(["CE", "PE"])]
    a, b = opt(prev), opt(cur)
    fa = prev[prev["inst"] == "STF"].sort_values("expiry").groupby("symbol")["close"].first()
    fb = cur[cur["inst"] == "STF"].sort_values("expiry").groupby("symbol")["close"].first()
    for s in sorted(set(a["symbol"]) & set(b["symbol"]) & set(fa.index) & set(fb.index)):
        xa, xb = a[a["symbol"] == s], b[b["symbol"] == s]
        common = sorted(set(xa["expiry"]) & set(xb["expiry"]))
        if not common:
            continue
        e = common[0]
        ka = set(np.round(xa.loc[xa["expiry"] == e, "strike"].astype(float), 2))
        kb = set(np.round(xb.loc[xb["expiry"] == e, "strike"].astype(float), 2))
        if not ka or not kb:
            continue
        gap = float(np.log(fb[s] / fa[s])) if fa[s] > 0 and fb[s] > 0 else np.nan
        if not (ka & kb) and np.isfinite(gap) and abs(gap) >= np.log(1 + MIN_GAP):
            out.append({"date": pd.Timestamp(cur["date"].iloc[0]) if "date" in cur else pd.NaT, "symbol": s,
                        "kind": "reset", "ratio": float(np.exp(gap)), "strikes_before": len(ka), "strikes_after": len(kb)})
    return pd.DataFrame(out, columns=["date", "symbol", "kind", "ratio", "strikes_before", "strikes_after"])


def classify(events: pd.DataFrame, ca: dict) -> pd.DataFrame:
    """kind = 'split_bonus' where the futures lot changed that day (book.corporate_action_factors already adjusts
    it, and its factor matches the reset's price ratio), else 'demerger'."""
    if events is None or events.empty:
        return events
    e = events.copy()
    e["date"] = pd.to_datetime(e["date"])
    e["kind"] = ["split_bonus" if ca.get((d, s)) else "demerger" for d, s in zip(e["date"], e["symbol"])]
    return e


def detect(days, load_day) -> pd.DataFrame:
    """Resets over consecutive sessions `days` (sorted dates), reading each with `load_day(date)`."""
    rows, prev = [], None
    for d in days:
        cur = load_day(d)
        cur = cur.assign(date=pd.Timestamp(d))
        if prev is not None:
            r = detect_day(prev, cur)
            if len(r):
                rows.append(r.assign(date=pd.Timestamp(d)))
        prev = cur
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "symbol", "kind", "ratio",
                                                                                   "strikes_before", "strikes_after"])


def load(renames: dict | None = None) -> pd.DataFrame:
    """The shipped events, with symbols under their current names."""
    if not EVENTS.exists():
        return pd.DataFrame(columns=["date", "symbol", "kind", "ratio"])
    e = pd.read_parquet(EVENTS)
    e["date"] = pd.to_datetime(e["date"])
    if renames:
        e["symbol"] = e["symbol"].astype(str).replace(renames)
    return e


def reset_set(events: pd.DataFrame) -> set:
    """{(date, symbol)} of demergers: what the ledger and the simulator read."""
    if events is None or events.empty:
        return set()
    r = events[events["kind"] == "demerger"]
    return set(zip(pd.to_datetime(r["date"]), r["symbol"].astype(str)))


def back_adjust(h: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Scale each symbol's prices before a reset by the reset day's own close-to-close ratio in `h`, so the
    series is continuous across it (the reset day's return becomes zero; nothing after it changes)."""
    if events is None or events.empty or h is None or h.empty:
        return h
    h = h.copy()
    h["date"] = pd.to_datetime(h["date"])
    cols = [c for c in ("open", "high", "low", "close", "adj") if c in h]
    for _, ev in events[events["kind"] == "demerger"].iterrows():
        m = h["symbol"] == ev["symbol"]
        x = h[m].sort_values("date")
        after = x[x["date"] >= ev["date"]]
        before = x[x["date"] < ev["date"]]
        if after.empty or before.empty:
            continue
        r = float(after["close"].iloc[0] / before["close"].iloc[-1])
        if not (np.isfinite(r) and r > 0):
            continue
        h.loc[m & (h["date"] < ev["date"]), cols] = h.loc[m & (h["date"] < ev["date"]), cols] * r
    return h


@lru_cache(maxsize=1)
def default_resets() -> frozenset:
    """The shipped demergers under current symbol names (renames read from the shipped futures file)."""
    try:
        from . import renames as RN
        F = pd.read_parquet(ROOT / "futures.parquet", columns=["date", "symbol", "expiry", "open", "close", "lot"])
        return frozenset(reset_set(load(RN.detect(F))))
    except Exception:
        return frozenset()
