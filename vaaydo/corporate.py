"""
Corporate events, read from NSE's own F&O file. Nothing is typed in and nothing is guessed from a price move.

NSE treats a corporate action on a stock in F&O in one of three ways, and each leaves an exact mark:

    settled    demerger, merger: every contract is expired on the last session before the ex-date, at the stock's
               closing price, and new contracts are listed the next morning. The mark: that evening every listed
               expiry settles at one and the same price. Known the same evening.
    dividend   special dividend (from about 2% of the price): strikes are lowered by the dividend D and an open
               future is carried forward at its settlement price less D, so the ex-date drop is not profit or loss.
    ratio      split, bonus, rights issue: price x f, quantity / f.

The mark of the last two is a VANISHED STRIKE. A listed option never disappears before its expiry, so when a strike
that had open interest yesterday is not in today's file, NSE has moved the strikes. What maps yesterday's strikes
onto today's is then either one shift (D) or one ratio (f). In 2.5 years, over 125,000 stock-days, the rule fired only
on real events (docs/AUDIT.md, sixth pass). An ordinary dividend moves no strikes and stays in the P&L, as at a broker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data"
EVENTS = ROOT / "corporate_events.parquet"
COLS = ["date", "symbol", "kind", "value", "fit"]
MIN_FIT = 0.95                          # share of yesterday's live strikes the shift or ratio must reproduce


@dataclass(frozen=True)
class Events:
    """What the ledger, the simulator and the health measure read, keyed by (date, symbol)."""
    settled: dict = field(default_factory=dict)     # the last session of the old contracts -> settlement price
    dividend: dict = field(default_factory=dict)    # ex-date -> rupees per share
    ratio: dict = field(default_factory=dict)       # ex-date -> f: multiply earlier prices by it

    def merged(self, other: "Events") -> "Events":
        return Events({**self.settled, **other.settled}, {**self.dividend, **other.dividend}, {**self.ratio, **other.ratio})


def settled_on(day: pd.DataFrame, confirmed: bool = False) -> dict:
    """{symbol: settlement price} where NSE expired every contract today: three or more expiries beyond today, all
    settled at one price, and that price is the stock's, not the futures' own closes (three equal futures closes
    happen by chance about once a year). Files before Jul 2024 carry no stock price: there, the nearest contract's
    settlement must differ from its own close (chance equality is common only on stocks priced in single rupees), unless the next
    session's strikes confirm it (`confirmed`)."""
    d = pd.Timestamp(day["date"].iloc[0])
    f = day[(day["inst"].astype(str) == "STF") & (pd.to_datetime(day["expiry"]) > d) & (day["settle"] > 0)]
    f = f.sort_values("expiry").assign(symbol=f["symbol"].astype(str), own=(f["settle"] - f["close"]).abs() < 0.005,
                 off=(f["settle"] / f["spot"] - 1).abs() if "spot" in f else np.nan)
    g = f.groupby("symbol").agg(lo=("settle", "min"), hi=("settle", "max"), n=("settle", "size"),
                                own=("own", "all"), near=("own", "first"),
                                off=("off", "max"))
    g = g[(g["n"] >= 3) & (g["hi"] - g["lo"] < 0.005) & ~g["own"] & ~(g["off"] > 0.0005)
          & (confirmed | ~(g["near"] & g["off"].isna()))]
    return g["lo"].to_dict()


def _options(day: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    x = day[(day["inst"].astype(str) == "STO") & (pd.to_datetime(day["expiry"]) > after)]
    return pd.DataFrame({"symbol": x["symbol"].astype(str).values, "expiry": pd.to_datetime(x["expiry"]).values,
                         "otype": x["otype"].astype(str).values, "strike": x["strike"].astype(float).round(2).values,
                         "oi": x["oi"].astype(float).values})


def _fit(old: pd.DataFrame, new: pd.DataFrame) -> tuple[str, float, float]:
    """The one shift or one ratio that maps yesterday's live strikes onto today's: (kind, value, share mapped).
    Candidates come from the busiest old strike against every new one; ties go to the closer open-interest profile."""
    books = {k: (np.sort(g["strike"].to_numpy()), g.sort_values("strike")["oi"].to_numpy())
             for k, g in new.groupby(["expiry", "otype"])}
    parts = [(g["strike"].to_numpy(), g["oi"].to_numpy(), *books[k]) for k, g in old.groupby(["expiry", "otype"]) if k in books]
    if not parts:
        return "", np.nan, 0.0
    total = len(old)

    def score(move, tol):
        hit, a, b = 0, [], []
        for ks, oi, nk, noi in parts:
            t = move(ks)
            j = np.clip(np.searchsorted(nk, t), 1, max(len(nk) - 1, 1)) if len(nk) > 1 else np.zeros(len(t), int)
            if len(nk) > 1:
                j = np.where(np.abs(nk[j - 1] - t) <= np.abs(nk[j] - t), j - 1, j)
            ok = np.abs(nk[j] - t) <= tol
            hit += int(ok.sum())
            a.append(np.log1p(oi[ok])); b.append(np.log1p(noi[j[ok]]))
        a, b = np.concatenate(a), np.concatenate(b)
        c = np.corrcoef(a, b)[0, 1] if len(a) > 4 and a.std() > 0 and b.std() > 0 else 0.0
        return hit / total, float(c)

    k0 = float(old.sort_values("oi")["strike"].iloc[-1])
    near = np.unique(new["strike"].to_numpy())
    cand = [("dividend", round(k0 - k, 2)) for k in near if 0 < k0 - k < 0.25 * k0]
    cand += [("ratio", k / k0) for k in near if 0.04 < k / k0 < 0.999]
    best = ("", np.nan, 0.0, -9.0)
    for kind, v in cand:
        s, c = score((lambda x, v=v: x - v) if kind == "dividend" else (lambda x, v=v: x * v),
                     0.011 if kind == "dividend" else 0.06)
        if (round(s, 2), c) > (round(best[2], 2), best[3]):
            best = (kind, float(v), s, c)
    return best[:3]


def _lot_ratio(prev: pd.DataFrame, cur: pd.DataFrame, s: str) -> float | None:
    """Lot before / lot after of the contracts running through both sessions (None where the file has no lots)."""
    if "lot" not in prev or "lot" not in cur:
        return None
    a = prev[(prev["inst"].astype(str) == "STF") & (prev["symbol"].astype(str) == s) & (prev["lot"] > 0)].set_index("expiry")["lot"]
    b = cur[(cur["inst"].astype(str) == "STF") & (cur["symbol"].astype(str) == s) & (cur["lot"] > 0)].set_index("expiry")["lot"]
    k = a.index.intersection(b.index)
    return float((a[k] / b[k]).median()) if len(k) else None


def detect_day(prev: pd.DataFrame | None, cur: pd.DataFrame) -> pd.DataFrame:
    """Events of `cur`'s session. Inputs: slim F&O bhavcopies of consecutive sessions (`prev` may be None: then only
    contracts settled today are seen). `fit` below MIN_FIT marks strikes that moved in a way neither rule explains."""
    d = pd.Timestamp(cur["date"].iloc[0])
    rows = [(d, s, "settled", float(px), 1.0) for s, px in settled_on(cur).items()]
    if prev is not None:
        done = set(settled_on(prev))                    # expired last evening: today's contracts are new ones
        a, b = _options(prev, d), _options(cur, d)
        # an expiry gone from the whole file is NSE moving the expiry day (28 Jun 2023), not a corporate action
        a = a[(a["oi"] > 0) & a["symbol"].isin(set(b["symbol"])) & a["expiry"].isin(set(b["expiry"]))]
        m = a.merge(b[["symbol", "expiry", "otype", "strike"]].assign(there=True), how="left",
                    on=["symbol", "expiry", "otype", "strike"])
        for s in sorted(set(m.loc[m["there"].isna(), "symbol"]) - done):
            kind, v, fit = _fit(a[a["symbol"] == s], b[b["symbol"] == s])
            if fit < MIN_FIT and s in (soft := settled_on(prev, confirmed=True)):
                rows.append((pd.Timestamp(prev["date"].iloc[0]), s, "settled", float(soft[s]), 1.0))
                continue
            lr = _lot_ratio(prev, cur, s)
            if kind == "ratio" and lr and abs(np.log(lr / v)) < 0.003:
                v = lr                                  # the lot gives the same factor without strike rounding
            rows.append((d, s, kind or "unknown", v, fit))
    return pd.DataFrame(rows, columns=COLS)


def detect(days, load_day, prev=None) -> pd.DataFrame:
    """Events over consecutive sessions `days` (sorted), reading each with `load_day(date)`; `prev`: the session
    before the first, where it is on file."""
    out, last = [], (load_day(prev).assign(date=pd.Timestamp(prev)) if prev is not None else None)
    for d in days:
        cur = load_day(d).assign(date=pd.Timestamp(d))
        out.append(detect_day(last, cur))
        last = cur
    out = [x for x in out if len(x)]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS)


def unexplained(events: pd.DataFrame) -> pd.DataFrame:
    """Events whose strikes moved but fit neither a shift nor a ratio: not applied, and reported."""
    return events[(events["kind"] == "unknown") | (events["fit"] < MIN_FIT)] if len(events) else events


def to_events(e: pd.DataFrame, renames: dict | None = None) -> Events:
    if e is None or e.empty:
        return Events()
    e = e[(e["fit"] >= MIN_FIT) & (e["kind"] != "unknown")]
    sym = e["symbol"].astype(str).replace(renames or {})
    out = {"settled": {}, "dividend": {}, "ratio": {}}
    for d, s, k, v in zip(pd.to_datetime(e["date"]), sym, e["kind"], e["value"]):
        out[k][(d, s)] = float(v)
    return Events(**out)


def back_adjust(h: pd.DataFrame, ev: Events, after: pd.Timestamp | None = None) -> pd.DataFrame:
    """Make a daily price history continuous across events, so a volatility does not read them as moves. A settled
    contract (demerger) scales the earlier bars by the ex-date's own close-to-close ratio; applying it twice changes
    nothing. A split, bonus, rights issue or special dividend is applied only for ex-dates later than `after`: the
    history up to `after` already carries it."""
    if h is None or h.empty:
        return h
    h = h.copy()
    h["date"] = pd.to_datetime(h["date"])
    cols = [c for c in ("open", "high", "low", "close", "adj") if c in h]
    todo = [(d, s, "settled", None) for (d, s) in ev.settled]
    if after is not None:
        todo += [(d, s, "dividend", v) for (d, s), v in ev.dividend.items() if d > after]
        todo += [(d, s, "ratio", v) for (d, s), v in ev.ratio.items() if d > after]
    here = set(h["symbol"])
    for d, s, kind, v in sorted(todo, key=lambda x: (x[0], x[1])):
        if s not in here:
            continue
        x = h[h["symbol"] == s].sort_values("date")
        old = x[x["date"] <= d] if kind == "settled" else x[x["date"] < d]
        new = x[x["date"] > d] if kind == "settled" else x[x["date"] >= d]
        if old.empty or new.empty:
            continue
        c = float(old["close"].iloc[-1])
        r = float(new["close"].iloc[0]) / c if kind == "settled" else (1 - v / c if kind == "dividend" else v)
        if np.isfinite(r) and r > 0:
            h.loc[old.index, cols] = h.loc[old.index, cols] * r
    return h


def load(renames: dict | None = None) -> Events:
    """The shipped events under current symbol names."""
    if not EVENTS.exists():
        return Events()
    return to_events(pd.read_parquet(EVENTS), renames)


@lru_cache(maxsize=1)
def default_events() -> Events:
    """The shipped events, with renames read from the shipped futures file."""
    from . import renames as RN
    F = pd.read_parquet(ROOT / "futures.parquet", columns=["date", "symbol", "expiry", "open", "close", "lot"])
    return load(RN.detect(F))
