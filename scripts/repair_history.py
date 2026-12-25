"""Clean a daily price history against NSE's own closes. Run once on data/history.parquet (25 Dec 2026); the nightly
refresh extends that file with NSE's bars and never downloads it again.

    stale bar       Yahoo repeated the previous session's bar (18 Mar 2025, about 60 stocks): replaced by NSE's
    misdated step   Yahoo applied a split, bonus or rights adjustment from the wrong date (TRENT, CONCOR): the
                    earlier bars are rescaled so the move on that date is NSE's
    missing bar     a session NSE traded and the history lacks: NSE's bar

Only where the two disagree by more than TOL on the day. Where NSE's raw close jumps and the history does not, the
history has adjusted a real split of a stock not in F&O at the time: left alone.
"""
import numpy as np
import pandas as pd

TOL = 0.03
PX = ["open", "high", "low", "close"]


def repair(h: pd.DataFrame, nse: pd.DataFrame, ev, tol: float = TOL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """h, nse: date, symbol, open, high, low, close (nse raw, one identity per symbol). ev: corporate.Events.
    Returns (repaired history, log of repairs)."""
    log, out = [], []
    N = {s: g.set_index("date").sort_index() for s, g in nse.groupby("symbol")}
    for s, g in h.groupby("symbol"):
        g = g.set_index("date").sort_index()
        n = N.get(s)
        if n is None:
            out.append(g.reset_index())
            continue
        lo = max(g.index.min(), n.index.min())
        for d in n.index[(n.index > lo) & ~n.index.isin(g.index)]:                 # missing bars
            p = g.index[g.index < d].max()
            if p in n.index:
                k = g.at[p, "close"] / n.at[p, "close"]
                g.loc[d, PX] = (n.loc[d, PX] * k).values
                g.loc[d, "symbol"] = s
                g = g.sort_index()
                log.append((s, d, "missing bar", np.nan))
        idx = g.index.intersection(n.index)
        for i in range(1, len(idx)):
            p, d = idx[i - 1], idx[i]
            f, div = ev.ratio.get((d, s), 1.0), ev.dividend.get((d, s), 0.0)
            rn = np.log(n.at[d, "close"] / (n.at[p, "close"] * f - div))
            rh = np.log(g.at[d, "close"] / g.at[p, "close"])
            x = rh - rn
            if abs(x) <= tol or (p, s) in ev.settled:
                continue
            if abs(rh) < 1e-9 and i + 1 < len(idx):                                 # stale: undone the next day
                q = idx[i + 1]
                x2 = np.log(g.at[q, "close"] / g.at[d, "close"]) - np.log(n.at[q, "close"] / n.at[d, "close"])
                if abs(x + x2) < 0.012:
                    g.loc[d, PX] = (n.loc[d, PX] * g.at[p, "close"] / n.at[p, "close"]).values
                    log.append((s, d, "stale bar", x))
                    continue
            if abs(rn) < abs(rh) and abs(rn) < 0.2:                                 # the history jumps, NSE does not
                g.loc[g.index < d, PX] *= np.exp(x)
                log.append((s, d, "misdated step", x))
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True), pd.DataFrame(log, columns=["symbol", "date", "what", "size"])
