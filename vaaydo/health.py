"""
The book's health: is the edge still doing what the research says it does?

It changes no rule. Every evening it measures two things and says green, amber or red (docs/DIAGNOSIS_2026.md);
a shown status changes only after the new verdict has held for 5 consecutive sessions (no nightly flicker):

    signal   the score's rolling 6-month IC (daily cross-sectional Spearman against the 10-session futures
             return, market-neutral, volatility-scaled), against the research level (Jul 2024 - Dec 2025)
               green  consistent with the research level: 6-month IC >= reference - 1.645 x its standard error
               amber  below that, but the 6- or 12-month IC is still positive
               red    6- and 12-month IC both <= 0: no ranking power for a year
    returns  the one-lot book's trailing 6-month return against every earlier 6-month stretch since 2019
               green  at or above the 10th percentile
               amber  between the worst on record and the 10th percentile
               red    below the worst 6 months on record

refresh() runs with the nightly bundle refresh: it extends data/track_record.parquet with the sessions after it ends
(the same engine on the shipped bundle), checks the sessions it already holds against the engine's, and writes data/health.parquet (the daily ICs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data"
HEALTH = ROOT / "health.parquet"
TRACK = ROOT / "track_record.parquet"
H = 10                                  # the outcome horizon: the book's holding scale
WINDOW, YEAR = 126, 252                 # sessions in six months, in a year
REF = ("2024-07-01", "2025-12-31")      # the research (design) period of the score
READINGS = ["pcr_vol", "pcr_oi", "skew", "cskew", "cpiv", "net_opt_flow"]
LABEL = {"score": "Score", "pcr_vol": "Put/call volume", "pcr_oi": "Put/call open interest", "skew": "Put skew",
         "cskew": "Call skew", "cpiv": "Call against put volatility", "net_opt_flow": "New open interest, puts less calls"}


def _bundle():
    from . import banlist, renames as RN, signal as SG
    F = pd.read_parquet(ROOT / "futures.parquet")
    F["date"], F["expiry"] = pd.to_datetime(F["date"]), pd.to_datetime(F["expiry"])
    ren = RN.detect(F)
    F = RN.apply(F, ren, keys=("date", "expiry"))
    inp = RN.apply(pd.read_parquet(ROOT / "opi_inputs.parquet"), ren)
    inp["date"] = pd.to_datetime(inp["date"])
    inp = inp[~inp["symbol"].isin(SG.INDICES)].copy()
    sc = SG.scores(inp[["date", "symbol", *SG.INPUTS]])
    pr = RN.apply(pd.read_parquet(ROOT / "pragyam.parquet"), ren)
    pr["date"] = pd.to_datetime(pr["date"])
    st = pr.rename(columns={"stopL_r": "stopL", "stopS_r": "stopS"})[["date", "symbol", "stopL", "stopS"]]
    st = st.sort_values(["symbol", "date"])
    st[["stopL", "stopS"]] = st.groupby("symbol")[["stopL", "stopS"]].ffill(limit=5)     # as the live ledger
    ban = frozenset((d, ren.get(s, s)) for d, s in banlist.banned())
    return F, inp, sc, st, ban


def outcomes(F: pd.DataFrame, P) -> pd.DataFrame:
    """date, symbol, y: the futures return from the next session's open to the close H sessions later, rolled
    across expiries the way the book rolls (each day in the contract active that day), minus the day's mean, over
    trailing 63-session volatility x sqrt(H). A special dividend is credited; NaN where a ratio or demerger falls inside.
    (Before 25 Dec 2026 the window stayed in the fill day's contract, which dropped the sessions 5-9 before
    each expiry: docs/AUDIT.md, fifth pass, M1.)"""
    cal = list(P.cal)
    c = F.set_index(["date", "symbol", "expiry"])["close"]
    o = F.set_index(["date", "symbol", "expiry"])["open"]
    A = P.active.reset_index()
    A.columns = ["date", "symbol", "expiry"]
    pos = {d: i for i, d in enumerate(cal)}
    prev = A["date"].map(lambda d: cal[pos[d] - 1] if pos[d] > 0 else pd.NaT)
    key = pd.MultiIndex.from_arrays([A["date"], A["symbol"], A["expiry"]])
    A["c"] = c.reindex(key).values
    A["cp"] = c.reindex(pd.MultiIndex.from_arrays([prev, A["symbol"], A["expiry"]])).values
    A["o"] = o.reindex(key).values
    if P.dividend:                                  # NSE carries the future forward at yesterday's price less D
        A["cp"] -= np.array([P.dividend.get(k, 0.0) for k in zip(A["date"], A["symbol"])])
    R = np.log(A.pivot(index="date", columns="symbol", values="c") / A.pivot(index="date", columns="symbol", values="cp"))
    OC = np.log(A.pivot(index="date", columns="symbol", values="c") / A.pivot(index="date", columns="symbol", values="o"))
    R, OC = R.reindex(cal), OC.reindex(cal)
    ev = pd.DataFrame(False, index=R.index, columns=R.columns)
    fresh = {(cal[pos[d] + 1], s) for (d, s) in P.settled if d in pos and pos[d] + 1 < len(cal)}   # new contracts
    for (d, s) in set(P.ca) | fresh:
        if d in ev.index and s in ev.columns:
            ev.loc[d, s] = True
    R = R.mask(ev)
    vol = np.expm1(R).rolling(63, min_periods=40).std()
    # forward: day t+1 open->close, then t+2 .. t+H close->close
    rest = R[::-1].rolling(H - 1, min_periods=H - 1).sum()[::-1].shift(-2)
    fwd = OC.shift(-1) + rest
    hit = ev[::-1].rolling(H, min_periods=1).max()[::-1].shift(-1).fillna(1).astype(bool)
    fwd = fwd.mask(hit)
    y = fwd.sub(fwd.mean(axis=1), axis=0) / (vol * np.sqrt(H))
    Y = y.stack().rename("y").reset_index()
    Y.columns = ["date", "symbol", "y"]
    return Y.dropna()


def daily_ic(inp: pd.DataFrame, sc: pd.DataFrame, Y: pd.DataFrame, min_names: int = 50) -> pd.DataFrame:
    """Per signal date: the Spearman IC of the score and of each reading (signed and smoothed as in the score)."""
    from . import signal as SG
    X = inp[["date", "symbol"]].copy()
    flow = inp["put_oi_flow"] - inp["call_oi_flow"]
    for f, sg in SG.COMPONENTS:
        v = flow if f == "net_opt_flow" else inp[f]
        r = v.groupby(inp["date"]).rank(pct=True)
        X[f] = r if sg > 0 else 1 - r
    X = X.sort_values(["symbol", "date"])
    for f in READINGS:
        X[f] = X.groupby("symbol")[f].transform(lambda s: s.rolling(10, min_periods=5).mean())
    D = X.merge(sc[["date", "symbol", "score"]], on=["date", "symbol"]).merge(Y, on=["date", "symbol"]).dropna(subset=["y"])
    D = D[D.groupby("date")["y"].transform("size") >= min_names]
    rk = D.groupby("date")[["score", *READINGS, "y"]].rank()
    rk["date"] = D["date"].values
    out = rk.groupby("date").apply(lambda g: g[["score", *READINGS]].corrwith(g["y"]))
    return out.sort_index()


def _nw_se(x: np.ndarray, lags: int = H) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return np.nan
    e = x - x.mean()
    v = (e * e).sum()
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] * e[:-L]).sum()
    return float(np.sqrt(v / n / n))


def window_ic(ic: pd.Series, n: int) -> tuple[float, float, int]:
    x = ic.dropna().iloc[-n:].to_numpy()
    return (float(x.mean()) if len(x) else np.nan), _nw_se(x), len(x)


HOLD = 5                                # sessions a new verdict must hold before the shown status changes


def held(verdicts: list) -> str:
    """The status after hysteresis: it changes only when a new verdict has held for HOLD consecutive sessions."""
    status, run, last = verdicts[0], 0, None
    for v in verdicts:
        run = run + 1 if v == last else 1
        last = v
        if v != status and run >= HOLD:
            status = v
    return status


def assess(ic: pd.DataFrame, T: pd.DataFrame, asof=None) -> dict | None:
    """The two verdicts and their figures, by the rules in this module's docstring, as known at the close of `asof`
    (default: the last session). None where fewer than six months were known."""
    if asof is not None:
        T = T[T.index <= pd.Timestamp(asof)]
        cal = T.index
        if len(cal) <= H:
            return None
        ic = ic[ic.index <= cal[-1 - H]]                # a score of day t is graded at the close of t + H
    if ic["score"].notna().sum() < WINDOW or len(T) <= WINDOW:
        return None
    s = ic["score"]
    ref = float(s[(s.index >= REF[0]) & (s.index <= REF[1])].mean())

    def signal_on(x: pd.Series) -> tuple:
        m6_, se6_, n6_ = window_ic(x, WINDOW)
        m12_, _, _ = window_ic(x, YEAR)
        v = "green" if m6_ >= ref - 1.645 * se6_ else ("amber" if m12_ > 0 or m6_ > 0 else "red")
        return v, m6_, se6_, n6_, m12_

    sd = s.dropna()
    raw_sig = [signal_on(sd.iloc[:k])[0] for k in range(WINDOW, len(sd) + 1)]      # from the first full window: one path
    sig_raw, m6, se6, n6, m12 = signal_on(sd)
    r = T["one_lot"].dropna()
    roll = (1 + r).rolling(WINDOW).apply(np.prod, raw=True) - 1

    def returns_on(k: int) -> tuple:
        now_ = float(roll.iloc[k - 1])
        past_ = roll.iloc[:k - WINDOW].dropna()     # stretches that ended before this one began: no overlap
        pctl_ = float((past_ < now_).mean()) if len(past_) else np.nan
        worst_ = float(past_.min()) if len(past_) else np.nan
        return ("red" if now_ < worst_ else ("amber" if pctl_ < 0.10 else "green")), now_, pctl_, worst_

    raw_ret = [returns_on(k)[0] for k in range(max(2 * WINDOW, len(roll) - 5 * YEAR), len(roll) + 1)]
    ret_raw, now, pctl, worst = returns_on(len(roll))
    sig, ret = held(raw_sig), held(raw_ret)
    rows = []
    for f in ["score", *READINGS]:
        a, b, _ = window_ic(ic[f], WINDOW)
        rr = float(ic[f][(ic.index >= REF[0]) & (ic.index <= REF[1])].mean())
        rows.append({"reading": f, "label": LABEL[f], "ic6": a, "t6": a / b if b and np.isfinite(b) and b > 0 else np.nan,
                     "ic_ref": rr, "same_sign": bool(np.sign(a) == np.sign(rr)) if np.isfinite(a) and np.isfinite(rr) else False})
    return {"signal": sig, "returns": ret, "signal_raw": sig_raw, "returns_raw": ret_raw, "ref_ic": ref, "ic6": m6, "se6": se6, "n6": n6, "ic12": m12,
            "ret6": now, "ret6_pctl": pctl, "ret6_worst": worst, "asof_ic": s.dropna().index.max(),
            "asof_ret": r.index.max(), "readings": pd.DataFrame(rows), "rolling": roll}


def extend_track_record(T: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """Append the replayed book's sessions after the track record ends (never rewrites what it holds)."""
    T = T.copy()
    T.index = pd.to_datetime(T.index)
    new = R[R.index > T.index.max()]
    if new.empty:
        return T
    add = pd.DataFrame({"one_lot": new["ret_lot"], "equal_rupees": new["ret"] / 2, "pnl_rs_one_lot": new["pnl_rs"],
                        "one_lot_net": new["net_lot"]}, index=new.index).astype("float32")
    return pd.concat([T, add[T.columns.intersection(add.columns)]])


CHECK_FROM = pd.Timestamp("2025-01-01")     # by then a book started empty at the bundle's start is the same book


def disagreement(T: pd.DataFrame, R: pd.DataFrame, tol: float = 1e-4) -> pd.Series:
    """Sessions from CHECK_FROM where the shipped record and the engine differ by more than `tol` of return."""
    a = T.loc[T.index >= CHECK_FROM, "one_lot"].astype(float)
    b = R["ret_lot"].reindex(a.index).astype(float)
    d = (a - b).abs()
    return d[(d > tol) | b.isna()]


def refresh(progress=print) -> None:
    from . import book as B
    F, inp, sc, st, ban = _bundle()
    P = B.Prices(F)
    R = B.simulate(sc[["date", "symbol", "score"]], P, enter=0.05, stay=0.15, stops=st, stop_mult=1.5, trail=True,
                   ban_after_stop=True, fno_ban=ban)
    T = pd.read_parquet(TRACK)
    T.index = pd.to_datetime(T.index)
    off = disagreement(T, R)
    if len(off):
        progress(f"WARNING: the shipped track record differs from the engine on {len(off)} sessions, most on "
                 f"{off.idxmax():%d %b %Y} ({off.max():.2%}); rebuild it with scripts/track_record.py")
    T = extend_track_record(T, R)
    T.index.name = None
    T.to_parquet(TRACK)
    ic = daily_ic(inp, sc, outcomes(F, P))
    ic.astype("float32").to_parquet(HEALTH)
    a = assess(ic, T)
    progress(f"health: signal {a['signal']} (6-month IC {a['ic6']:+.3f} vs research {a['ref_ic']:+.3f}), "
             f"returns {a['returns']} (6 months {a['ret6']:+.1%}, percentile {a['ret6_pctl']:.0%}); "
             f"track record now ends {T.index.max():%d %b %Y}")
