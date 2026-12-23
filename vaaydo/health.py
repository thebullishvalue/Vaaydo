"""
The book's health: is the edge still doing what the research says it does?

It changes no rule. Every evening it measures two things and says green, amber or red (docs/DIAGNOSIS_2026.md):

    signal   the score's rolling 6-month IC (daily cross-sectional Spearman against the 10-session futures
             return, market-neutral, volatility-scaled), against the research level (Jul 2024 - Dec 2025)
               green  consistent with the research level: 6-month IC >= reference - 1.645 x its standard error
               amber  below that, but the 12-month IC is still positive
               red    6- and 12-month IC both <= 0: no ranking power for a year
    returns  the one-lot book's trailing 6-month return against every earlier 6-month stretch since 2019
               green  at or above the 10th percentile
               amber  between the worst on record and the 10th percentile
               red    below the worst 6 months on record

refresh() runs with the nightly bundle refresh: it extends data/track_record.parquet with the sessions after it ends
(the same engine on the shipped bundle; it agrees day for day with the research store's book where they overlap
in Q4 2026) and writes data/health.parquet (the daily ICs).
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
LABEL = {"score": "Score", "pcr_vol": "Put/call volume", "pcr_oi": "Put/call OI", "skew": "Put skew",
         "cskew": "−Call skew", "cpiv": "−Call-put IV spread", "net_opt_flow": "Net option flow"}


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
    """date, symbol, y: the next open to the close H sessions later in the contract active on the fill day,
    minus the day's mean, over trailing 63-session volatility x sqrt(H). NaN across a corporate action."""
    cal = list(P.cal)
    pos = {d: i for i, d in enumerate(cal)}
    c = F.set_index(["date", "symbol", "expiry"])["close"]
    o = F.set_index(["date", "symbol", "expiry"])["open"]
    A = P.active.reset_index()
    A.columns = ["date", "symbol", "expiry"]
    A["i"] = A["date"].map(pos)
    prev = A["i"].map(lambda i: cal[i - 1] if i > 0 else pd.NaT)
    A["r1"] = c.reindex(pd.MultiIndex.from_arrays([A["date"], A["symbol"], A["expiry"]])).values / \
        c.reindex(pd.MultiIndex.from_arrays([prev, A["symbol"], A["expiry"]])).values - 1
    ca = set(P.ca)
    A.loc[[(d, s) in ca for d, s in zip(A["date"], A["symbol"])], "r1"] = np.nan
    A = A.sort_values(["symbol", "date"])
    A["sd"] = A.groupby("symbol")["r1"].transform(lambda x: x.rolling(63, min_periods=40).std())
    nx = A[A["i"] > 0][["date", "symbol", "expiry", "i"]].copy()
    nx["sig"] = nx["i"].map(lambda i: cal[i - 1])
    ex = nx["i"].map(lambda i: cal[i + H - 1] if i + H - 1 < len(cal) else pd.NaT)
    nx["f"] = c.reindex(pd.MultiIndex.from_arrays([ex, nx["symbol"], nx["expiry"]])).values / \
        o.reindex(pd.MultiIndex.from_arrays([nx["date"], nx["symbol"], nx["expiry"]])).values - 1
    hit = [any((cal[k], s) in ca for k in range(i, min(i + H, len(cal)))) for i, s in zip(nx["i"], nx["symbol"])]
    nx.loc[hit, "f"] = np.nan
    Y = nx[["sig", "symbol", "f"]].rename(columns={"sig": "date"}).merge(A[["date", "symbol", "sd"]],
                                                                         on=["date", "symbol"], how="left")
    Y["y"] = (Y["f"] - Y.groupby("date")["f"].transform("mean")) / (Y["sd"] * np.sqrt(H))
    return Y[["date", "symbol", "y"]]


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


def assess(ic: pd.DataFrame, T: pd.DataFrame) -> dict:
    """The two verdicts and their figures, by the rules in this module's docstring."""
    s = ic["score"]
    ref = float(s[(s.index >= REF[0]) & (s.index <= REF[1])].mean())
    m6, se6, n6 = window_ic(s, WINDOW)
    m12, _, _ = window_ic(s, YEAR)
    if m6 >= ref - 1.645 * se6:
        sig = "green"
    elif m12 > 0:
        sig = "amber"
    else:
        sig = "red" if m6 <= 0 else "amber"
    r = T["one_lot"].dropna()
    roll = (1 + r).rolling(WINDOW).apply(np.prod, raw=True) - 1
    now = float(roll.iloc[-1])
    past = roll.iloc[:-WINDOW].dropna()            # stretches that ended before this one began: no overlap
    pctl = float((past < now).mean()) if len(past) else np.nan
    worst = float(past.min()) if len(past) else np.nan
    ret = "red" if now < worst else ("amber" if pctl < 0.10 else "green")
    rows = []
    for f in ["score", *READINGS]:
        a, b, _ = window_ic(ic[f], WINDOW)
        rr = float(ic[f][(ic.index >= REF[0]) & (ic.index <= REF[1])].mean())
        rows.append({"reading": f, "label": LABEL[f], "ic6": a, "t6": a / b if b and np.isfinite(b) and b > 0 else np.nan,
                     "ic_ref": rr, "same_sign": bool(np.sign(a) == np.sign(rr)) if np.isfinite(a) and np.isfinite(rr) else False})
    return {"signal": sig, "returns": ret, "ref_ic": ref, "ic6": m6, "se6": se6, "n6": n6, "ic12": m12,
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


def refresh(progress=print) -> None:
    from . import book as B
    F, inp, sc, st, ban = _bundle()
    P = B.Prices(F)
    R = B.simulate(sc[["date", "symbol", "score"]], P, enter=0.05, stay=0.15, stops=st, stop_mult=1.5, trail=True,
                   ban_after_stop=True, fno_ban=ban)
    T = extend_track_record(pd.read_parquet(TRACK), R)
    T.index.name = None
    T.to_parquet(TRACK)
    ic = daily_ic(inp, sc, outcomes(F, P))
    ic.astype("float32").to_parquet(HEALTH)
    a = assess(ic, T)
    progress(f"health: signal {a['signal']} (6-month IC {a['ic6']:+.3f} vs research {a['ref_ic']:+.3f}), "
             f"returns {a['returns']} (6 months {a['ret6']:+.1%}, percentile {a['ret6_pctl']:.0%}); "
             f"track record now ends {T.index.max():%d %b %Y}")
