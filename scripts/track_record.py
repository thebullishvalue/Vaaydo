"""Regenerate data/track_record.parquet: the stock book, 2019 to today, on real futures prices.

    VAAYDO_DATA=... python scripts/track_record.py [--dry]

One engine and one event list throughout: vaaydo/book.py, with the corporate events vaaydo/corporate.py reads from
NSE's own files. Nothing else may exclude a day. (Until 7.6 this script also loaded a list of price jumps to skip, and
one of them was a real 37% crash: docs/AUDIT.md, sixth pass, H1.) From the bundle's start it reads the shipped files,
so the live part is the live engine's; before that, a store rebuilt from NSE's archive (scripts/rebuild_legacy.py):
panels/features_legacy, futures_ohlc_legacy, legacy_lots, stops_legacy, events_legacy.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from vaaydo import banlist, book as B, bundle, corporate as C, renames as RN, signal as SG  # noqa: E402
from vaaydo.config import DATA_DIR  # noqa: E402

PANELS = DATA_DIR / "panels"
START = "2019-01-01"


def build() -> pd.DataFrame:
    dated = lambda x: x.assign(date=pd.to_datetime(x["date"]))
    F1 = dated(pd.read_parquet(PANELS / "futures_ohlc_legacy.parquet")).merge(
        pd.read_parquet(PANELS / "legacy_lots.parquet"), on=["symbol", "expiry"], how="left")
    F2 = dated(pd.read_parquet(bundle.FUT))
    F = pd.concat([F1[F1["date"] < bundle.START], F2], ignore_index=True)
    F["expiry"] = pd.to_datetime(F["expiry"])
    ren = RN.detect(F)                                              # one identity per stock in every layer
    F = RN.apply(F, ren, keys=("date", "expiry"))
    cols = ["date", "symbol", *SG.INPUTS]
    X = pd.concat([dated(pd.read_parquet(PANELS / "features_legacy.parquet"))[cols].loc[lambda x: x["date"] < bundle.START],
                   dated(pd.read_parquet(bundle.INPUTS))[cols]], ignore_index=True)
    X = RN.apply(X, ren)
    sc = SG.scores(X[~X["symbol"].isin(SG.INDICES)])[["date", "symbol", "score"]]
    st = pd.concat([dated(pd.read_parquet(PANELS / "stops_legacy.parquet")).loc[lambda x: x["date"] < bundle.START],
                    dated(pd.read_parquet(bundle.PRG))], ignore_index=True)
    st = RN.apply(st, ren).rename(columns={"stopL_r": "stopL", "stopS_r": "stopS"})[["date", "symbol", "stopL", "stopS"]]
    st = st.sort_values(["symbol", "date"])
    st[["stopL", "stopS"]] = st.groupby("symbol")[["stopL", "stopS"]].ffill(limit=5)                 # as the live ledger
    ev = C.to_events(pd.read_parquet(PANELS / "events_legacy.parquet"), ren).merged(C.load(ren))
    ban = frozenset((d, ren.get(s, s)) for d, s in banlist.banned())
    R = B.simulate(sc, B.Prices(F, events=ev), enter=0.05, stay=0.15, stops=st, stop_mult=1.5, trail=True,
                   ban_after_stop=True, start=START, fno_ban=ban)
    # one lot of every name (what VAAYDO trades); equal rupees for reference; (long - short rupees) / gross
    return pd.DataFrame({"one_lot": R["ret_lot"], "equal_rupees": R["ret"] / 2, "pnl_rs_one_lot": R["pnl_rs"],
                         "one_lot_net": R["net_lot"]}).astype("float32")


def describe(r: pd.Series) -> str:
    eq = (1 + r).cumprod()
    yrs = (1 + r).groupby(r.index.year).prod() - 1
    return (f"SR {r.mean() / r.std() * np.sqrt(252):.2f} ret {r.mean() * 252:.1%} vol {r.std() * np.sqrt(252):.1%} "
            f"DD {(eq / eq.cummax() - 1).min():.1%} losing {int((yrs < 0).sum())}/{len(yrs)}")


if __name__ == "__main__":
    T = build()
    T.index.name = None
    if "--dry" not in sys.argv:
        T.to_parquet(bundle.ROOT / "track_record.parquet")
    for c in ("one_lot", "equal_rupees"):
        print(f"{c:12s} {describe(T[c])}")
