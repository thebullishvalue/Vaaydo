"""Rebuild the 2018 - Jul 2024 research store from NSE's archive: everything scripts/track_record.py needs before the
shipped bundle starts. About an hour, mostly downloads; safe to stop and run again.

    VAAYDO_DATA=... python scripts/rebuild_legacy.py

    bhav_legacy/, lots_legacy/          NSE's old F&O files, slimmed; a lot estimate per contract and day
    panels/futures_ohlc_legacy          every stock future's daily prices
    panels/legacy_lots                  lot = traded value / (contracts x price) on each contract's busiest day (the old
                                        file has no lot; right to about 1%; only a rupee weight, never a traded lot)
    panels/events_legacy                corporate events, by the live rule (vaaydo/corporate.py)
    panels/features_legacy              option readings, by the live code (vaaydo/features.py)
    panels/stops_legacy                 Pragyam's levels on Yahoo's price history (stocks Yahoo no longer serves take
                                        the day's median stop distance, as the live book does for a missing level)
"""
import io
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from vaaydo import bundle, corporate as C, features, renames as RN  # noqa: E402
from vaaydo.config import DATA_DIR  # noqa: E402
from vaaydo.data import history, legacy as L  # noqa: E402

START, END = pd.Timestamp("2018-12-03"), pd.Timestamp("2024-07-05")
WARMUP = pd.Timestamp("2016-12-01")
PANELS, LOTS = DATA_DIR / "panels", DATA_DIR / "lots_legacy"
FUT_COLS = ["date", "inst", "symbol", "expiry", "open", "high", "low", "close"]
EV_COLS = ["inst", "symbol", "expiry", "strike", "otype", "close", "spot", "settle", "oi", "lot", "date"]


def download(d) -> str:
    d = pd.Timestamp(d).date()
    p, q = L._path(d), LOTS / L._path(d).name
    if p.exists() and q.exists():
        return "ok"
    for k in range(5):
        try:
            r = requests.get(L.URL.format(d=d, mon=d.strftime("%b").upper()), headers=L.HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** k)
            continue
        if r.status_code == 404:
            return "holiday"
        if r.status_code == 200 and r.content[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                raw = z.read(z.namelist()[0])
            x = pd.read_csv(io.BytesIO(raw))
            x.columns = [c.strip() for c in x.columns]
            x = x[x["INSTRUMENT"].astype(str).str.strip() == "FUTSTK"]
            pd.DataFrame({"symbol": x["SYMBOL"].astype(str).str.strip(), "expiry": pd.to_datetime(x["EXPIRY_DT"], format="%d-%b-%Y"),
                          "contracts": x["CONTRACTS"], "lot_w": x["VAL_INLAKH"] * 1e5 / (x["CONTRACTS"] * x["SETTLE_PR"])}).to_parquet(q)
            L.parse(raw).to_parquet(p, index=False)
            return "ok"
        time.sleep(2 ** k)
    return "FAILED"


def futures_day(d) -> pd.DataFrame:
    x = pd.read_parquet(L._path(d), columns=FUT_COLS, filters=[("inst", "==", "STF")]).drop(columns="inst")
    return x.assign(symbol=x["symbol"].astype(str))


def events_pair(a) -> pd.DataFrame:
    x, y = (pd.read_parquet(L._path(d), columns=EV_COLS, filters=[("inst", "in", ["STF", "STO"])]) for d in a)
    return C.detect_day(x, y)


def levels(a) -> pd.DataFrame:
    h, ev = a
    bundle.PRAGYAM_ANCHOR = WARMUP
    return bundle.pragyam_rows(sorted(h["symbol"].unique()), START, until=END, history_df=h, events=ev)


def main() -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    LOTS.mkdir(exist_ok=True)
    days = pd.bdate_range(START, END)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(download, days))
    bad = [f"{d:%Y-%m-%d}" for d, r in zip(days, got) if r == "FAILED"]
    if bad:
        sys.exit(f"{len(bad)} files not downloaded, run again: {bad[:10]}")
    ds = L.available_days()
    print("sessions", len(ds))
    F = pd.concat(map(futures_day, ds), ignore_index=True).assign(lot=0)
    F.to_parquet(PANELS / "futures_ohlc_legacy.parquet", index=False)
    X = pd.concat([pd.read_parquet(p) for p in sorted(LOTS.glob("2*.parquet"))], ignore_index=True)
    X = X[(X["contracts"] > 0) & X["lot_w"].notna()]
    X.sort_values("contracts").groupby(["symbol", "expiry"]).tail(1)[["symbol", "expiry", "lot_w"]] \
        .to_parquet(PANELS / "legacy_lots.parquet", index=False)
    with ProcessPoolExecutor(3) as ex:
        E = [e for e in ex.map(events_pair, list(zip(ds, ds[1:])), chunksize=8) if len(e)]
    E = pd.concat(E, ignore_index=True)
    E.to_parquet(PANELS / "events_legacy.parquet", index=False)
    print("events", E["kind"].value_counts().to_dict())
    features.build(processes=3, legacy=True)
    A = pd.concat([F[["date", "symbol", "expiry", "open", "close", "lot"]], pd.read_parquet(bundle.FUT)])
    A["date"] = pd.to_datetime(A["date"])
    ren = RN.detect(A)
    h = history.download(sorted({ren.get(s, s) for s in F["symbol"]}))
    h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None).dt.normalize()
    h = h[["date", "symbol", "open", "high", "low", "close"]]
    # the one misdated adjustment among moves compared with the futures' (its bonus of Sep 2023, off by 9.1%)
    b = (h["symbol"] == "BERGEPAINT") & (h["date"] < "2023-09-25")
    k = h.loc[(h["symbol"] == "BERGEPAINT") & h["date"].isin(pd.to_datetime(["2023-09-22", "2023-09-25"]))].sort_values("date")["close"].to_numpy()
    if len(k) == 2 and np.log(k[1] / k[0]) < -0.08:
        h.loc[b, ["open", "high", "low", "close"]] *= np.exp(-0.091)
    ev = C.to_events(E, ren)
    parts = np.array_split(sorted(h["symbol"].unique()), 24)
    with ProcessPoolExecutor(3) as ex:
        P = pd.concat(ex.map(levels, [(h[h["symbol"].isin(p)], ev) for p in parts]), ignore_index=True)
    P.to_parquet(PANELS / "stops_legacy.parquet", index=False)
    print("levels", P["symbol"].nunique(), "stocks")


if __name__ == "__main__":
    main()
