"""Demergers: NSE keeps the futures contract unadjusted and replaces the option strikes (vaaydo/corporate.py).
A position held into one is closed at the last close before it, identically in the ledger and the simulator."""
import numpy as np
import pandas as pd

from vaaydo import book as B, corporate as C, ledger as LG


def _day(d, fut_close, strikes, symbol="X"):
    rows = [dict(inst="STF", symbol=symbol, expiry=pd.Timestamp("2026-03-26"), strike=np.nan, otype="XX", close=fut_close)]
    for k in strikes:
        for t in ("CE", "PE"):
            rows.append(dict(inst="STO", symbol=symbol, expiry=pd.Timestamp("2026-03-26"), strike=float(k), otype=t, close=1.0))
    return pd.DataFrame(rows).assign(date=pd.Timestamp(d))


def test_reset_needs_a_new_strike_grid_and_a_gap():
    before = _day("2026-01-05", 100, range(80, 125, 5))
    assert len(C.detect_day(before, _day("2026-01-06", 60, range(45, 80, 5)))) == 1      # demerger: grid replaced
    assert C.detect_day(before, _day("2026-01-06", 70, range(55, 125, 5))).empty          # crash: strikes survive
    assert C.detect_day(before, _day("2026-01-06", 95, range(130, 150, 5))).empty         # no gap: not a reset


def test_classify_leaves_splits_to_the_lot_factor():
    e = pd.DataFrame({"date": [pd.Timestamp("2026-01-06")] * 2, "symbol": ["X", "Y"], "kind": "reset", "ratio": [0.6, 0.5]})
    k = C.classify(e, {(pd.Timestamp("2026-01-06"), "Y"): 0.5})
    assert list(k["kind"]) == ["demerger", "split_bonus"] and C.reset_set(k) == {(pd.Timestamp("2026-01-06"), "X")}


def _F(closes):
    days = list(pd.bdate_range("2026-01-01", periods=len(closes)))
    rows = [dict(date=d, symbol="X", expiry=pd.Timestamp("2026-03-26"), open=closes[i - 1] if i else c, close=c, lot=10)
            for i, (d, c) in enumerate(zip(days, closes))]
    return pd.DataFrame(rows), days


def test_ledger_closes_at_the_last_close_before_a_demerger_and_re_enters():
    F, days = _F([100, 100, 100, 60, 61, 62])
    M = LG.Market(F, resets={(days[3], "X")})
    ratios = {("X", 1): pd.Series(0.9, index=days), ("X", -1): pd.Series(1.1, index=days)}
    led = LG.replay(M, days, {d: {"X": 1} for d in days}, ratios)
    first = [p for p, why, d in led.closed if p.symbol == "X"][0]
    assert first.legs[-1].exit_px == 100 and first.legs[-1].exit_why == "demerger"       # no 40% loss booked
    assert led.held["X"].legs[0].entry_date == days[4] and led.held["X"].legs[0].entry_px == 60   # re-entered
    M0 = LG.Market(F, resets=set())                                                        # without the rule
    led0 = LG.replay(M0, days, {d: {"X": 1} for d in days}, ratios)
    assert any("stop" in why for p, why, d in led0.closed)                                 # the gap fires the stop


def test_simulator_books_no_gap_on_a_demerger():
    F, days = _F([100, 100, 100, 60, 61, 62])
    sc = pd.DataFrame([dict(date=d, symbol="X", score=1.0) for d in days])
    mem = {d: {"X": 1} for d in days}
    R = B.simulate(sc, B.Prices(F, resets={(days[3], "X")}), membership=mem, cost=0.0)
    R0 = B.simulate(sc, B.Prices(F, resets=set()), membership=mem, cost=0.0)
    assert abs(R.loc[days[3], "pnl_rs"]) < 1e-9                                            # closed at the last close
    assert R0.loc[days[3], "pnl_rs"] < -300                                                # 10 x (60 - 100) booked
