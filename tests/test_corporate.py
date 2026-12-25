"""Corporate events as NSE treats an open future (vaaydo/corporate.py), booked identically by the ledger and the
simulator: demerger = settled the evening before; special dividend = credited; split, bonus, rights = rescaled."""
import numpy as np
import pandas as pd
import pytest

from vaaydo import book as B, corporate as C, ledger as LG

EXPS = [pd.Timestamp("2026-01-29"), pd.Timestamp("2026-02-26"), pd.Timestamp("2026-03-26")]
STRIKES = list(range(80, 125, 5))


def _day(d, fut, strikes, settle=None, spot=None, lot=10, symbol="X", exps=EXPS, oi=lambda k: 10 * k):
    rows = []
    for i, e in enumerate(exps):
        c = fut + i * 0.5
        rows.append(dict(inst="STF", symbol=symbol, expiry=e, strike=np.nan, otype="FX", close=c, settle=settle or c,
                         spot=spot or fut, oi=1000, lot=lot))
    for k in strikes:
        for t in ("CE", "PE"):
            rows.append(dict(inst="STO", symbol=symbol, expiry=exps[0], strike=float(k), otype=t, close=1.0, settle=1.0,
                             spot=spot or fut, oi=int(oi(k)), lot=lot))
    return pd.DataFrame(rows).assign(date=pd.Timestamp(d))


def _one(prev, cur):
    e = C.detect_day(prev, cur)
    return [(k, round(v, 4)) for k, v in zip(e["kind"], e["value"])]


def test_ordinary_days_and_crashes_are_not_events():
    a = _day("2026-01-05", 100, STRIKES)
    assert _one(a, _day("2026-01-06", 97, STRIKES)) == []                                # an ordinary dividend or a fall
    assert _one(a, _day("2026-01-06", 60, list(range(45, 125, 5)))) == []                # a crash adds strikes, removes none


def test_special_dividend_is_read_from_the_strikes():
    a = _day("2026-01-05", 100, STRIKES, oi=lambda k: 1000 - 9 * (k - 95) ** 2 // 10 + k)
    shifted = _day("2026-01-06", 97, [k - 2.75 for k in STRIKES], oi=lambda k: 1000 - 9 * (k + 2.75 - 95) ** 2 // 10 + k)
    assert _one(a, shifted) == [("dividend", 2.75)]
    # equal to a whole strike step: most strikes still exist under the same name, the top one is gone
    step = _day("2026-01-06", 95, [k - 5 for k in STRIKES], oi=lambda k: 1000 - 9 * (k + 5 - 95) ** 2 // 10 + k)
    assert _one(a, step) == [("dividend", 5.0)]


def test_split_and_rights_issue_are_ratios():
    a = _day("2026-01-05", 100, STRIKES, lot=450)
    assert _one(a, _day("2026-01-06", 50, [k / 2 for k in STRIKES], lot=900)) == [("ratio", 0.5)]
    f = 450 / 456                                                                          # TATACONSUM, Jul 2024
    assert _one(a, _day("2026-01-06", 98.7, [round(k * f, 2) for k in STRIKES], lot=456)) == [("ratio", round(f, 4))]


def test_settled_contracts_are_seen_the_same_evening():
    a = _day("2026-01-05", 100, STRIKES, settle=99.8, spot=99.8)
    assert C.settled_on(a) == {"X": 99.8}
    assert _one(a, _day("2026-01-06", 60, range(45, 80, 5))) == []                        # new contracts, not an event
    flat = _day("2026-01-05", 100, STRIKES, spot=99.8)
    flat.loc[flat.inst == "STF", ["close", "settle"]] = 100.0                             # three equal closes by chance
    assert C.settled_on(flat) == {}


def test_an_expiry_day_moved_by_nse_is_not_an_event():
    a = _day("2026-01-05", 100, STRIKES)
    moved = _day("2026-01-06", 100, STRIKES, exps=[EXPS[0] - pd.Timedelta(days=1), *EXPS[1:]])
    assert _one(a, moved) == []


# ── both engines, the same events, the same rupees ──
def _F(px, opens=None, lots=None):
    days = list(pd.bdate_range("2026-01-01", periods=len(px)))
    opens = opens or [px[i - 1] if i else c for i, c in enumerate(px)]
    return pd.DataFrame([dict(date=d, symbol="X", expiry=EXPS[2], open=float(o), close=float(c), lot=(lots or [10] * len(px))[i])
                         for i, (d, c, o) in enumerate(zip(days, px, opens))]), days


def _both(px, model, ev, opens=None, lots=None, k=0.9):
    """(simulator rupees, ledger rupees, ledger, days) for a stock with stop ratio k on longs."""
    F, days = _F(px, opens, lots)
    mem = {d: ({"X": m} if m else {}) for d, m in zip(days, model)}
    st = pd.DataFrame([dict(date=d, symbol="X", stopL=1 - (1 - k) / 1.5, stopS=1 + (1 - k) / 1.5) for d in days])
    sc = pd.DataFrame([dict(date=d, symbol="X", score=1.0) for d in days])
    R = B.simulate(sc, B.Prices(F, events=ev), membership=mem, cost=0.0, stops=st, stop_mult=1.5, trail=True)
    M = LG.Market(F, events=ev)
    led = LG.replay(M, days, mem, {("X", 1): pd.Series(1 - (1 - k) / 1.5, index=days), ("X", -1): pd.Series(1 + (1 - k) / 1.5, index=days)})
    tot = 0.0
    for p in [p for p in led.held.values() if not p.pending] + [p for p, *_ in led.closed]:
        for l in p.legs:
            x = l.exit_px if l.exit_px is not None else px[-1]
            tot += p.side * (x - l.entry_px * l.adj) * l.lot
    return R["pnl_rs"].sum(), tot, led, days


def _demerger(day, px):
    return C.Events(settled={(pd.Timestamp(day), "X"): px})


def test_demerger_closes_at_the_settlement_and_re_enters():
    ev = _demerger("2026-01-05", 101)                                                      # day 2; ex-date is day 3
    s, l, led, days = _both([100, 100, 100, 60, 62, 63], [1] * 6, ev, opens=[100, 100, 100, 58, 60, 62])
    p = [p for p, *_ in led.closed][0]
    assert (p.legs[-1].exit_px, p.legs[-1].exit_date, p.legs[-1].exit_why) == (101, days[2], "settled by NSE")
    assert led.held["X"].legs[0].entry_px == 58 and led.held["X"].legs[0].entry_date == days[3]
    assert s == pytest.approx(l) and l == pytest.approx(10 * (101 - 100) + 10 * (63 - 58))


@pytest.mark.parametrize("model,px", [
    ([1, 1, 0, 0, 0, 0], [100, 100, 100, 60, 61, 62]),        # signal left the evening NSE closed the contracts
    ([1, 1, 1, 1, 1, 1], [100, 100, 80, 40, 41, 42]),         # the stop was hit that same close: no re-entry
    ([1, 0, 0, 0, 0, 0], [100, 100, 100, 60, 61, 62]),        # exit already due at that morning's open
    ([0, 1, 1, 1, 1, 1], [100, 100, 100, 60, 61, 62]),        # entered that very morning
])
def test_engines_agree_around_a_demerger(model, px):
    opens = [px[0], px[0], px[1], px[3] - 2, px[3], px[4]]        # the ex-date opens at its new level
    s, l, led, days = _both(px, model, _demerger("2026-01-05", px[2]), opens=opens)
    assert s == pytest.approx(l) and s > -10 * 25               # the 40-rupee gap is never booked
    if px[2] == 80:
        assert "X" not in led.held


def test_special_dividend_is_not_a_loss_and_moves_the_stop():
    F, days = _F([100, 100, 100, 92, 92, 92])
    ev = C.Events(dividend={(days[3], "X"): 8.0})
    s, l, led, _ = _both([100, 100, 100, 92, 92, 92], [1] * 6, ev, opens=[100, 100, 100, 92, 92, 92], k=0.93)
    assert s == pytest.approx(l) == pytest.approx(0.0) and "X" in led.held                  # 92 would be under 100 x 0.93
    assert led.held["X"].stop == pytest.approx(92 * 0.93)
    s0, _, led0, _ = _both([100, 100, 100, 92, 92, 92], [1] * 6, C.Events(), opens=[100, 100, 100, 92, 92, 92], k=0.93)
    assert s0 == pytest.approx(-80) and led0.closed                                         # uncredited: a loss and a false stop


@pytest.mark.parametrize("model", [[1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1], [-1, -1, -1, -1, 0, 0]])
def test_engines_agree_through_dividends_and_ratios(model):
    F, days = _F([100] * 6)
    ev = C.Events(dividend={(days[3], "X"): 5.0})
    s, l, *_ = _both([100, 101, 102, 96, 97, 98], model, ev, opens=[100, 100, 101, 95, 96, 97])
    assert s == pytest.approx(l)
    ev = C.Events(ratio={(days[3], "X"): 0.5})
    s, l, *_ = _both([100, 101, 102, 52, 53, 54], model, ev, opens=[100, 100, 101, 51, 52, 53], lots=[10, 10, 10, 20, 20, 20])
    assert s == pytest.approx(l)


def test_history_is_made_continuous_once():
    d = pd.bdate_range("2026-01-01", periods=4)
    h = pd.DataFrame(dict(date=d, symbol="X", open=1.0, high=1.0, low=1.0, close=[100.0, 100, 50, 51]))
    ev = C.Events(ratio={(d[2], "X"): 0.5})
    assert C.back_adjust(h, ev, after=d[1])["close"].tolist() == [50, 50, 50, 51]
    assert C.back_adjust(h, ev, after=d[3])["close"].tolist() == [100, 100, 50, 51]          # already carried by the file
    s = C.Events(settled={(d[1], "X"): 100.0})
    once = C.back_adjust(h, s)
    assert once["close"].tolist() == [50, 50, 50, 51] and C.back_adjust(once, s).equals(once)
