"""A file NSE fails to serve is reported and tried again, never stored as "nothing happened"; and the calendar and
health read only what was known (docs/AUDIT.md, sixth pass)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from vaaydo import banlist, bundle, health as HM, indices as I, nse_calendar as NC

DAYS = list(pd.bdate_range("2026-12-21", periods=4))


def _bundle(tmp_path, monkeypatch):
    pd.DataFrame({"date": DAYS}).to_parquet(tmp_path / "futures.parquet")
    old = DAYS[:2]
    pd.DataFrame({"date": old, "symbol": ["SAIL", ""]}).to_parquet(tmp_path / "banlist.parquet")
    pd.DataFrame({"date": old, "client": "FII", "x": 1.0}).to_parquet(tmp_path / "participant_oi.parquet")
    pd.DataFrame({"date": old, "vix": 12.0}).to_parquet(tmp_path / "vix.parquet")
    monkeypatch.setattr(bundle, "ROOT", tmp_path)
    monkeypatch.setattr(bundle, "FUT", tmp_path / "futures.parquet")


def test_a_failed_download_stays_missing_and_is_retried(tmp_path, monkeypatch):
    _bundle(tmp_path, monkeypatch)
    bad = DAYS[2].date()
    monkeypatch.setattr(banlist, "day", lambda d, s=None: None if d == bad else ["BHEL"])
    monkeypatch.setattr(I, "participant_day", lambda d, s=None: None if d == bad else pd.DataFrame({"client": ["FII"], "x": [2.0], "date": [pd.Timestamp(d)]}))
    monkeypatch.setattr(I, "vix_nse", lambda days, session=None: pd.Series(dtype=float) if days[0].date() == bad else pd.Series({days[0]: 13.0}))
    said = []
    bundle.fill_gaps(said.append)
    for f in ("banlist", "participant_oi", "vix"):
        have = set(pd.to_datetime(pd.read_parquet(tmp_path / f"{f}.parquet")["date"]))
        assert DAYS[2] not in have and DAYS[3] in have
    assert len([x for x in said if x.startswith("WARNING") and "23 Dec 2026" in x]) == 3
    monkeypatch.setattr(banlist, "day", lambda d, s=None: [])                              # served the next night: no bans
    bundle.fill_gaps(lambda x: None)
    b = pd.read_parquet(tmp_path / "banlist.parquet")
    assert (b.loc[pd.to_datetime(b["date"]) == DAYS[2], "symbol"] == "").all() and DAYS[2] in set(pd.to_datetime(b["date"]))


def test_live_run_reports_an_unread_ban_list(tmp_path, monkeypatch):
    _bundle(tmp_path, monkeypatch)
    banlist.banned.cache_clear()
    monkeypatch.setattr(banlist, "day", lambda d, s=None: None if d == DAYS[2].date() else ["BHEL"])
    ban, unread = banlist.live(DAYS)
    banlist.banned.cache_clear()
    assert unread == [DAYS[2]] and (DAYS[3], "BHEL") in ban and (DAYS[0], "SAIL") in ban


def test_diwali_with_a_muhurat_session_is_a_session():
    assert pd.Timestamp("2027-10-29").date() not in NC.listed()                            # listed by NSE, traded that evening
    assert NC.sessions_after(pd.Timestamp("2027-10-28"), pd.Timestamp("2027-11-01"), NC.holidays()) == 2


def test_circular_marks_the_muhurat_holiday(tmp_path, monkeypatch):
    import panchang as P
    rows = ["January 26,2028", "March 1,2028", "April 14,2028", "May 1,2028", "August 15,2028", "October 2,2028",
            "October 17,2028 Tuesday Diwali Laxmi Pujan", "November 2,2028", "December 25,2028"]
    t = tmp_path / "c.txt"
    t.write_text("\n".join(rows) + "\nMuhurat Trading will be conducted on October 17, 2028. Timings will be notified.")
    csv = tmp_path / "h.csv"
    csv.write_text("date,source\n2027-01-26,x\n")
    monkeypatch.setattr(P, "HOL", csv)
    P.load_holidays(str(t), "NSE circular X")
    x = pd.read_csv(csv).set_index("date")["source"]
    assert "Muhurat session" in x["2028-10-17"] and x.str.contains("Muhurat").sum() == 1


def _health(n=700):
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2024-07-08", periods=n)
    ic = pd.DataFrame(rng.normal(0.03, 0.1, (n, 1 + len(HM.READINGS))), index=d, columns=["score", *HM.READINGS])
    return ic, pd.DataFrame({"one_lot": rng.normal(3e-4, 4e-3, n)}, index=d)


def test_health_of_a_past_date_uses_only_what_was_known():
    ic, T = _health()
    a = T.index[500]
    x = HM.assess(ic, T, asof=a)
    ic2, T2 = ic.copy(), T.copy()
    ic2.loc[ic2.index > T.index[490]] = -0.5                                               # graded after `a`
    T2.loc[T2.index > a] = -0.05
    y = HM.assess(ic2, T2, asof=a)
    assert (x["signal"], x["returns"], x["ic6"], x["ret6"]) == (y["signal"], y["returns"], y["ic6"], y["ret6"])
    assert x["asof_ic"] == T.index[490] and x["asof_ret"] == a
    assert HM.assess(ic, T, asof=T.index[60]) is None


def test_track_record_check_sees_a_changed_day():
    _, T = _health()
    R = pd.DataFrame({"ret_lot": T["one_lot"]})
    assert HM.disagreement(T, R).empty
    R.loc[pd.Timestamp("2026-09-24"), "ret_lot"] -= 0.009
    assert list(HM.disagreement(T, R).index) == [pd.Timestamp("2026-09-24")]
