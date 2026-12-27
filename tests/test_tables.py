"""A table wider than its frame, on a tablet or a computer: the row's name stays in view, and long text wraps."""

import re

import pandas as pd

from ui import components


def _drawn(monkeypatch, df, **k):
    seen = {}
    monkeypatch.setattr(components, "_components_html", lambda html, **kw: seen.update(html=html, **kw))
    components.render_data_table(df, **k)
    m = re.search(r'class="tt-scroll" data-pin="(\d+)" data-most="(\d+)"', seen["html"])
    return int(m.group(1)), int(m.group(2)), seen


def test_the_column_that_names_the_row_is_the_one_that_stays(monkeypatch):
    row = {"date": "01 Jan 2027", "name": "SAMPLE LIMITED", "note": "A sentence that ran on one line for a screen."}
    pin, most, seen = _drawn(monkeypatch, pd.DataFrame([row] * 3), label_col="name", show_index=False)
    assert pin == 1 and most >= seen["height"]
    assert ".tab td.wrap" in seen["html"] and "white-space:normal" in seen["html"]
    assert _drawn(monkeypatch, pd.DataFrame({"a": [1.0]}, index=["Row"]), index_label="Name", show_index=True)[0] == 0


def test_a_table_cut_to_its_height_is_not_made_taller(monkeypatch):
    pin, most, seen = _drawn(monkeypatch, pd.DataFrame([{"name": "x", "v": 1.0}] * 90), label_col="name", show_index=False)
    assert abs(most - seen["height"]) <= 60


def test_the_latest_session_note_knows_a_closed_day():
    from vaaydo.nse_calendar import latest_session_note as note
    assert note("2026-12-24", "2026-12-27", "2026-12-27") == \
        "NSE was closed on 27 Dec; showing its last session, 24 Dec 2026."               # a Sunday, after a holiday
    assert "file for 24 Dec is not out yet" in note("2026-12-23", "2026-12-24", "2026-12-24")
    assert "file for 24 Dec has not been published" in note("2026-12-23", "2026-12-27", "2026-12-27")


def test_a_line_does_not_break_inside_a_date_or_a_figure():
    glue = components._glue
    assert glue("to 29 Dec") == "to 29\u00a0Dec" and glue("27 Dec 2025 \u2013 24 Dec 26") == "27\u00a0Dec\u00a02025 \u2013 24\u00a0Dec\u00a026"
    assert glue("at t \u2265 1 in") == "at t\u00a0\u2265\u00a01 in" and glue("a \u00b7 b") == "a\u00a0\u00b7 b"
    assert glue("at t 3.18 (t \u22120.5)") == "at t\u00a03.18 (t\u00a0\u22120.5)"
    assert glue("\u20b92.72 L marked") == "\u20b92.72\u00a0L marked" and glue("12 to 15 names") == "12 to 15 names"


def test_the_rollover_chart_names_the_months_it_has_no_bar_for():
    from ui.desk import _left_out
    assert _left_out(["2026-08-25", "2026-10-27"]) == " \u00b7 no session that day in Sep 26"
    assert _left_out(["2026-08-25", "2026-09-29"]) == "" and _left_out([]) == ""
