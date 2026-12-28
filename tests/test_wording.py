"""7.12.0: every line stands in a box, in plain words, and says what the code and the saved tests say."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ui import desk, say  # noqa: E402

PAGES = [ROOT / "app.py", ROOT / "ui" / "desk.py", ROOT / "ui" / "say.py", ROOT / "vaaydo" / "health.py",
         ROOT / "vaaydo" / "curator.py", ROOT / "vaaydo" / "index_desk.py"]
BANNED = re.compile(r"Newey|bhavcopy|Mahalanobis|\bMDE\b|\bHAC\b|causal|block-bootstrap|Net Sharpe|z-score|calendar days|"
                    r"[Aa]nnuali[sz]ed\b|\bbp\b|2023–24H1|2024H2|tracked on paper|top decile|Registered sign|analogs\b.*\b(rose|usual)")


def said(path: Path) -> list[str]:
    """Every string in the code but docstrings, dictionary keys looked up, and what goes to the log."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript):
            skip |= {id(c) for c in ast.walk(n.slice)}
        if isinstance(n, ast.Dict):
            skip |= {id(k) for k in n.keys}
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (
                n.func.attr in {"get", "replace"} or getattr(n.func.value, "id", "") in {"console", "usage"}):
            skip |= {id(c) for a in n.args for c in ast.walk(a)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


def calls(path: Path) -> list[tuple[str, ast.Call]]:
    return [(getattr(n.func, "attr", getattr(n.func, "id", "")), n)
            for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Call)]


def app_function(name: str, **around):
    """One function of app.py on its own: the page itself runs on import."""
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], []), "app.py", "exec"), around)
    return around[name]


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_no_code_or_short_form_reaches_the_page(path):
    columns = {"MDE", "HAC t"}      # the saved test's own column names, renamed before they are drawn
    assert not [s for s in said(path) if BANNED.search(s) and s not in columns]


def test_the_scan_can_fail(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('"""bhavcopy in a docstring is not shown."""\nx = 3\ny = f"bhavcopy {x}"\nconsole.event("bhavcopy")\n',
                   encoding="utf-8")
    assert [s for s in said(bad) if BANNED.search(s)] == ["bhavcopy "]


@pytest.mark.parametrize("path", PAGES[:2], ids=lambda p: p.stem)
def test_no_note_on_the_bare_page_and_every_input_explains_itself(path):
    found = calls(path)
    assert not [n.lineno for name, n in found if name in {"render_note", "caption", "render_interpretation_card"}]
    asked = [n for name, n in found if name in {"selectbox", "date_input", "number_input", "slider", "segmented_control", "radio"}]
    assert asked and not [n.lineno for n in asked if "help" not in {k.arg for k in n.keywords}]


# ---- the saved tests, by the names the page gives them ----
def test_every_saved_test_has_a_plain_name():
    d = ROOT / "data"
    I, W = pd.read_parquet(d / "index_tests.parquet"), pd.read_parquet(d / "workbook_tests.parquet")
    N, T = pd.read_parquet(d / "nifty_combined_tests.parquet"), pd.read_parquet(d / "nifty_combined_trades.parquet")
    codes = set(I["reading"]) | set(W["reading"]) | set(N["read"]) | set(T.iloc[:, 0])
    assert not codes - set(desk.READING)
    assert set(I["period"]) <= set(desk.PERIOD)
    assert {str(s).strip() for s in W["sign"]} <= set(desk.EXPECTED)


def test_the_combined_readings_are_described_by_their_own_tests():
    d = ROOT / "data"
    N, T = pd.read_parquet(d / "nifty_combined_tests.parquet"), pd.read_parquet(d / "nifty_combined_trades.parquet")
    text = desk._combined_text(SimpleNamespace(ntests=N, ntrades=T))
    assert "Precedent passes the stricter test over 5 and 10 sessions, and Agreement passes the stricter test over 10 sessions." in text
    assert "both did worse" in text and desk._all_trail(T)
    none = N.assign(accept=False)
    assert "Precedent fails the stricter test, and Agreement fails" in desk._combined_text(SimpleNamespace(ntests=none, ntrades=None))
    note = desk._strict_note(N)
    assert "Market breadth and advance/decline momentum: far below" in note and "62% of its 8 years" in note


def test_a_missing_reading_is_not_a_disagreement():
    assert desk._agree(0, {"fii": np.nan, "breadth": 1.0}) == "—"
    assert desk._agree(0, {"fii": 1.0, "breadth": -1.0}) == "they differ"
    assert desk._agree(1.0, {"fii": 1.0, "breadth": 1.0}) == "▲ both up"


def test_the_breadth_idea_says_its_side():
    up = pd.DataFrame({"breadth": np.r_[np.full(299, .5), .6]})
    assert "it is long" in desk._breadth_side(up)["Market breadth"]
    assert "it is out" in desk._breadth_side(1 - up)["Market breadth"]
    assert desk._breadth_side(None) == {}


def test_a_put_bar_drawn_down_is_not_a_minus():
    assert desk._lakh([12.5]) == ["12.50 lakh"] and desk._lakh([-3, 3, 0], True) == ["−3.00 lakh", "+3.00 lakh", "0.00 lakh"]


def test_a_cost_reads_as_a_percentage():
    assert desk._cost("38 bp") == "0.38%" and desk._cost("—") == "—"


# ---- small words ----
def test_counts_strikes_and_colours():
    assert say.count(1, "day") == "1 day" and say.count(8, "day") == "8 days"
    assert say.strike(152.5) == "152.5" and say.strike(26000.0) == "26,000" and say.strike(np.nan) == "—"
    assert [say.tone(x) for x in (1, -1, 0, np.nan, None)] == ["success", "danger", "neutral", "neutral", "neutral"]


def test_a_glossary_cannot_carry_markup():
    out = say.glossary({"<b>": "a <i> b"})
    assert "<b>" not in out and "<i>" not in out and "&lt;b&gt;" in out


# ---- the page's own messages ----
def test_a_programs_error_is_not_printed():
    f = app_function("why_failed")
    assert f(RuntimeError("NSE has no file for that day.")) == "NSE has no file for that day."
    assert "secret" not in f(KeyError("secret")) and "KeyError" in f(KeyError("secret"))
    assert f(ConnectionError("x")) == "NSE's server could not be reached."


@pytest.mark.parametrize("was, now, asked, has, hasnt", [
    ("2026-12-24", "2026-12-28", None, "New NSE session: 28 Dec 2026", "nothing"),
    ("2026-12-28", "2026-12-28", "2026-12-28", "published nothing after 28 Dec 2026 yet", "past session"),
    ("2026-06-01", "2026-06-01", "2026-06-01", "a past session", "yet")])
def test_a_refresh_says_what_it_found(was, now, asked, has, hasnt):
    from datetime import date
    for which in ("Stocks", "Indices"):
        st = SimpleNamespace(session_state={"_refreshed": (was, now, which, date.fromisoformat(asked) if asked else None)})
        f = app_function("refreshed_notice", st=st, pd=pd, STOCKS="Stocks", today=date(2026, 12, 28))
        body = f()[0]["body"]
        assert has in body and hasnt not in body
        assert ("ban list" in body) == (which == "Stocks")


def _entries(why):
    drawn = {}
    row = {"symbol": "SAIL", "signal": "2026-12-28", "last": 100.0, "stop": 90.0, "stop_from_last": -.1, "risk_to_stop": 1000.0,
           "range_lo": 95.0, "range_hi": 105.0, "industry": "Metals", "why": why}
    f = app_function("entry_orders", by_opened=lambda d, a: d, r=SimpleNamespace(asof=None), order=lambda p, k: "BUY",
                     fmt_date=str, px=str, pct=str, inr=str, pd=pd,
                     ui=SimpleNamespace(render_table_panel=lambda d, *a, **k: drawn.update(d=d)))
    f(pd.DataFrame([row]))
    return drawn["d"]


def test_an_entry_that_must_wait_says_so_beside_its_order():
    assert _entries("in the F&O ban")["Wait"].tolist() == ["in the F&O ban"]
    assert "Wait" not in _entries("")


def test_the_entry_and_exit_lines_the_page_quotes_are_the_codes():
    from vaaydo.signal import ENTER, STAY
    text = " ".join(said(ROOT / "app.py"))
    for v in (ENTER, 1 - ENTER, STAY, 1 - STAY):
        assert re.search(rf"\b{v * 100:.0f}%", text), v
