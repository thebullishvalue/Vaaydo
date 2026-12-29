"""
VAAYDO — F&O trade screener.                 streamlit run app.py

Pick a universe and a date in the rail, press Run: every NSE F&O stock is screened on
where its options market is positioned, and the trades come out as tickets.
"""
from __future__ import annotations

import html
import warnings
from time import perf_counter
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

import boot

for attempt in boot.attempts():
    with attempt:
        import ui.components as ui
        from ui import usage
        from ui.theme import inject_css, one_stays, keep_day, keep_pick, keep_view, kept_appearance, progress_bar, chart_layout, style_axes, chart_color
        from vaaydo import curator, index_desk
        from vaaydo.clock import IST, today_ist
        from vaaydo.logger_config import console, capture_library_output, route_logging
        import ui.desk as desk_view
        from ui import say
        from vaaydo.universe import UNIVERSES, constituents

VERSION = "7.14.0"
_FAVICON = (  # Tattva's exact tab icon (its cobalt ring-and-line mark), the same bytes as every member's, so the
              # family's tabs match
    "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9Ij"
    "AgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOC"
    "Igc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIz"
    "NENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bm"
    "QiLz48L3N2Zz4="
)
STOCKS, INDICES = "F&O Stocks", "Indices · NIFTY & BANKNIFTY"
st.set_page_config(page_title="VAAYDO | F&O Trade Screener", page_icon=_FAVICON, layout="wide",
                   initial_sidebar_state="expanded")

# ── appearance (the family's pattern, as in Sanket) ─────────────────────────
# The choice lives in a DURABLE session key, never a widget key: Streamlit drops the state
# of a widget that a run did not reach, and the switch sits at the foot of the rail, below
# RUN. It is read here, before anything is styled, so chrome and charts agree on one theme
# for the whole run. Paper leads, as in every member of the family but Sanket: the order is the
# default and the switch's left-to-right order, one fact. config.toml's base stays dark, as in
# Tattva: theme.css is built Slate-first and LIGHT_TOKENS reclaims the natives for Paper.
APPEARANCES = ("Paper", "Slate")
_THEME_CHOICE = "theme_choice"


def theme_choice() -> str:
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else kept_appearance(APPEARANCES)


st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
inject_css(theme=st.session_state["theme"])
keep_pick("vaaydo_kind", "sb_kind", (STOCKS, INDICES), STOCKS)
keep_pick("vaaydo_filter", "sb_universe", UNIVERSES, "All F&O stocks")
keep_view("vaaydo_mode", "sb_mode", ("Single Date", "Historical Range"), "Single Date")
keep_day("vaaydo_date", "sb_date", today_ist(), date(2024, 10, 1))
keep_day("vaaydo_start", "sb_start", today_ist(), date(2024, 7, 8), today_ist() - timedelta(days=365))
keep_day("vaaydo_end", "sb_end", today_ist(), date(2024, 7, 8))
# The terminal: the masthead once per process, yfinance and the engine's own log in the run trace.
capture_library_output()
route_logging(console, names=("vaaydo",))
console.banner("VAAYDO", VERSION, "F&O Trade Screener · Option Positioning · Stock Futures",
               {"Data": "NSE end-of-day archives · data/ bundle since Jul 2024"})
usage.begin()
usage.view(theme=theme_choice())


def _choose_appearance() -> None:
    """Runs before the page does, so the press draws it once. Stored after the control was read, it was drawn twice."""
    st.session_state[_THEME_CHOICE] = st.session_state["theme_mode"]


def render_appearance_control() -> None:
    """The theme switch: the LAST control in the rail, pinned to its foot by the stylesheet."""
    with st.container(key="appearance"):
        st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
        mode = st.segmented_control("Appearance", list(APPEARANCES), key="theme_mode",
                                    on_change=one_stays("theme_mode", theme_choice(), _choose_appearance), label_visibility="collapsed",
                                    help="Paper is light, for reading and print. Slate is dark, for working at night.")
        if mode is not None and mode != theme_choice():
            st.session_state[_THEME_CHOICE] = mode
            st.rerun()
TRACK = "data/track_record.parquet"
TRACK_BOOKS = (("one_lot", "One lot each"), ("equal_rupees", "Equal rupees"))
TRACK_SHORT = {"one_lot": "One lot each", "equal_rupees": "Equal rupees"}      # a table's first column: under half a phone
TRACK_HUE = {"one_lot": "cyan", "equal_rupees": "slate"}      # blue beside violet could not be told apart; the reference is grey


# ── formatting ──────────────────────────────────────────────────────────────
def inr(x, sign=False) -> str:
    if x is None or not isinstance(x, (int, float, np.floating)) or not np.isfinite(x):
        return "—"
    s = "-" if x < 0 else ("+" if sign and x > 0 else "")      # the same minus as every other formatter
    x = abs(x)
    if x >= 1e7:
        return f"{s}₹{x / 1e7:.2f}\u00a0Cr"
    if x >= 1e5:
        return f"{s}₹{x / 1e5:.2f}\u00a0L"      # the unit stays with its figure at a line's end
    return f"{s}₹{x:,.0f}"


def pct(x, sign=True, d=1) -> str:
    try:
        if x is None or not np.isfinite(x):
            return "—"
        x = round(float(x), d + 2) + 0.0          # no "-0.0%"
        return f"{x:+.{d}%}" if sign and x else f"{x:.{d}%}"          # nor "+0.0%"
    except (TypeError, ValueError):
        return "—"


def px(x) -> str:
    try:
        return f"{x:,.2f}" if np.isfinite(x) else "—"
    except TypeError:
        return "—"


def volpts(x) -> str:
    """An implied-volatility DIFFERENCE (skew, call-put spread) in vol points: 0.021 -> +2.1 pts."""
    try:
        v = round(x * 100, 1) + 0.0
        return (f"{v:+.1f} pts" if v else "0.0 pts") if np.isfinite(x) else "—"
    except TypeError:
        return "—"


def rank(x) -> str:
    """A cross-sectional percentile rank, one decimal: 94.96% must not read as the 95% entry line."""
    try:
        return f"{x * 100:.1f}%" if np.isfinite(x) else "—"
    except TypeError:
        return "—"


def rank_pts(x, sign=True) -> str:
    """A change or gap in percentile POINTS (not a percent change)."""
    try:
        v = round(x * 100, 1) + 0.0
        return (f"{v:+.1f} pts" if sign and v else f"{abs(v):.1f} pts") if np.isfinite(x) else "—"
    except TypeError:
        return "—"


def side_text(side) -> str:
    """A side, written one way everywhere: the triangle and the word (inked by the table)."""
    s = str(side or "").upper()
    return "▲ LONG" if s == "LONG" else "▼ SHORT" if s == "SHORT" else "—"


def by_opened(df: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Positions newest first, by the day each was opened: tomorrow's entries (opened at the
    next open) lead, then each held position by its entry date. A tie is broken by the
    stronger signal (score rank furthest from 50%), then the symbol. Long and short are not
    grouped: the side is told by its ink, not by where the row sits."""
    if df is None or not len(df):
        return df
    nxt = pd.Timestamp(asof or today_ist()) + pd.Timedelta(days=1)
    opened = pd.to_datetime(df["entry_date"]) if "entry_date" in df else pd.Series(pd.NaT, index=df.index)
    if "action" in df:
        opened = opened.where(df["action"] != "ENTER", nxt)
    strength = (pd.to_numeric(df["score"], errors="coerce") - 0.5).abs() if "score" in df else 0
    return (df.assign(_o=opened.fillna(nxt), _s=strength)
              .sort_values(["_o", "_s", "symbol"], ascending=[False, False, True]).drop(columns=["_o", "_s"]))


def fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%d %b %y") if d is not None and not pd.isna(d) else "—"


# ── rail ────────────────────────────────────────────────────────────────────
with st.sidebar:
    ui.render_nav_brand("VAAYDO", "वायदो · F&O Trade Screener")
    st.markdown('<div class="sidebar-title">Universe</div>', unsafe_allow_html=True)
    kind = st.selectbox("Universe", [STOCKS, INDICES], key="sb_kind", label_visibility="collapsed",
                        help="F&O Stocks screens every stock with futures and options and gives trades. Indices reads "
                             "NIFTY and BANKNIFTY and gives none.")
    universe = "All F&O stocks"
    if kind == STOCKS:
        st.markdown('<div class="sidebar-title">Filter</div>', unsafe_allow_html=True)
        universe = st.selectbox("Filter", UNIVERSES, key="sb_universe", label_visibility="collapsed",
                                help="Shows only the stocks in this index, by its list today. Every F&O stock is still "
                                     "ranked, so the signals do not change.")
    st.markdown('<div class="sidebar-title">Analysis Mode</div>', unsafe_allow_html=True)
    mode = st.selectbox("Mode", ["Single Date", "Historical Range"], key="sb_mode", label_visibility="collapsed",
                        help="Single Date shows one evening: its orders, positions and readings. Historical Range shows the "
                             "trades closed between two dates." if kind == STOCKS else
                             "Single Date draws the charts over the two years before the date. Historical Range draws them "
                             "between the two dates you pick.")
    today = today_ist()
    if mode == "Single Date":
        st.markdown('<div class="sidebar-title">Analysis Date</div>', unsafe_allow_html=True)
        asof = st.date_input("Date", format="DD/MM/YYYY", min_value=date(2024, 10, 1), max_value=today, key="sb_date",
                             label_visibility="collapsed",
                             help="The evening to read. On a day with no NSE file yet, the last session before it is shown.")
        start = None
    else:
        # one under the other: side by side, the rail cut each date to "2025/12/2"
        st.markdown('<div class="sidebar-title">From</div>', unsafe_allow_html=True)
        start = st.date_input("Start", format="DD/MM/YYYY", min_value=date(2024, 7, 8), max_value=today,
                              key="sb_start", label_visibility="collapsed",
                              help="Trades closed on or after this date are counted." if kind == STOCKS else
                                   "The charts start on this date.")
        st.markdown('<div class="sidebar-title">To</div>', unsafe_allow_html=True)
        asof = st.date_input("End", format="DD/MM/YYYY", min_value=date(2024, 7, 8), max_value=today, key="sb_end",
                             label_visibility="collapsed",
                             help="Trades closed up to this date are counted, and the positions are as of its close."
                                  if kind == STOCKS else "The readings are as of this date's close.")
    run_clicked = st.button("RUN DESK" if kind == INDICES else ("RUN SCREENER" if mode == "Single Date" else "RUN HISTORY"),
                            type="primary", width="stretch")
    session_box = st.container()     # Refresh data, filled once the run below is known
    render_appearance_control()


@st.cache_resource(show_spinner=False)
def _runs() -> dict:
    """Finished runs, shared across sessions, keyed by (kind, as-of, hour)."""
    return {}


def clear_caches() -> None:
    """Everything a refresh must re-read: the finished runs, the ban list, index lists, the holiday list."""
    from vaaydo import banlist, nse_calendar, universe
    _runs().clear()
    for f in (banlist.banned, nse_calendar.listed, universe.constituents):
        f.cache_clear()


def cached(kind: str, asof_key: str, hour_key: str, compute, keep: int = 6):
    """A finished run if this hour already has one, else ``compute()``, kept for the hour.

    The results are cached by hand, not by decorating the engines: a decorated function
    cannot take the progress callback (the bar sat on its first step for the whole
    computation, then jumped to the end), and Streamlit would replay any element it drew.
    """
    store, k = _runs(), (kind, asof_key, hour_key)
    if k not in store:
        result = compute()
        held = [x for x in store if x[0] == kind]          # oldest first: a dict keeps insertion order
        for old in held[: max(0, len(held) - keep + 1)]:
            store.pop(old, None)
        store[k] = result
    return store[k]


#: Each engine step as the progress card shows it: the step, and what it is working on.
#: The engines report a lower-case key; the card shows the family's step and detail line.
_STEPS = {
    "loading the bundle":        ("Loading the History", "every session since Jul 2024"),
    "fetching nse files":        ("Fetching NSE Files", "NSE's daily F&O file · the sessions not yet stored"),
    "scoring positioning":       ("Scoring Positioning", "option positioning · every F&O stock"),
    "pragyam levels":            ("Pragyam Levels", "stops and ranges · up to the date you picked"),
    "checking the f&o ban list": ("Checking the F&O Ban List", "stocks closed to new positions"),
    "replaying the book":        ("Replaying the Book", "fills, rolls, stops · one lot each"),
    "reading option flow":       ("Reading Option Flow", "every contract against the session before"),
    "assembling the screen":     ("Assembling the Screen", "positions · closed trades · tonight's tickets"),
    "analysis complete":         ("Analysis Complete", "tickets ready"),
    "reading the index chains":  ("Reading the Index Chains", "NIFTY · BANKNIFTY"),
    "loading index history":     ("Loading Index History", "NIFTY · BANKNIFTY · 2019 → today"),
    "reading new sessions":      ("Reading New Sessions", "NSE's daily F&O files not yet stored"),
    "participant positions":     ("Participant Positions", "FII · DII · Pro · Client"),
    "india vix":                 ("India VIX", "NSE volatility index"),
    "option chains":             ("Option Chains", "open interest · dealer gamma · volatility by strike"),
    "market breadth":            ("Market Breadth", "NSE stocks rising and falling"),
    "verdicts":                  ("Evidence", "past tests · today's paper positions"),
    "desk ready":                ("Desk Ready", "NIFTY · BANKNIFTY"),
}


def step(slot, pct: int, key: str) -> None:
    label, sub = _STEPS.get(key.lower(), (key, ""))
    progress_bar(slot, pct, label, sub)


def traced(slot, title: str, request: dict, compute, summarize):
    """``compute`` as a family-console run: its request, each engine step as a numbered, timed
    step (the progress hook opens them), a card of what it produced, and the closing line.
    Called only when a run is actually computed: a run served from the hour's store prints nothing."""
    def go():
        console.header(f"VAAYDO · {title}", VERSION)
        console.main_header("Request", request)

        def hook(p, key):
            step(slot, p, key)
            label, sub = _STEPS.get(key.lower(), (key, ""))
            console.begin_step(label, sub)
        try:
            out = compute(hook)
        except Exception as e:
            console.end_step(f"{type(e).__name__}: {e}", "fail")
            console.end_run("FAILED")
            raise
        console.end_step()
        card, notes = summarize(out)
        console.summary("Result", card)
        for n in notes:
            console.info(n)
        console.end_run()
        return out
    return go


def _run_card(r) -> tuple[dict, list]:
    p, sc = r.positions, r.screen
    act = p["action"].value_counts() if len(p) and "action" in p else pd.Series(dtype=int)
    ready = int(sc["state"].isin(["READY ▲", "READY ▼"]).sum()) if len(sc) and "state" in sc else 0
    nb_date, nb = r.ban_next
    held_ = p[p["action"] != "EXIT"] if len(p) and "action" in p else p
    rolls = held_["roll_on"].dropna() if len(held_) and "roll_on" in held_ else pd.Series(dtype=object)
    nxt = rolls.min() if len(rolls) else None
    return ({"As of": f"{r.asof:%Y-%m-%d}", "Screened": f"{len(sc)} F&O stocks",
             "Orders": f"{int(act.get('ENTER', 0))} enter · {int(act.get('EXIT', 0))} exit at the next open",
             **({"Next roll": f"{int((rolls == nxt).sum())} position{'s' * (int((rolls == nxt).sum()) != 1)} at the "
                              f"{pd.Timestamp(nxt):%Y-%m-%d} close"} if nxt is not None else {}),
             "Book": f"{len(held_)} positions after the next open",
             "Stop levels": getattr(r, "levels", "") or "—",
             "Watchlist": f"{ready} near an entry", "Option contracts": f"{len(r.contracts):,}",
             "Closed trades": f"{len(r.trades):,} since Jul 2024",
             **({"F&O ban": f"{len(nb or [])} name{'s' * (len(nb or []) != 1)} for {nb_date:%Y-%m-%d}"} if nb_date else {}),
             **({"Renamed": ", ".join(f"{o} → {n}" for n, (o, _) in r.renames.items())} if r.renames else {})},
            list(r.notes))


def _desk_card(d) -> tuple[dict, list]:
    syms = ", ".join(sorted(d.views)) if d.views else "none"
    return ({"As of": f"{d.asof:%Y-%m-%d}", "Index history": f"{len(d.panel):,} rows",
             "Participants": f"{len(d.participants):,} sessions", "India VIX": f"{len(d.vix):,} sessions",
             "Option chains": syms, "Breadth": f"{len(d.breadth):,} sessions",
             "Registered tests": f"{len(d.tests)} + {len(d.wb_tests)} workbook + {len(d.ntests)} NIFTY"},
            list(d.notes))


@st.cache_data(show_spinner=False)
def track() -> pd.DataFrame:
    return pd.read_parquet(TRACK)


@st.cache_data(show_spinner=False)
def health_state(asof=None) -> dict | None:
    """The book's health (vaaydo/health.py) as known at the close of `asof`, from the ICs the nightly refresh ships.
    None if not shipped yet or fewer than six months were known."""
    from vaaydo import health as HM
    try:
        return HM.assess(pd.read_parquet(HM.HEALTH), track(), asof)
    except Exception as e:
        console.event("source", "failed", "health panel", once="health", why=f"{type(e).__name__}: {e}", instead="no Health")
        return None


HEALTH_TONE = {"green": ("success", "Green"), "amber": ("warning", "Amber"), "red": ("danger", "Red")}


def uni_filter(df: pd.DataFrame, members) -> pd.DataFrame:
    if members is None or df is None or df.empty or "symbol" not in df:
        return df
    return df[df["symbol"].isin(members)]


# ── run ─────────────────────────────────────────────────────────────────────
refresh = st.session_state.pop("_refresh", False)
prev_asof = None
if refresh:
    usage.event("session", "reset", by="Refresh data")
    # same settings as the run on screen, with everything re-read first
    clear_caches()
    if st.session_state.get("view") == INDICES and st.session_state.get("desk") is not None:
        m0 = st.session_state.get("desk_meta", {})
        kind = INDICES
        prev_asof = getattr(st.session_state["desk"], "asof", None)
    elif st.session_state.get("run") is not None:
        m0 = st.session_state.get("run_meta", {})
        kind = STOCKS
        universe = m0.get("universe", universe)
        prev_asof = st.session_state["run"].asof
    else:
        m0 = {}
    mode, start, asof = m0.get("mode", mode), m0.get("start", start), m0.get("asof", asof)
    if mode == "Single Date" and asof is not None and asof >= today - timedelta(days=1):
        asof = today                       # "latest": pick up a session published since
    run_clicked = True
_fresh: list[str] = []                    # filled when a run is computed, not taken from the hour's store


def _computing(compute):
    def go():
        _fresh.append("")
        return compute()
    return go


def why_failed(e: Exception) -> str:
    """What the page says of a failed run. A program's own error goes to the log; one we raise is already a sentence."""
    if type(e) is RuntimeError and str(e):
        return str(e)
    if type(e).__module__.split(".")[0] in {"requests", "urllib3"} or isinstance(e, (ConnectionError, TimeoutError)):
        return "NSE's server could not be reached."
    return f"One step of the run stopped with an error ({type(e).__name__}). The log has the details."


_t0 = perf_counter()
if run_clicked and kind == INDICES:
    slot = st.empty()
    key = "latest" if asof >= today else asof.isoformat()
    try:
        step(slot, 5, "reading the index chains")
        dk = cached("desk", key, datetime.now(IST).strftime("%Y-%m-%d %H"),
                    _computing(traced(slot, "Index desk", {"Indices": "NIFTY · BANKNIFTY", "As of": key, "Mode": mode},
                                      lambda hook: index_desk.run(None if key == "latest" else date.fromisoformat(key),
                                                                  progress=hook), _desk_card)), keep=4)
        step(slot, 100, "desk ready")
        st.session_state["desk"] = dk
        st.session_state["view"] = INDICES
        st.session_state["desk_meta"] = dict(mode=mode, start=start, asof=asof)
        st.session_state["run_error"] = None
        if refresh:
            st.session_state["_refreshed"] = (prev_asof, getattr(dk, "asof", None), INDICES, asof)
        usage.event("run", "ok" if _fresh else "cached", "index desk", since=_t0, asof=f"{dk.asof:%d %b %Y}", mode=mode)
    except Exception as e:
        st.session_state["run_error"] = why_failed(e)
        usage.event("run", "failed", "index desk", since=_t0, asof=key, mode=mode, why=f"{type(e).__name__}: {e}")
    slot.empty()
elif run_clicked:
    slot = st.empty()
    key = "latest" if asof >= today else asof.isoformat()
    try:
        step(slot, 3, "loading the bundle")
        r = cached("run", key, datetime.now(IST).strftime("%Y-%m-%d %H"),
                   _computing(traced(slot, "F&O screener", {"Universe": universe, "As of": key, "Mode": mode},
                                     lambda hook: curator.run(None if key == "latest" else asof, progress=hook), _run_card)))
        step(slot, 100, "analysis complete")
        st.session_state["run"] = r
        st.session_state["run_meta"] = dict(universe=universe, mode=mode, start=start, asof=asof)
        st.session_state["view"] = STOCKS
        st.session_state["run_error"] = None
        if refresh:
            st.session_state["_refreshed"] = (prev_asof, r.asof, STOCKS, asof)
        usage.event("run", "ok" if _fresh else "cached", "screener", since=_t0, asof=f"{r.asof:%d %b %Y}", universe=universe, mode=mode)
    except Exception as e:
        st.session_state["run_error"] = why_failed(e)
        usage.event("run", "failed", "screener", since=_t0, asof=key, universe=universe, mode=mode, why=f"{type(e).__name__}: {e}")
    slot.empty()

def _set_refresh(v=True) -> None:
    st.session_state["_refresh"] = v


if st.session_state.get("run") is not None or st.session_state.get("desk") is not None:
    with session_box:
        st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
        st.button("Refresh data", type="secondary", width="stretch", on_click=_set_refresh,
                  help="Looks for NSE files published since this run (the evening file comes around 18:00 IST) and runs again "
                       "with the same settings. A stock run also reads the F&O ban list and the index lists again.")


r: curator.Run | None = st.session_state.get("run")
meta = st.session_state.get("run_meta", {})


#: The landing page's three segments, as data: Engines, Inputs & Scope, Run Outputs, in the
#: order Arthagati reads them. Plain words first; a method's name only where it helps.
_OUTPUTS = (
    ("Tonight's orders", "New longs and shorts, exits and rolls, each with its contract, "
                         "quantity and stop."),
    ("The book", "Every position with its entry, rolls, profit or loss and stop, and the "
                 "exposure by industry."),
    ("The market around it", "The watchlist, what each industry did, who is opening positions, "
                             "an option-contract scanner and every stock's readings."),
    ("The record", "The track record since 2019, every closed trade since July 2024, and the "
                   "definitions behind it all."),
)


def landing():
    """Cold start, as every member of the family opens: the masthead, the claim and one line on
    what to do, then Engines, Inputs & Scope and Run Outputs (Arthagati's three). The record and
    the worst drawdown in the panels are computed from the track record, not typed."""
    ui.render_header("VAAYDO", "F&O Trade Screener · Option Positioning · Stock Futures")
    run_error_state()
    st.markdown("""<div class="lede">
  <div class="lede-claim">Every NSE F&amp;O stock, screened each evening on where its options market is positioned —
    and the futures trades that follow from it, ready to place.</div>
  <div class="lede-cta">Pick a universe, a mode and a date in the rail, then <strong>Run</strong>.</div>
</div>""", unsafe_allow_html=True)
    x = track()["one_lot"]
    eq = (1 + x).cumprod()
    ret, worst = x.mean() * 252, (eq / eq.cummax() - 1).min()
    ui.render_section_header(
        "Engines",
        "Where each trade comes from, how its risk is held, and how the book is kept: the three "
        "parts of every evening's screen.",
        icon="cpu")
    ui.render_system_grid((
        ("Option Positioning", "The signal",
         "Scores every F&O stock each evening on how its options market is positioned. When the "
         "options crowd leans hardest towards puts, the stock has tended to beat its peers over "
         "the following weeks; hardest towards calls, it has lagged. The extremes become trades in "
         "stock futures.",
         (("Enter", "Top or bottom 5%"), ("Hold", "While inside 15%"),
          ("Since 2019", f"≈ {ret:.0%} a year (tested)"))),
        ("Risk", "The stop · from Pragyam",
         "Every position carries a trailing stop, set from the distance that Pragyam measures for "
         "that stock, checked on the close and acted on at the next open. After a stop the name stays out "
         "until its signal resets, so a bad move is not chased.",
         (("Stop", "Trailing, 1.5× Pragyam's"), ("After a stop", "Out until it resets"),
          ("Worst drawdown", f"{worst:.0%} since 2019"))),
        ("The Book", "Positions · one lot each",
         "Holds one lot of every stock with a signal, long and short, whatever its size in rupees. "
         "Orders go in at the next open, and a position moves to the next month's contract three "
         "sessions before expiry.",
         (("Positions", "About 30 at a time"), ("Capital", "≈ ₹2 Cr gross · ₹40–50 L margin"),
          ("Each evening", "Usually 3 to 6 orders"))),
    ))
    ui.render_section_header(
        "Inputs & Scope",
        "What a run screens, what the index desk reads, and how far back the record goes.",
        icon="database")
    ui.render_kpi_strip([
        dict(label="F&O Stocks", value="~220", subtext="Every stock with futures and options on the NSE, every "
                                                       "session; an index list narrows the screen"),
        dict(label="Index Desk", value="2", subtext="NIFTY and BANKNIFTY: options, volatility, breadth and who "
                                                    "holds what; a read of the market, not a source of trades"),
        dict(label="History", value="Oct 2024 →", subtext="Any evening since can be screened; closed trades go back "
                                                          "to July 2024, and the test of the signal to 2019"),
    ], max_cols=3, key="landing-cov")
    ui.render_section_header(
        "Run Outputs",
        "What a stock run puts on screen, in the order a trader uses it.",
        icon="target")
    ui.render_outcome_grid(_OUTPUTS)


def footer():
    """The family's footer: product, author, version, the time it was drawn (IST)."""
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    st.markdown(f'<div class="app-footer"><div class="content">© {ist.year} <strong>VAAYDO</strong>&nbsp;&nbsp;·&nbsp; '
                f'@thebullishvalue&nbsp;&nbsp;·&nbsp; v{VERSION}&nbsp;&nbsp;·&nbsp; {ist:%Y-%m-%d %H:%M:%S} IST</div></div>',
                unsafe_allow_html=True)


def run_error_state() -> None:
    """A failed run, said once: under the masthead on the cold start, under the command bar otherwise."""
    if st.session_state.get("run_error"):
        kept = st.session_state.get("view") is not None
        ui.render_empty_state("The run did not finish", html.escape(st.session_state["run_error"])
                              + (" The page below is still the last run that did." if kept else ""),
                              eyebrow="Run failed", action_label="Try another date, or run again in a minute")


def refreshed_notice() -> list:
    rf = st.session_state.pop("_refreshed", None)
    if not rf:
        return []
    was, now, which, asked = rf
    also = " The F&O ban list and the index lists were read again." if which == STOCKS else ""
    if was is not None and now is not None and pd.Timestamp(now) > pd.Timestamp(was):
        body = f"New NSE session: {pd.Timestamp(now):%d %b %Y} (was {pd.Timestamp(was):%d %b %Y})."
    elif asked is not None and asked < today:
        body = f"This run is of {pd.Timestamp(now):%d %b %Y}, a past session, so nothing newer is looked for."
    else:
        body = (f"NSE has published nothing after {pd.Timestamp(now):%d %b %Y} yet (the evening file comes around "
                "18:00 IST).")
    return [dict(kind="info", title="Refreshed", body=body + also)]


_failed = st.session_state.get("run_error") or ""
view = st.session_state.get("view")
if view == INDICES and st.session_state.get("desk") is not None:
    with usage.drawing("Indices", failed=_failed, mode=st.session_state.get("desk_meta", {}).get("mode")):
        run_error_state()
        ui.render_notice_rail(refreshed_notice())
        desk_view.render(st.session_state["desk"], st.session_state.get("desk_meta", {}))
        footer()
    st.stop()
if r is None or view != STOCKS:
    with usage.drawing("Start", failed=_failed):
        landing()
        footer()
    st.stop()

# ── results ─────────────────────────────────────────────────────────────────
_t0, st.session_state["_usage_page"] = perf_counter(), meta.get("mode", "Screener")


def _exported(what: str):
    return lambda: usage.event("export", "ok", what)


members = constituents(meta.get("universe", "All F&O stocks"))
asked = meta.get("universe", "All F&O stocks")
uname = asked if members is not None else "All F&O stocks"      # no list, no filter: the page must not carry its name
scr = uni_filter(r.screen, members)
pos = uni_filter(r.positions, members)
legs = uni_filter(r.legs, members)
book_pos, book_legs = pos, legs          # one lot of every position: no capital sizing
T = track()
if meta.get("mode") == "Single Date":
    T = T[T.index <= r.asof]          # a past-dated run shows only what was known that evening
new_l = scr[scr["state"] == "▲ NEW"]
new_s = scr[scr["state"] == "▼ NEW"]
# "held" = the book after the next open: positions kept plus new entries (exits leave at that open)
held = book_pos[book_pos["action"] != "EXIT"] if len(book_pos) else book_pos
RANGE = meta.get("mode") == "Historical Range"
# Every chart and table panel's context line (universe · date · units) reads these, as in
# Sanket: built from the same values as the command bar, so the two cannot disagree.
st.session_state["active_universe"] = uname
st.session_state["active_timeframe"] = (
    f"{pd.Timestamp(meta.get('start') or date(2024, 7, 8)):%d %b %Y} – {r.asof:%d %b %Y}" if RANGE
    else f"{r.asof:%d %b %Y}")
if RANGE:
    ui.render_top_bar(target=uname.upper(), status_label="Historical Range", status_tone="accent",
                      meta_items=[("From", pd.Timestamp(meta.get("start") or date(2024, 7, 8)).strftime("%d %b %Y")),
                                  ("To", r.asof.strftime("%d %b %Y")), ("Size", "one lot each")],
                      band={"From": "", "To": ""}, band_keep=True)
else:
    ui.render_top_bar(target=uname.upper(), status_label=meta.get("mode", ""), status_tone="accent",
                      meta_items=[("As of", r.asof.strftime("%d %b %Y")),
                                  ("Tonight's orders", f"{len(new_l)} long · {len(new_s)} short · "
                                                       f"{int((book_pos['action'] == 'EXIT').sum()) if len(book_pos) else 0} exit"),
                                  ("Held after the open", f"{int((held['side'] == 'LONG').sum()) if len(held) else 0} long · "
                                                           f"{int((held['side'] == 'SHORT').sum()) if len(held) else 0} short")],
                      band={"Tonight's orders": "Orders", "Held after the open": "Held"}, band_keep=True)
notices = refreshed_notice()
HS = health_state(r.asof) if not RANGE else None
if HS and (HS["signal"] != "green" or HS["returns"] != "green"):
    worst = "red" if "red" in (HS["signal"], HS["returns"]) else "amber"
    # the caution colour for amber as for red, as the Signal and Returns cards paint them (the rail has no stronger
    # kind; the title names which): an amber health in the info colour read as routine news
    notices.append(dict(kind="warning", title=f"Book health · {worst}",
                        body=f"Signal {HS['signal']}: over six months the score's rank correlation with what followed is {HS['ic6']:+.3f}, "
                             f"against {HS['ref_ic']:+.3f} in research. Returns {HS['returns']}: {HS['ret6']:+.1%} over six months. "
                             "No rule changes for it. See Health on the System Data tab."))
if not RANGE and meta.get("asof") and pd.Timestamp(meta["asof"]) > r.asof:
    from vaaydo.nse_calendar import latest_session_note
    notices.append(dict(kind="info", title="Latest published session",
                        body=latest_session_note(r.asof, meta["asof"], today_ist())))
if members is None and asked != "All F&O stocks":
    notices.append(dict(kind="warning", title="Filter not applied",
                        body=f"The list of stocks in {asked} could not be read, so every F&O stock is shown. "
                             "Refresh data tries again."))
nb_date, nb = getattr(r, "ban_next", (None, None))
if nb and not RANGE:
    mine = sorted(set(nb) & set(r.positions["symbol"]))
    notices.append(dict(kind="warning" if mine else "info", title=f"F&O ban on {nb_date:%d %b}",
                        body=f"{', '.join(nb)}: no new position and no roll in these until the ban lifts. "
                             + (f"In VAAYDO's book or orders: {', '.join(mine)}. An entry waits, and so does a roll."
                                if mine else "None of them is in VAAYDO's book or tonight's orders.")))
for n in r.notes:
    notices.append(dict(kind="warning", title="About this run", body=html.escape(n)))
run_error_state()
ui.render_notice_rail(notices)


def traded_as(sym: str, when) -> str:
    """The symbol a past trade actually carried on the exchange, if it has since been renamed."""
    old = getattr(r, "renames", {}).get(sym) if r is not None else None
    if old and when is not None and not pd.isna(when) and pd.Timestamp(when) <= old[1]:
        return f"{sym} (traded as {old[0]})"
    return sym


def fut(c) -> str:
    return f"FUT {pd.Timestamp(c):%d %b %y}".replace(" ", "\u00a0") if c is not None and not pd.isna(c) else "—"


def qty_text(p) -> str:
    """Shares held. One lot at entry; if NSE has since revised the contract's lot, the same
    shares are a different number of today's lots (the position itself does not change)."""
    q, now = int(p["lot"] or 0), int(p.get("lot_now") or 0)
    if not q:
        return "—"
    if now and now != q:
        return f"{q:,} (= {q / now:g} lots of {now:,} now)"
    return f"{q:,} (1 lot)"


def order(p, kind: str) -> str:
    """The broker instruction, in plain words: side, shares, contract, how and when."""
    long_ = p["side"] == "LONG"
    q = int(p["lot"] or 0)
    if kind == "ENTER":
        return f"{'BUY' if long_ else 'SELL'} {q:,} · {fut(p['contract'])}"
    if kind == "EXIT":
        return f"{'SELL' if long_ else 'BUY'} {q:,} · {fut(p['contract'])}"
    return ""


def entry_orders(df: pd.DataFrame):
    df = by_opened(df, r.asof)
    rows = [{"Symbol": p["symbol"], "Order": order(p, "ENTER"), "Signal date": fmt_date(p["signal"]),
             "Last close": px(p["last"]), "Stop after entry": f"{px(p['stop'])} ({pct(p['stop_from_last'])})",
             "Risk to stop": inr(p["risk_to_stop"]), "80% range, 10 sessions": f"{px(p['range_lo'])} – {px(p['range_hi'])}",
             "Industry": p.get("industry", "—"), "Wait": p["why"] or ""} for _, p in df.iterrows()]
    if not any(x["Wait"] for x in rows):
        rows = [{k: v for k, v in x.items() if k != "Wait"} for x in rows]
    ui.render_table_panel(pd.DataFrame(rows), "orders-enter", units="market orders at the next open · one lot each",
                          show_index=False, label_col="Symbol", max_height=420, direction_cols={"Order"},
                          footer="The stop and the risk are worked out from the last close. The stop that counts is set from "
                                 "the price you are filled at.")


def exit_orders(df: pd.DataFrame):
    df = by_opened(df, r.asof)
    rows = [{"Symbol": p["symbol"], "Order": order(p, "EXIT"),
             "P&L": inr(p["pnl"], True), "Return": pct(p["pnl_pct"]), "Reason": p["why"] or "",
             "Opened": f"{px(p['first_px'])} · {fmt_date(p['entry_date'])} · {fut(p['first_contract'])}"} for _, p in df.iterrows()]
    ui.render_table_panel(pd.DataFrame(rows), "orders-exit", units="market orders at the next open · closes the position · P&L before charges",
                          show_index=False, label_col="Symbol", max_height=420, direction_cols={"Order"},
                          sign_color_cols={"P&L", "Return"})


def roll_orders(df: pd.DataFrame):
    rows = []
    for _, p in by_opened(df, r.asof).iterrows():
        long_, q, q2 = p["side"] == "LONG", int(p["lot"] or 0), int(p.get("roll_qty") or 0)
        if str(p["roll_what"]).startswith("roll to"):
            nxt = p["roll_what"].replace("roll to ", "")
            into = f"{q2 or q:,} {nxt}".replace(" ", "\u00a0")            # whole: "23 Feb" was left at a line's end
            o = f"{'SELL' if long_ else 'BUY'} {q:,} {fut(p['contract'])} · {'BUY' if long_ else 'SELL'} {into}"
            note = "" if not q2 or q2 == q else f"new contract's lot is {q2:,} (NSE revised it)"
        else:
            o = f"{'SELL' if long_ else 'BUY'} {q:,} {fut(p['contract'])}: no later contract is listed"
            note = "the stock may be leaving F&O"
        rows.append({"Symbol": p["symbol"], "Side": side_text(p["side"]), "Orders": o, "Last": px(p["last"]), "Note": note})
    ui.render_table_panel(pd.DataFrame(rows), "orders-roll", units="both orders at the close",
                          show_index=False, label_col="Symbol", max_height=420, direction_cols={"Side", "Orders"})


def closed_trades_table(tr: pd.DataFrame, key: str) -> None:
    """Every closed trade, newest exit first: fill, exit and contracts, sessions, legs, return and rupees."""
    t = tr.sort_values("exit", ascending=False)
    # An old name has a column of its own: in the symbol's cell it made that column wider than a phone.
    was = [traded_as(a, b).replace(a, "", 1).strip(" ()").replace("traded as ", "") or "—" for a, b in zip(t["symbol"], t["entry"])]
    old = {"Traded as": was} if any(w != "—" for w in was) else {}
    ui.render_table_panel(pd.DataFrame({
        "Symbol": t["symbol"].tolist(), "Side": [side_text(v) for v in t["side"]],
        "Entry": [f"{px(a)} · {fmt_date(b)} · {fut(c)}" for a, b, c in zip(t["entry_px"], t["entry"], t["entry_contract"])],
        "Exit": [f"{px(a)} · {fmt_date(b)} · {fut(c)}" for a, b, c in zip(t["exit_px"], t["exit"], t["exit_contract"])],
        "Sessions": t["sessions"].tolist(), "Contracts": t["legs"].tolist(), "Return": t["ret"].map(pct).tolist(),
        "P&L, one lot": [inr(v, True) for v in t["pnl_rs"]], "Exit reason": t["why"].tolist(), **old}),
        key, units="from entry to exit, rolls included · after charges", show_index=False, label_col="Symbol",
        max_height=600, sign_color_cols={"Return", "P&L, one lot"}, direction_cols={"Side"})


def closed_trades_csv(tr: pd.DataFrame) -> bytes:
    """The closed trades as plain numbers and ISO dates (no symbols, no thousands separators): spreadsheet-ready."""
    t = tr.sort_values("exit", ascending=False)
    iso = lambda c: pd.to_datetime(t[c]).dt.strftime("%Y-%m-%d")
    return pd.DataFrame({
        "symbol": t["symbol"], "traded_as": [traded_as(a, b) for a, b in zip(t["symbol"], t["entry"])],
        "side": t["side"], "signal_date": iso("signal"), "entry_date": iso("entry"), "entry_price": t["entry_px"].round(2),
        "entry_contract_expiry": iso("entry_contract"), "exit_date": iso("exit"), "exit_price": t["exit_px"].round(2),
        "exit_contract_expiry": iso("exit_contract"), "sessions": t["sessions"], "legs": t["legs"], "quantity": t["qty"],
        "return_pct": (t["ret"] * 100).round(3), "pnl_rupees_one_lot": t["pnl_rs"].round(0), "exit_reason": t["why"],
    }).to_csv(index=False).encode()


def trade_kpis(tr: pd.DataFrame, key: str, span: str = ""):
    win, loss = tr.loc[tr["ret"] > 0, "ret"], tr.loc[tr["ret"] <= 0, "ret"]
    rs = tr["pnl_rs"] if "pnl_rs" in tr else pd.Series(dtype=float)
    ui.render_kpi_strip([
        dict(label="Closed trades", value=f"{len(tr):,}", subtext=span or f"{int((tr['side'] == 'LONG').sum())} long · "
                                                                           f"{int((tr['side'] == 'SHORT').sum())} short"),
        dict(label="P&L, one lot each", value=inr(rs.sum(), True), subtext=f"after charges · {inr(rs.mean(), True).replace(chr(8377), chr(8288) + chr(8377))} a trade",
             color_class=say.tone(rs.sum())),
        dict(label="Won", value=pct((tr["ret"] > 0).mean(), False, 0),
             subtext=f"average win {pct(win.mean(), True, 1)} · average loss {pct(loss.mean(), True, 1)}"),
        dict(label="Average trade", value=pct(tr["ret"].mean(), True, 2), subtext="on the contract's value, after charges"),
        dict(label="Time held", value=say.count(tr["sessions"].median(), "session"),
             subtext=f"half were held longer · {pct(tr['why'].str.startswith('trailing stop').mean(), False, 0)} ended on a stop"),
    ], key=key)


def tickets(df: pd.DataFrame, kind: str):
    """Order tickets. A held position is a chain of contract legs, so a ticket shows what was
    actually traded first (contract, date, exchange price), the contract held now (since its
    last roll, at that roll's price), and the next roll, known in advance from the calendar."""
    if df is None or df.empty:
        return
    rows = []
    for _, p in by_opened(df, r.asof).iterrows():
        enter = kind == "ENTER" or p.get("action") == "ENTER"      # a new signal: not filled until the next open
        if enter:
            opened = f"next open · {fut(p['contract'])}"
            now_in = "—"
        else:
            adj = p.get("first_adj")
            opened = f"{px(p['first_px'])} · {fmt_date(p['entry_date'])} · {fut(p['first_contract'])}"
            if adj is not None and np.isfinite(adj) and adj != 1.0:
                opened += f" (= {px(p['first_px'] * adj)} after NSE's adjustment)"
            now_in = fut(p["contract"]) if p["legs"] == 1 else \
                f"{fut(p['contract'])} · rolled {fmt_date(p['leg_since'])} at {px(p['leg_px'])}"
        roll = "—" if kind == "EXIT" or p.get("roll_on") is None or pd.isna(p.get("roll_on")) else \
            f"{fmt_date(p['roll_on'])} close · {p['roll_what']}"
        # What a trader acts on first (size, price, P&L, stop), then where it came from.
        rows.append({
            "Symbol": p["symbol"], "Side": side_text(p["side"]),
            "Quantity": qty_text(p),
            "Last": px(p["last"]),
            "P&L": "—" if enter else inr(p["pnl"], True),
            "Return": "—" if enter else pct(p["pnl_pct"]),
            "Stop": f"{px(p['stop'])} ({pct(p['stop_from_last'])})",
            "Risk to stop": inr(p["risk_to_stop"]),
            "Opened": opened,
            "Holding now": now_in,
            "Next roll": roll,
            "80% range, 10 sessions": f"{px(p['range_lo'])} – {px(p['range_hi'])}",
            "Signal date": fmt_date(p["signal"]),
            "Industry": p.get("industry", "—"),
        })
    ui.render_table_panel(pd.DataFrame(rows), "book-positions", units="one lot each · P&L before charges",
                          show_index=False, label_col="Symbol", max_height=640, direction_cols={"Side"},
                          sign_color_cols={"P&L", "Return"})


def leg_table(lg: pd.DataFrame, sym: str):
    x = lg[lg["symbol"] == sym]
    if x.empty:
        return
    fills = []
    for a, b, f in zip(x["fill_px"], x["entry_date"], x["adj"]):
        t = f"{px(a)} · {fmt_date(b)}"
        if f is not None and np.isfinite(f) and f != 1.0:
            t += f" (= {px(a * f)} after ×{f:.3g})"
        fills.append(t)
    t = pd.DataFrame({
        "No.": x["leg"], "Contract": [f"{traded_as(sym, d).replace(sym, '').strip(' ()') or sym} {fut(c)}"
                                      for c, d in zip(x["contract"], x["entry_date"])],
        "Filled": fills, "Quantity": x["lot"],
        "Closed": [("open" if e is None or pd.isna(e) else f"{px(a)} · {fmt_date(e)}") for a, e in zip(x["exit_px"], x["exit_date"])],
        "How": x["status"], "P&L": [inr(v, True) for v in x["pnl"]]})
    ui.render_table_panel(t, "book-legs", context=f"{sym} · each contract held · P&L before charges",
                          show_index=False, max_height=260, sign_color_cols={"P&L"},
                          footer="Each row is one futures contract, at the exchange's own price. It closes at its roll (three "
                                 "sessions before expiry, into the next contract at that same close) or at the exit. The "
                                 "position's P&L is the sum of the rows.")


@st.fragment
def position_legs(held: pd.DataFrame, book_legs: pd.DataFrame):
    """Picking a position reruns only this block, so the page stays on the Book tab."""
    order_ = by_opened(held[held["action"] != "ENTER"], r.asof)
    if not len(order_):
        return
    ui.render_section_header("One Position, Contract by Contract", "Every futures contract a position has been held in, with "
                             "its entry, its roll and its P&L.", icon="list")
    pick, _ = st.columns([1, 2])
    sym = pick.selectbox("Position", list(order_["symbol"]), key="book_sym",
                         help="The positions held now, in the order of the table above.",
                         format_func=lambda x: f"{x} · {held.set_index('symbol').loc[x, 'side'].lower()} · "
                                               f"opened {fmt_date(held.set_index('symbol').loc[x, 'entry_date'])}")
    p = held.set_index("symbol").loc[sym]
    ui.render_sub_header(f"{sym} · {p['side'].lower()} · signal {fmt_date(p['signal'])} · {int(p['legs'])} "
                         f"contract{'s' if int(p['legs']) != 1 else ''} · booked at rolls {inr(p['realised'], True)} · "
                         f"on the one held now {inr(p['open_pnl'], True)}")
    leg_table(book_legs, sym)


@st.fragment
def contracts_scanner(cf: pd.DataFrame):
    """Interacting with the scanner reruns only this block, so the page keeps its tab."""
    cf = cf[cf["inst"].astype(str) == "STO"]          # the picker offered NIFTY, which this table never holds
    c1, c2, c3 = st.columns(3)
    scan = c1.selectbox("Scan", ["Most active", "Open interest gainers", "Open interest losers", "Buyers opening",
                                 "Writers opening", "Premium gainers", "Premium losers", "Volume above open interest"],
                        key="scan", help="What to look for, and what the table is ordered by.")
    side = c2.selectbox("Side", ["Both", "Calls", "Puts"], key="scan_side", help="Keeps calls only, puts only, or both.")
    stock = c3.selectbox("Stock", ["All", "In VAAYDO's book or orders"] + sorted(cf["symbol"].unique()), key="scan_sym",
                         help="One stock, every stock, or only those VAAYDO holds or has an order in.")
    x = cf[cf["inst"].astype(str) == "STO"].copy()
    if side != "Both":
        x = x[x["otype"] == ("CE" if side == "Calls" else "PE")]
    if stock == "In VAAYDO's book or orders":
        x = x[x["symbol"].isin(set(book_pos["symbol"]))]
    elif stock != "All":
        x = x[x["symbol"] == stock]
    lot = x["lot"].where(x["lot"] > 0, 1)
    x["value"] = x["contracts"] * lot * x["close"]
    x["oi_lots"] = x["oi"] / lot
    x["oi_pct"] = x["oi_chg"] / x["oi_start"].where(x["oi_start"] > 0)
    x = x[x["contracts"] > 0]
    sorts = {"Most active": ("value", False, None), "Open interest gainers": ("oi_chg_lots", False, x["oi_chg_lots"] > 0),
             "Open interest losers": ("oi_chg_lots", True, x["oi_chg_lots"] < 0),
             "Buyers opening": ("oi_chg_lots", False, x["flow"] == "buyers opening"),
             "Writers opening": ("oi_chg_lots", False, x["flow"] == "writers opening"),
             "Premium gainers": ("premium_chg", False, x["premium_chg"] > 0),
             "Premium losers": ("premium_chg", True, x["premium_chg"] < 0),
             "Volume above open interest": ("contracts", False, x["unusual"])}
    col, asc, mask = sorts[scan]
    if mask is not None:
        x = x[mask]
    found = len(x)
    if not found:
        ui.render_empty_state("No contract fits", "Nothing traded that day matches this scan. Try another scan, side or stock.",
                              eyebrow="Contracts")
        return
    x = x.sort_values(col, ascending=asc).head(100)
    ui.render_table_panel(pd.DataFrame({
        "Contract": [f"{s} {pd.Timestamp(e):%d\u00a0%b\u00a0%y} {k:g}\u00a0{o}" for s, e, k, o in zip(x["symbol"], x["expiry"], x["strike"], x["otype"])],
        "Premium": x["close"].round(2), "Change": [pct(v) for v in x["premium_chg"]],
        "Lots": x["contracts"], "Premium traded": [inr(v) for v in x["value"]],
        "OI lots": x["oi_lots"].round(0).astype("Int64"), "OI change": [f"{v:+,.0f}" if v == v else "—" for v in x["oi_chg_lots"].astype(float)],
        "OI change %": [pct(v) for v in x["oi_pct"]], "Who": x["flow"].replace("", "unclear")}),
        "contracts-scan", context=f"{r.asof:%d %b %Y} · {scan} · {'calls and puts' if side == 'Both' else side.lower()} · "
        + (say.count(found, "contract") if found <= 100 else f"first 100 of {found:,} contracts"),
        show_index=False, label_col="Contract", max_height=560, sign_color_cols={"Change"}, footer=say.glossary({
            "Who": "Read from the premium and the open interest (OI) together. Premium up and OI up: buyers opening. Premium down "
                   "and OI up: writers opening. Premium up and OI down: writers closing. Premium down and OI down: buyers closing.",
            "Unclear": "The premium moved by 0.5% or less, OI did not change, or the contract did not trade the session before.",
            "Premium traded": "Lots traded × lot size × the closing premium.",
            "Volume above OI": "More lots traded than were open at the start of the day, in contracts with at least 50 lots open."}))


#: What each word on the stock pages means, in one place: the Definitions table prints them all, and a table's foot
#: takes the ones it uses.
DEFS = {
    "Score rank": "where the stock stands among all F&O stocks on its average option positioning over the last 10 sessions. 100% leans "
                  "hardest to puts, 0% hardest to calls",
    "This session's rank": "the same for one session alone. A dash means that an option price it needs was missing",
    "What the score reads": "six things in each stock's options: put against call volume, put against call open interest, put skew, call skew, "
                            "call against put volatility, and whether the day's new open interest went to puts or calls",
    "▲ NEW, ▼ NEW": "the score rank went above 95% (long) or to 5% or below (short) at this close; enter at the next open",
    "LONG, SHORT": "held, while the score rank stays above 85% (long) or at 15% or below (short): the band",
    "EXIT": "leaves at the next open, because the score left the band or the stop was hit",
    "STOPPED": "stopped out, and kept out until the score leaves the band",
    "READY": "within ten points of the entry line, and moved toward it over five sessions",
    "Stop": "1.5 times the distance that Pragyam expects the price to touch once in five times over 10 sessions, trailed from the best close. "
            "Checked on the close, filled at the next open",
    "Stop with no Pragyam level": "the stock's last level within 5 sessions, or else the middle distance of all stocks that day",
    "Risk to stop": "rupees lost from the last close if the position closes at its stop price; a gap can lose more",
    "80% range, 10 sessions": "where Pragyam expects the close 10 sessions later, right about four times in five",
    "Quantity": "shares held: one lot at entry. A roll takes the new contract's lot, and a split, bonus or rights issue rescales it. If NSE "
                "changes the lot of a running contract, the shares stay the same",
    "Build-up": "price and open interest together. Both up: long build-up. Price down and open interest up: short build-up. Price up and open "
                "interest down: short covering. Both down: long unwinding",
    "Put/call volume, put/call OI": "puts traded, or open, for each call",
    "Put skew": "the volatility priced into puts about 5% below the price, less that at the price: how dear protection is, in volatility points",
    "Call skew": "the same for calls about 5% above the price",
    "IV": "implied volatility: the yearly swing that at-the-money options price in",
    "Event priced": "the nearest expiry's IV is over 1.08 times the next one's: options expect something soon, often results",
    "Put wall, call wall": "the strike at or below the price with the most open puts, and the strike at or above it with the most open calls",
    "Delivery": "the share of the day's traded shares that changed hands for good",
    "Volatility state": "calm, normal or stressed: the third of its own last 500 sessions that Pragyam's risk forecast falls in",
    "Contract": "the nearest expiry with more than 3 sessions left on the day of entry, by NSE's own calendar; rolled at the close 3 "
                "sessions before expiry",
    "Corporate actions": "handled as NSE handles an open future. A split, bonus or rights issue rescales the entry, stop and quantity. A special "
                         "dividend is taken off the entry and the stop, so its drop is not a loss. In a demerger or merger NSE closes every "
                         "contract the evening before: the position closes there, and returns in the new contract if its signal holds",
    "Renamed stocks": "a stock that changed its symbol stays one position and one signal; older contracts show the name they traded under",
    "F&O ban": "no new position and no roll while NSE has the stock in its ban. A held contract rolls on the first session after it, or settles "
               "at expiry if the ban lasts that long",
    "Leaving F&O": "if NSE lists no later contract when a roll is due, the position closes at that close",
    "Source": "NSE's end-of-day F&O and equity files",
    "Before you trade": "this supports a decision and is not investment advice. Futures can lose more than the margin paid",
}
SCREEN_TERMS = ("Score rank", "This session's rank", "Put skew", "IV", "Event priced", "Put wall, call wall", "Volatility state")
SHARPE_NOTE = ("The Sharpe ratio is the average return divided by how much it swings, both for a year. Below zero is a loss. The return is "
               "on the value of the contracts held, not on the margin.")


# ── Single Date ─────────────────────────────────────────────────────────────
if meta.get("mode") == "Single Date":
    exits = book_pos[book_pos["action"] == "EXIT"] if len(book_pos) else book_pos
    enters = book_pos[book_pos["action"] == "ENTER"] if len(book_pos) else book_pos
    ready = scr[scr["state"].isin(["READY ▲", "READY ▼"])]
    # A tab that holds a list carries its count, as in Sanket: tonight's orders, the book
    # after the next open, the names near an entry.
    tabs = st.tabs([f"Signals · {len(enters) + len(exits)}", f"Book · {len(held)}", f"Watchlist · {len(ready)}",
                    "Flow", "Contracts", "Screen", "System Data"])

    with tabs[0]:
        longs = held[held["side"] == "LONG"] if len(held) else held
        shorts = held[held["side"] == "SHORT"] if len(held) else held
        hold = held[held["action"] == "HOLD"] if len(held) else held
        n_el = int((enters["side"] == "LONG").sum()) if len(enters) else 0
        n_es = int((enters["side"] == "SHORT").sum()) if len(enters) else 0
        due = held[held["roll_on"].notna()] if len(held) and "roll_on" in held else held.iloc[0:0]
        nxt_roll = due["roll_on"].min() if len(due) else None
        due = due[due["roll_on"] == nxt_roll] if len(due) else due
        ui.render_section_header(
            f"Tonight's Orders · {r.asof:%d %b %Y}",
            f"{len(enters)} to enter and {len(exits)} to exit at the next open, one lot each. "
            f"{say.count(len(hold), 'position')} {'stays' if len(hold) == 1 else 'stay'} as {'it is' if len(hold) == 1 else 'they are'}"
            + (f"; the next roll is at the {fmt_date(nxt_roll)} close" if len(due) else "") + ".",
            icon="zap", accent="amber")
        ui.render_set_board([
            dict(key="▲", title="Long", tone="success side", line="The options crowd leans hardest to puts",
                 rate="", sides=[("▲", n_el, "to buy at the open", "long"), ("●", len(longs), "long after the open", "neutral")],
                 watch=("Near entry ▲ (watchlist)", str(int((ready['state'] == 'READY ▲').sum()))), edges=[]),
            dict(key="▼", title="Short", tone="danger side", line="The options crowd leans hardest to calls",
                 rate="", sides=[("▼", n_es, "to sell at the open", "short"), ("●", len(shorts), "short after the open", "neutral")],
                 watch=("Near entry ▼ (watchlist)", str(int((ready['state'] == 'READY ▼').sum()))), edges=[]),
            dict(key="×", title="Exits", tone="neutral side", line="Close at the next open",
                 rate="", sides=[("×", int((exits['why'].str.contains('stop')).sum()) if len(exits) else 0, "stops hit", "short"),
                                 ("○", int((~exits['why'].str.contains('stop')).sum()) if len(exits) else 0, "signal faded", "neutral")],
                 watch=("Stopped out, not yet free to return", str(int((scr['state'] == 'STOPPED').sum()))), edges=[]),
        ])
        ui.render_section_header("Enter at the Next Open", "New signals. The stop is checked on each close, from the day of entry.",
                                 icon="target")
        if len(enters):
            entry_orders(enters)
        else:
            ui.render_empty_state("No new signals", "No new position starts at the next open.", eyebrow="Signals")
        ui.render_section_header("Exit at the Next Open", "Close these positions at the next session's open.", icon="arrow-down")
        if len(exits):
            exit_orders(exits)
        else:
            ui.render_empty_state("No exits", "No position closes at the next open.", eyebrow="Exits")
        if len(due):
            ui.render_section_header(f"Next Roll, at the {fmt_date(nxt_roll)} Close",
                                     f"{say.count(len(due), 'position')} to move from the expiring contract to the next one, three "
                                     "sessions before expiry, if still held then.", icon="move-horizontal")
            roll_orders(due)

    with tabs[1]:
        gl = held.loc[held["side"] == "LONG", "notional"].sum() if len(held) else 0
        gs = held.loc[held["side"] == "SHORT", "notional"].sum() if len(held) else 0
        ui.render_section_header("The Book", "What VAAYDO holds after the next open: the positions kept and the new entries, one lot each.",
                                 icon="briefcase")
        ui.render_kpi_strip([
            dict(label="Positions", value=str(len(held)), subtext=f"{int((held['side'] == 'LONG').sum()) if len(held) else 0} long · "
                                                                   f"{int((held['side'] == 'SHORT').sum()) if len(held) else 0} short"),
            dict(label="Gross exposure", value=inr(gl + gs), subtext=f"long plus short · long less short {inr(gl - gs, True)}"),
            dict(label="P&L of open positions", value=inr(held["pnl"].sum() if len(held) else 0, True),
                 subtext="since entry, rolls included, before charges",
                 color_class=say.tone(held["pnl"].sum() if len(held) else 0)),
            dict(label="Risk to stops", value=inr(held["risk_to_stop"].sum() if len(held) else 0),
                 subtext="the loss from the last close to every stop price"),
            dict(label="Margin (rough)", value=inr((gl + gs) * 0.2), subtext="20% of the gross exposure; your broker's figure will differ"),
        ], key="book-kpis")
        ui.render_section_header("Positions After the Next Open", "Newest first: the new entries, then each position by "
                                 "the day it was opened.", icon="layers")
        if len(held):
            tickets(held, "HOLD")
            position_legs(held, book_legs)
            ui.render_section_header("By Industry", "The rupee value of the contracts held in each industry, long against short.",
                                 icon="grid")
            ind = held.groupby(["industry", "side"])["notional"].sum().unstack(fill_value=0)
            for c in ("LONG", "SHORT"):
                if c not in ind:
                    ind[c] = 0.0
            ind["Net"] = ind["LONG"] - ind["SHORT"]
            ind = ind.reindex(ind["Net"].abs().sort_values(ascending=False).index)
            ui.render_table_panel(pd.DataFrame({"Industry": ind.index, "Long": [inr(v) if v else "—" for v in ind["LONG"]],
                                                "Short": [inr(v) if v else "—" for v in ind["SHORT"]],
                                                "Long − short": [inr(v, True) for v in ind["Net"]]}),
                                  "book-industry", units="contract value · largest difference first", show_index=False, label_col="Industry",
                                  max_height=360, sign_color_cols={"Long − short"})
        else:
            ui.render_empty_state("No positions", "The book is empty after the next open.", eyebrow="Book")

    with tabs[2]:
        ui.render_section_header("Watchlist", "Not a trade yet. A long enters when its score rank goes above 95%, a short when "
                                 "it falls to 5% or below. These are within ten points of that line and moved toward it over "
                                 "the last five sessions.", icon="eye", accent="violet")
        w = ready.copy()
        if len(w):
            w["dist"] = w["to_entry"].abs()
            w = w.sort_values("dist")
            ui.render_table_panel(pd.DataFrame({
                "Symbol": w["symbol"], "Would be": [side_text("LONG" if x == "READY ▲" else "SHORT") for x in w["state"]],
                "Score rank": [rank(v) for v in w["score"]], "Gap to entry": [rank_pts(v, False) for v in w["dist"]],
                "Rank change, 5 sessions": [rank_pts(v) for v in w["score_chg5"]],
                "Put/call volume": w["pcr_vol"].round(2), "Put skew": [volpts(v) for v in w["skew"]],
                "IV": [pct(v, False, 0) for v in w["atm_iv"]], "Futures, 5 sessions": w["build5"].fillna("—"),
                "Industry": w["industry"]}), "watch-near", units="near an entry · nearest first",
                show_index=False, label_col="Symbol", direction_cols={"Would be"}, footer=say.glossary(
                    {k: DEFS[k] for k in ("Score rank", "Put skew", "IV")}))
        else:
            ui.render_empty_state("Nobody close", "No stock is within ten points of an entry line and moving toward it.", eyebrow="Watchlist")
        st_ = scr[scr["state"] == "STOPPED"]
        st_ = st_.assign(_d=pd.to_datetime(st_["stopped_on"])).sort_values(["_d", "symbol"], ascending=[False, True])
        if len(st_):
            ui.render_section_header("Stopped Out, Not Yet Free to Return", "After a stop the stock stays out until its signal has "
                                     "faded: a score rank of 85% or below for a long, above 15% for a short. A later signal is "
                                     "then a new trade.", icon="alert-triangle")
            ui.render_table_panel(pd.DataFrame({
                "Symbol": st_["symbol"], "Was": [side_text(v) for v in st_["stopped_side"]],
                "Stopped on": st_["stopped_on"].map(fmt_date), "Score rank now": [rank(v) for v in st_["score"]],
                "Free when the rank is": ["85% or below" if sd == "LONG" else ("above 15%" if sd == "SHORT" else "—")
                                               for sd in st_["stopped_side"]],
                "Industry": st_["industry"]}), "watch-stopped", units="stopped out · most recent first", show_index=False,
                label_col="Symbol", direction_cols={"Was"})

    with tabs[3]:
        fl = scr.dropna(subset=["fut_ret1"])
        up, dn = int((fl["fut_ret1"] > 0.005).sum()), int((fl["fut_ret1"] < -0.005).sum())
        ui.render_section_header("Flow", "What the stock futures and options did. None of it is a signal: each was tested, and "
                                 "none improved the trades.", icon="activity")
        ui.render_kpi_strip([
            dict(label="Stock futures today", value=f"{up} ▲ · {dn} ▼", subtext=f"rose or fell by over 0.5% · {len(fl) - up - dn} of {len(fl)} moved less"),
            dict(label="Long build-\u2060up today", value=str(int((fl['build1'] == 'Long build-up').sum())), subtext="price up over 0.5%, OI up over 2%",
                 color_class="success"),
            dict(label="Short build-\u2060up today", value=str(int((fl['build1'] == 'Short build-up').sum())), subtext="price down over 0.5%, OI up over 2%",
                 color_class="danger"),
            dict(label="Short covering / long unwinding today", value=f"{int((fl['build1'] == 'Short covering').sum())} / "
                                                                      f"{int((fl['build1'] == 'Long unwinding').sum())}",
                 subtext="price up, OI down / price down, OI down · same limits"),
        ], key="flow-kpis")
        ui.render_section_header("Sectors", "Each industry's middle stock: its futures move and its score rank (above 50%, "
                                 "the options crowd leans to puts). Then how many of its stocks built up "
                                 "over five sessions, and how many VAAYDO holds.", icon="grid")
        g = fl.groupby("industry")
        sect = pd.DataFrame({
            "Stocks": g.size(), "Move today": g["fut_ret1"].median().map(pct),
            "Move, 5 sessions": g["fut_ret5"].median().map(pct),
            "Long build-up": g["build5"].apply(lambda s: int((s == "Long build-up").sum())),
            "Short build-up": g["build5"].apply(lambda s: int((s == "Short build-up").sum())),
            "Score rank": g["score"].median().map(rank),
            "Held ▲ / ▼": g["state"].apply(lambda s: f"{int(s.isin(['LONG', '▲ NEW']).sum())} / {int(s.isin(['SHORT', '▼ NEW']).sum())}"),
        }).sort_values("Stocks", ascending=False).reset_index().rename(columns={"industry": "Industry"})
        ui.render_table_panel(sect, "flow-sectors", units="stock futures by industry", show_index=False,
                              label_col="Industry", max_height=420,
                              sign_color_cols={"Move today", "Move, 5 sessions"})
        ui.render_section_header("Futures Build-Up, Five Sessions", "Who has been opening and who closing: stock futures by "
                                 "how price and open interest (OI) moved over five sessions.", icon="activity")
        order_b = ["Long build-up", "Short covering", "Neutral", "Long unwinding", "Short build-up"]
        bc = fl["build5"].value_counts().reindex(order_b).fillna(0)
        colors = {"Long build-up": "emerald", "Short covering": "cyan", "Neutral": "slate", "Long unwinding": "amber", "Short build-up": "rose"}
        fig = go.Figure(go.Bar(x=bc.values, y=bc.index, orientation="h", marker_color=[chart_color(colors[k]) for k in bc.index],
                               hovertemplate="%{y}: %{x:.0f} stock futures<extra></extra>"))
        fig.update_layout(**chart_layout(height=260, show_legend=False))
        style_axes(fig)
        fig.update_yaxes(autorange="reversed")          # read top to bottom in the order listed
        ui.render_chart_panel(fig, "flow-build", units="number of stock futures", footer=say.glossary({
            "Long build-up": "Price up and OI up: buyers are opening.",
            "Short covering": "Price up and OI down: sellers are closing.",
            "Long unwinding": "Price down and OI down: buyers are closing.",
            "Short build-up": "Price down and OI up: sellers are opening.",
            "Neutral": "The price moved by 1.5% or less, or OI by 4% or less, over the five sessions."}))
        ui.render_section_header("Option Flow", "The day's stock options against the session before. Stocks VAAYDO holds or has "
                                 "an order in come first, then the 25 where call and put volume changed most differently.", icon="activity")
        of = scr.dropna(subset=["buyer_tilt"]).copy()
        mine = of["state"].isin(["LONG", "SHORT", "▲ NEW", "▼ NEW", "EXIT"])
        of = pd.concat([of[mine], of[~mine].reindex(of[~mine]["surge_tilt"].abs().sort_values(ascending=False).index).head(25)])
        ui.render_table_panel(pd.DataFrame({
            "Symbol": of["symbol"], "In VAAYDO": of["state"].replace({"—": ""}),
            "Buyers: calls − puts": [pct(v, True, 2) for v in of["buyer_tilt"]],
            "Writers: puts − calls": [pct(v, True, 2) for v in of["writer_tilt"]],
            "Unusual volume: calls − puts": [pct(v, True, 0) for v in of["unusual_tilt"]],
            "Call against put surge": [f"{np.exp(v):.2f}×" if np.isfinite(v) else "—" for v in of["surge_tilt"]]}),
            "flow-options", units="stock options against the session before", show_index=False, label_col="Symbol", max_height=520,
            direction_cols={"In VAAYDO"}, footer=say.glossary({
                "Buyers": "OI that option buyers opened in calls less puts, as a share of all the stock's option OI. Above zero, buyers "
                          "lean to a rise.",
                "Writers": "OI that option writers opened in puts less calls, on the same scale. Above zero, writers lean to a rise.",
                "Unusual volume": "Volume in contracts that traded more lots than were open at the start of the day, calls less puts, as a "
                                  "share of the stock's option volume.",
                "Surge": "How many times its last session's volume the calls traded, divided by the same for puts. Above 1×, calls picked "
                         "up more."}))

    with tabs[4]:
        ui.render_section_header("Option Contracts", "Every stock option that traded, against the session before: who is opening, "
                                 "who is closing, and where the money went.",
                                 icon="list")
        cf = uni_filter(r.contracts, members)
        if cf is None or cf.empty:
            ui.render_empty_state("No contracts to show", "NSE's option files for this session and the one before are both needed, and one could not be read.", eyebrow="Contracts")
        else:
            contracts_scanner(cf)

    with tabs[5]:
        ui.render_section_header("Every Stock", "Every reading for every stock, ordered by its state and then by its score. The score rank "
                                 "is what trades; the rest is context.", icon="grid")
        ui.render_table_panel(pd.DataFrame({
            "Symbol": scr["symbol"], "State": scr["state"], "Score rank": [rank(v) for v in scr["score"]],
            "This session's rank": [rank(v) for v in scr["opi_today"]], "Put/call volume": scr["pcr_vol"].round(2),
            "Put/call OI": scr["pcr_oi"].round(2), "Put skew": [volpts(v) for v in scr["skew"]],
            "Call skew": [volpts(v) for v in scr["cskew"]], "IV": [pct(v, False, 0) for v in scr["atm_iv"]],
            "Event priced": ["yes" if e else "" for e in scr["event"]], "Futures, 1 session": scr["build1"].fillna("—"),
            "Futures, 5 sessions": scr["build5"].fillna("—"), "Put wall": scr["wall_put"].map(say.strike), "Call wall": scr["wall_call"].map(say.strike),
            "Delivery": [f"{v:.0f}%" if np.isfinite(v) else "—" for v in scr["deliv_pct"]],
            "Volatility state": scr["risk_regime"].fillna("—"), "Industry": scr["industry"]}),
            "screen-all", units=say.count(len(scr), "stock"), show_index=False, label_col="Symbol", max_height=640,
            direction_cols={"State"}, footer=say.glossary({k: DEFS[k] for k in SCREEN_TERMS}))

    with tabs[6]:
        sr = lambda x: x.mean() / x.std() * np.sqrt(252)
        if HS:
            from vaaydo import health as HM
            ui.render_section_header("Health", "Is the signal still doing what the research says? Two checks every evening, and "
                                     "neither changes a rule: whether the score still ranks stocks in the right order, and "
                                     "whether the last six months' return is a normal one for this book.", icon="activity")
            tone_s, word_s = HEALTH_TONE[HS["signal"]]
            tone_r, word_r = HEALTH_TONE[HS["returns"]]
            ui.render_kpi_strip([
                dict(label="Signal", value=word_s, color_class=tone_s,
                     subtext={"green": "ranking stocks as strongly as in research",
                              "amber": "weaker than in research, still positive",
                              "red": "no ranking skill in six months or in twelve"}[HS["signal"]]
                     + (f" · the latest reading is {HS['signal_raw']}, shown once it holds for 5 sessions"
                        if HS.get("signal_raw", HS["signal"]) != HS["signal"] else "")),
                dict(label="Rank correlation, 6 months", value=f"{HS['ic6']:+.3f}",
                     subtext=f"in research {HS['ref_ic']:+.3f} · give or take {1.645 * HS['se6']:.3f} · 12 months {HS['ic12']:+.3f}"),
                dict(label="Returns", value=word_r, color_class=tone_r,
                     subtext={"green": "a normal stretch for this book",
                              "amber": "in the weakest tenth of six-month stretches since 2019",
                              "red": "worse than any earlier six months since 2019"}[HS["returns"]]
                     + (f" · the latest reading is {HS['returns_raw']}, shown once it holds for 5 sessions"
                        if HS.get("returns_raw", HS["returns"]) != HS["returns"] else "")),
                dict(label="Return, last 6 months", value=pct(HS["ret6"]),
                     subtext=f"better than {HS['ret6_pctl']:.0%} of earlier six-month stretches · worst {pct(HS['ret6_worst'])}"),
            ], max_cols=4, key="health-kpis")
            ic = pd.read_parquet(HM.HEALTH)["score"].dropna()
            ic = ic[ic.index <= HS["asof_ic"]]          # a past-dated run draws only what was known that evening
            m = ic.rolling(HM.WINDOW, min_periods=60).mean()
            se = ic.rolling(HM.WINDOW, min_periods=60).apply(lambda x: HM._nw_se(np.asarray(x)), raw=True)
            # the hover carries the figures as the tables print them (3 decimals, a true minus, the band as a range):
            # Plotly's own read "−737.1125μ" and "−0.03971636" with an American date
            sg = lambda v: ("—" if not np.isfinite(v) else "0.000" if round(v, 3) == 0    # a zero carries no sign
                            else f"{v:+.3f}".replace("-", "−"))
            lo, hi = m - 1.645 * se, m + 1.645 * se
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=m.index, y=hi, mode="lines", line_width=0, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=m.index, y=lo, mode="lines", line_width=0, fill="tonexty", hoverinfo="skip",
                                     fillcolor="rgba(120,130,150,0.18)", name="90% range"))
            fig.add_trace(go.Scatter(x=m.index, y=m, mode="lines", name="Rank correlation, 6 months",
                                     customdata=[f"{sg(a)}  (90%: {sg(b)} to {sg(c)})" for a, b, c in zip(m, lo, hi)],
                                     hovertemplate="Rank correlation: %{customdata}<extra></extra>"))
            # the research level as the desk draws a reference (dotted, quiet); zero is the axis's own zero line
            # (named in the legend: on the plot the name ran through the line)
            fig.add_trace(go.Scatter(x=[m.index[0], m.index[-1]], y=[HS["ref_ic"]] * 2, mode="lines", name="Research level",
                                     line=dict(dash="dot", width=1, color=chart_color("slate")), hoverinfo="skip"))
            fig.update_layout(**chart_layout(height=280))
            style_axes(fig)
            fig.update_xaxes(hoverformat="%d %b %Y", tickformatstops=[dict(dtickrange=["M1", "M12"], value="%b\n%Y")])      # the year under its month: beside it, a phone tilted them
            ui.render_chart_panel(fig, "health-ic", context=f"All F&O stocks · {m.index[0]:%b %Y} – {m.index[-1]:%d %b %Y} · average over six months",
                                  footer=say.glossary({
                "Rank correlation": "How well the score's order of the stocks matched the order of their futures returns over the next 10 sessions, "
                                    "the market's own move taken out. 1 is a perfect match and 0 is none.",
                "Research level": f"The average from {pd.Timestamp(HM.REF[0]):%B %Y} to {pd.Timestamp(HM.REF[1]):%B %Y}, the sessions the score was built on.",
                "Measured to": f"{HS['asof_ic']:%d %b %Y}: a session is graded once the 10 after it are known. Returns run to "
                               f"{HS['asof_ret']:%d %b %Y}."}))
            rd = HS["readings"]
            ui.render_table_panel(pd.DataFrame({
                "Reading": rd["label"], "6 months": rd["ic6"].map(lambda v: f"{v:+.3f}"),
                "t-statistic": rd["t6"].map(lambda v: f"{v:+.1f}" if np.isfinite(v) else "—"),
                "Research": rd["ic_ref"].map(lambda v: f"{v:+.3f}"),
                "Direction": ["as in research" if v else "reversed" for v in rd["same_sign"]]}),
                "health-readings", context="All F&O stocks · rank correlation of the score and each of its six readings", show_index=False,
                label_col="Reading", footer="Each reading is turned the way the score uses it, so above zero means that it helped. The t-statistic "
                                            "is the six-month average divided by its own error: beyond 2 is unlikely to be chance.")
        ui.render_section_header(f"Track Record, 2019 – {T.index.max():%d %b %Y}", "The same rules played over NSE's own futures prices since 2019, "
                                 "after charges and slippage. A test on past prices, not money made. It always covers every F&O stock.", icon="trending-up")
        fig = go.Figure()
        for col, nm in TRACK_BOOKS:
            fig.add_trace(go.Scatter(x=T.index, y=(1 + T[col]).cumprod(), mode="lines", name=nm, line_color=chart_color(TRACK_HUE[col])))
        fig.add_vrect(x0="2023-01-01", x1="2024-06-30", fillcolor=chart_color("amber"), opacity=0.08, line_width=0)     # the text above says what is shaded
        fig.update_layout(**chart_layout(height=340))
        style_axes(fig)
        ui.render_chart_panel(fig, "track", context=f"All F&O stocks · 2019 – {T.index.max():%d %b %Y} · growth of ₹1 of gross exposure", footer=say.glossary({
            "One lot each": "One lot of every position, as VAAYDO trades it. Lots differ in rupee size, so longs and shorts do not balance exactly.",
            "Equal rupees": "The same signals with the same rupees in each, for comparison.",
            "Shaded": "January 2023 to June 2024, the check period: the rules were settled before it was looked at. One lot of every "
                      f"position returned {pct((1 + T.loc['2023-01-01':'2024-06-30', 'one_lot']).prod() - 1)} over it."}))
        summ = []
        for col, nm in TRACK_BOOKS:
            x = T[col]
            eq = (1 + x).cumprod()
            yrs = (1 + x).groupby(x.index.year).prod() - 1
            summ.append({"Book": TRACK_SHORT[col], "Sharpe ratio": round(sr(x), 2), "Return a year": pct(x.mean() * 252), "Volatility": pct(x.std() * np.sqrt(252), False),
                         "Worst drawdown": pct((eq / eq.cummax() - 1).min()), "Losing years": f"{int((yrs < 0).sum())} of {len(yrs)}"})
        ui.render_table_panel(pd.DataFrame(summ), "track-summary", context=f"All F&O stocks · 2019 – {T.index.max():%d %b %Y} · after costs",
                              show_index=False, label_col="Book", footer=SHARPE_NOTE)
        ui.render_section_header("Every Closed Trade Since July 2024",
                                 "One lot each, by the same rules as tonight's orders, "
                                 "after charges and slippage. Open positions are on the Book tab.", icon="list")
        tr = uni_filter(r.trades, members)
        if len(tr):
            trade_kpis(tr, "trades-kpis")
            closed_trades_table(tr, "sd-trades")
        else:
            ui.render_empty_state("No closed trades yet", "Trades appear here once a position exits.", eyebrow="Closed trades")
        ui.render_section_header("Exports", "The screen, the positions, every contract held and every closed trade, as of this run.",
                                 icon="download")
        with ui.panel("sd-exports", context=f"Exports · as of {r.asof:%d %b %Y} · CSV"):
            foot = ui.panel_foot("sd-exports", "Each file has every row for the stocks on screen, and more columns than the tables.")
        foot.download_button("Screen (CSV)", scr.to_csv(index=False).encode(), f"vaaydo_screen_{r.asof:%Y%m%d}.csv",
                             on_click=_exported("screen as CSV"))
        foot.download_button("Positions (CSV)", book_pos.to_csv(index=False).encode(), f"vaaydo_positions_{r.asof:%Y%m%d}.csv",
                             on_click=_exported("positions as CSV"))
        foot.download_button("Contracts held (CSV)", book_legs.to_csv(index=False).encode(), f"vaaydo_legs_{r.asof:%Y%m%d}.csv",
                             on_click=_exported("legs as CSV"))
        foot.download_button("Closed trades (CSV)", closed_trades_csv(tr) if len(tr) else b"", f"vaaydo_closed_trades_{r.asof:%Y%m%d}.csv",
                             disabled=not len(tr), on_click=_exported("closed trades as CSV"))
        ui.render_section_header("Definitions", icon="info")
        ui.render_kv_table(DEFS, header_left="Term", header_right="Meaning")

# ── Historical Range ────────────────────────────────────────────────────────
else:
    s0, s1 = pd.Timestamp(meta.get("start") or date(2024, 7, 8)), r.asof
    RANGE_EMPTY = ("The first date is after the last one. Swap them in the rail." if s0 > s1 else "Pick an earlier first date.")
    tr = uni_filter(r.trades, members)
    # trades REALISED in the range (by exit date): grouping by signal date would leave the newest
    # months with only the trades that already closed, mostly quick stop-outs
    tr = tr[(pd.to_datetime(tr["exit"]) >= s0) & (pd.to_datetime(tr["exit"]) <= s1)] if len(tr) else tr
    still = book_pos[book_pos["action"] == "HOLD"] if len(book_pos) else book_pos
    tabs = st.tabs([f"Trades · {len(tr)}", "By Month", "Track Record"])
    with tabs[0]:
        ui.render_section_header(f"Trades Closed {s0:%d %b %Y} – {s1:%d %b %Y}",
                                 f"By exit date. Still open at the {s1:%d %b %Y} close and not counted: "
                                 f"{say.count(len(still), 'position')}, {inr(still['pnl'].sum() if len(still) else 0, True)} so far.", icon="list")
        if tr is None or tr.empty:
            ui.render_empty_state("No trades closed in the range", RANGE_EMPTY, eyebrow="Closed trades")
        else:
            trade_kpis(tr, "hr-kpis", span=f"closed {s0:%d %b %y} – {s1:%d %b %y}")
            closed_trades_table(tr, "hr-trades")
    with tabs[1]:
        ui.render_section_header("P&L Realised Each Month", "The whole profit or loss of each trade, counted in the month it closed: one lot each, after charges.",
                                 icon="bar-chart")
        if tr is not None and len(tr):
            m = tr.assign(month=pd.to_datetime(tr["exit"]).dt.to_period("M").astype(str)).groupby("month")
            mm = pd.DataFrame({"Trades closed": m.size(), "Won": m["ret"].apply(lambda x: (x > 0).mean()),
                               "P&L, one lot each": m["pnl_rs"].sum(), "Average trade": m["ret"].mean()}).reset_index()
            fig = go.Figure(go.Bar(x=mm["month"], y=mm["P&L, one lot each"] / 1e5,
                                   marker_color=[chart_color("emerald") if v >= 0 else chart_color("rose") for v in mm["P&L, one lot each"]],
                                   hovertemplate="%{x}: ₹%{y:.2f} L<extra></extra>"))
            fig.update_layout(**chart_layout(height=300, show_legend=False))
            style_axes(fig)
            ui.render_chart_panel(fig, "hr-month", units="₹ lakh")
            ui.render_table_panel(pd.DataFrame({"Month": mm["month"], "Trades closed": mm["Trades closed"],
                                                "Won": mm["Won"].map(lambda v: pct(v, False, 0)),
                                                "P&L, one lot each": mm["P&L, one lot each"].map(lambda v: inr(v, True)),
                                                "Average trade": mm["Average trade"].map(lambda v: pct(v, True, 2))}),
                                  "hr-month-table", units="by exit month", show_index=False, label_col="Month",
                                  sign_color_cols={"P&L, one lot each", "Average trade"})
        else:
            ui.render_empty_state("No trades closed in the range", RANGE_EMPTY, eyebrow="By month")
    with tabs[2]:
        ui.render_section_header("The Book Over the Range", "The same rules played over NSE's own futures prices, after "
                                 "charges and slippage. It always covers every F&O stock.", icon="trending-up")
        x = T[(T.index >= s0) & (T.index <= s1)]
        span = f"All F&O stocks · {x.index.min():%d %b %Y} – {x.index.max():%d %b %Y}" if len(x) else "All F&O stocks"
        fig = go.Figure()
        for col, nm in TRACK_BOOKS:
            fig.add_trace(go.Scatter(x=x.index, y=(1 + x[col]).cumprod(), mode="lines", name=nm, line_color=chart_color(TRACK_HUE[col])))
        fig.update_layout(**chart_layout(height=340))
        style_axes(fig)
        ui.render_chart_panel(fig, "hr-track", context=span + " · growth of ₹1 of gross exposure")
        summ = []
        for col, nm in TRACK_BOOKS:
            y = x[col]
            if len(y) > 20:
                eq = (1 + y).cumprod()
                summ.append({"Book": TRACK_SHORT[col], "Sharpe ratio": round(y.mean() / y.std() * np.sqrt(252), 2), "Return a year": pct(y.mean() * 252),
                             "Return over the range": pct(eq.iloc[-1] - 1), "Worst drawdown": pct((eq / eq.cummax() - 1).min())})
        if summ:
            ui.render_table_panel(pd.DataFrame(summ), "hr-track-summary", context=span + " · after costs", show_index=False,
                                  label_col="Book", footer=SHARPE_NOTE)
        else:
            ui.render_empty_state("Too short to sum up", "A return and a Sharpe ratio need more than 20 sessions.", eyebrow="Track record")

footer()
usage.page(meta.get("mode", "Screener"), _t0, failed=_failed, universe=uname)
