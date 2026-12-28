"""
The index desk view: NIFTY and BANKNIFTY, read on Graphite.

Rendered by app.py when the Indices universe is run. It shows where the index options and
futures market is positioned, how volatile it is priced, who holds what, and the evidence
for every index trade VAAYDO tested. It gives no index trades: none passed (the Evidence
tab says why), and five ideas are shown on paper.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui.components as ui
from ui import say
from ui.theme import chart_color, chart_layout, one_stays, panel_bg, style_axes


def _pct(x, d=1, sign=True):
    try:
        return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"
    except (TypeError, ValueError):
        return "—"


def _num(x, d=0):
    try:
        return f"{x:,.{d}f}" if np.isfinite(x) else "—"
    except TypeError:
        return "—"


def _last(P: pd.DataFrame, sym: str) -> pd.Series:
    x = P[P["symbol"] == sym].sort_values("date")
    return x.iloc[-1] if len(x) else pd.Series(dtype=object)


def _pctile(s: pd.Series, v) -> float:
    s = s.dropna().tail(250)
    return float((s < v).mean()) if len(s) and np.isfinite(v) else np.nan


INDEXES = ("NIFTY", "BANKNIFTY")


def _natural(label) -> tuple:
    """'H10 basis' after 'H2 …': the number in a label read as a number."""
    import re
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(label)))


def _index_first(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """NIFTY before BANKNIFTY, as everywhere on the desk (alphabetical put BANKNIFTY first)."""
    return df.assign(_i=df[col].map({k: i for i, k in enumerate(INDEXES)}).fillna(9)).sort_values("_i", kind="stable").drop(columns="_i")


def _side(v) -> str:
    s = str(v or "").upper()
    return "▲ LONG" if s == "LONG" else "▼ SHORT" if s == "SHORT" else (str(v) if v else "—")


def _index_picker(key: str) -> str:
    """NIFTY or BANKNIFTY, as the family's segmented control (a radio drew Streamlit's own type).

    No visible label, as on every segmented control in the family (the window strip, the
    appearance switch): the options name themselves and every chart below names its index. A
    visible label also sat INSIDE the control's bordered track, so the box carried an empty band
    above and right of the buttons. The label stays for screen readers.
    """
    pick, _ = st.columns([1, 2])
    with pick:
        v = st.segmented_control("Index", list(INDEXES), key=key,
                                 label_visibility="collapsed", on_change=one_stays(key, INDEXES[0]),
                                 help="The index that the figures and charts below are for.")
    return v or INDEXES[0]


# the participants by the names the table gives them (the charts said "PRO")
PARTY = {"fii": "FII", "client": "Client", "pro": "Pro", "dii": "DII"}


def _left_out(expiries) -> str:
    """The months a rollover chart has no bar for, because no session fell on that day: said, or the gap goes unexplained."""
    have = pd.to_datetime(pd.Series(list(expiries))).dt.to_period("M")
    gone = [m for m in pd.period_range(have.min(), have.max(), freq="M") if m not in set(have)] if len(have) else []
    return f" · no session that day in {', '.join(m.strftime('%b %y') for m in gone)}" if gone else ""


def _vlines(fig, lines, span: float | None = None) -> None:
    """Reference lines whose labels do not collide.

    Labels open to the right of their line; a label whose line sits within an eighth of the
    axis of the previous one drops a row, so close lines (max pain, the gamma flip and spot
    can sit 65 points apart) stack their labels instead of printing over each other
    ("flipspot"). The rightmost label opens to the left, inside the plot.
    """
    live = sorted((float(x), nm, c, dash) for x, nm, c, dash in lines if x is not None and np.isfinite(x))
    if not live:
        return
    span = span or ((live[-1][0] - live[0][0]) or 1.0) * 4
    level, prev, most = 0, None, 0
    for i, (x, nm, c, dash) in enumerate(live):
        level = level + 1 if prev is not None and x - prev < span / 8 else 0
        prev, most = x, max(most, level)
        side = "left" if i == len(live) - 1 and len(live) > 1 else "right"
        fig.add_vline(x=x, line_dash=dash, line_color=chart_color(c), annotation_text=nm,
                      annotation_position=f"top {side}", annotation_y=1 - 0.09 * level, annotation_yanchor="top",
                      annotation_bgcolor=panel_bg())      # on the panel's own ground: the neighbouring lines ran through the words
    # room above the tallest bar for the rows of labels, which stood over it
    ys = np.concatenate([np.asarray(t.y, dtype=float) for t in fig.data] or [np.array([0.0])])
    lo, hi, room = min(0.0, np.nanmin(ys)), max(0.0, np.nanmax(ys)), 0.09 * (most + 1) + 0.03
    if hi > lo:
        fig.update_yaxes(range=[lo - 0.05 * (hi - lo), (hi - room * lo) / (1 - room)])


def _regime(row) -> tuple[str, str]:
    g = row.get("gex_dealer", np.nan)
    if not np.isfinite(g):
        return "—", "neutral"
    # a description of the reading, not a forecast: "positive gamma damps moves" was tested and is too weak to rely on
    return ("Dealer gamma positive", "neutral") if g > 0 else ("Dealer gamma negative", "warning")


#: What each reading on the desk means, in one place.
TERMS = {
    "Premium over interest": "How far the near future stands above the index, as a yearly rate, less 6.5% for interest. Above zero, buyers pay up "
                             "to be long.",
    "Rollover": "The share of the open futures that is already in later months.",
    "Near IV": "Implied volatility: the yearly swing that at-the-money options price in. Near is the first expiry at least two days away; "
               "30-day is read between the expiries on each side.",
    "Priced move": "What an at-the-money call and put of the nearest expiry cost together, as a share of the index.",
    "Put/call OI": "Open puts for each open call.",
    "Max pain": "The strike at which option buyers would be paid the least. It is not a target: the index went away from it as often as towards it.",
    "Call wall, put wall": "The strike at or above the price with the most open calls, and the strike at or below it with the most open puts, in the "
                            "nearest expiry.",
    "Dealer gamma": "Whether dealers' hedging would lean against a move (positive) or add to it (negative), if dealers hold the calls and have "
                    "sold the puts. That is an assumption: NSE does not say who holds which strike.",
    "Gamma flip": "The index level at which dealer gamma changes sign.",
    "Skew": "IV 3% below the forward less IV 3% above it, in volatility points: how dear protection is.",
    "Term": "Near IV divided by 30-day IV. Above 1, the market expects more in the next days than in the next month.",
}


def _terms(*names) -> str:
    return say.glossary({k: TERMS[k] for k in names})


def _index_card(P, sym, dk):
    r = _last(P, sym)
    h = P[P["symbol"] == sym].sort_values("date")
    prev = h.iloc[-2] if len(h) > 1 else r
    reg, tone = _regime(r)
    chg = r["spot"] / prev["spot"] - 1 if np.isfinite(prev.get("spot", np.nan)) else np.nan
    em = r.get("straddle", np.nan)
    rows = [
        ("Spot", f"{_num(r['spot'], 2)}  ({_pct(chg, 2)})"),
        ("Near future", f"{_num(r['fut_close'], 2)} · expires {pd.Timestamp(r['fut_expiry']):%d %b}"),
        ("Premium over interest", f"{_pct(r.get('basis'), 2)} a year" if r.get("fut_dte", 0) >= 5 else "not read within 5 days of expiry"),
        ("Rollover", f"{_pct(r.get('rollover'), 0, False)} · {say.count(r.get('fut_dte', 0), 'day')} to expiry"),
        ("Near IV", f"{_pct(r.get('iv_front'), 1, False)} · {say.count(r.get('front_dte', 0) or 0, 'day')} to expiry" if np.isfinite(r.get("iv_front", np.nan)) else "—"),
        ("30-day IV", _pct(r.get("iv_30"), 1, False) if np.isfinite(r.get("iv_30", np.nan)) else "—"),
        ("Priced move", f"±{_pct(em, 2, False)} (±{_num(em * r['spot'], 0)} pts) to {pd.Timestamp(r['front_expiry']):%d %b}"
         if np.isfinite(em) else "—"),
        ("Put/call OI", f"{r.get('pcr_oi', np.nan):.2f} all expiries · {r.get('pcr_oi_front', np.nan):.2f} nearest"),
        ("Max pain", f"{_num(r.get('max_pain'))}  ({_pct(r.get('max_pain_d'), 2)} from the forward)"),
        ("Call wall / put wall", f"{_num(r.get('wall_call'))} / {_num(r.get('wall_put'))}"),
        ("Gamma flip", f"{_num(r.get('flip'))}  ({_pct(r.get('flip_d'), 2)} from spot)"),
        ("Skew", f"{r.get('skew', np.nan) * 100:+.1f} points" if np.isfinite(r.get("skew", np.nan)) else "—"),
    ]
    with ui.panel(f"desk-{sym}", sym, context=f"{pd.Timestamp(r['date']):%d %b %Y}", chip=(reg, tone)):
        st.markdown('<div class="panel-specs">' + "".join(
            f'<div class="lookback-row"><span class="lbl">{html.escape(a)}</span><span class="val">{ui._glue(html.escape(b))}</span></div>'
            for a, b in rows) + "</div>", unsafe_allow_html=True)


def _lakh(s, sign: bool = False) -> list:
    """Each bar's figure as its hover says it: puts are drawn downwards, and that is not a minus."""
    return [f"{v:{'+' if sign and round(v, 2) else ''},.2f} lakh".replace("-", "−") for v in np.atleast_1d(np.asarray(s, dtype=float))]


def _oi_chart(v, sym, r):
    pr = v["profile"]
    S = v["spot"]
    lo, hi = S * 0.94, S * 1.06
    pr = pr[(pr["strike"] >= lo) & (pr["strike"] <= hi)]
    fig = go.Figure()
    fig.add_bar(x=pr["strike"], y=pr.get("oi_ce", 0) / 1e5, name="Call OI", marker_color=chart_color("rose"), opacity=0.85,
                customdata=_lakh(pr.get("oi_ce", 0) / 1e5), hovertemplate="Call OI: %{customdata}<extra></extra>")
    fig.add_bar(x=pr["strike"], y=-pr.get("oi_pe", 0) / 1e5, name="Put OI", marker_color=chart_color("emerald"), opacity=0.85,
                customdata=_lakh(pr.get("oi_pe", 0) / 1e5), hovertemplate="Put OI: %{customdata}<extra></extra>")
    fig.update_layout(**chart_layout(height=380), barmode="relative")
    style_axes(fig)
    _vlines(fig, ((S, "spot", "accent", "dot"), (r.get("max_pain"), "max pain", "amber", "dot"),
                  (r.get("flip"), "gamma flip", "violet", "dot")), span=hi - lo)
    ui.render_chart_panel(fig, f"oi-{sym}", f"{sym} open interest by strike · {pd.Timestamp(v['expiry']):%d %b} expiry",
                          units="lakh units · calls drawn up, puts drawn down",
                          footer=_terms("Call wall, put wall", "Max pain", "Gamma flip"))
    fig2 = go.Figure()
    fig2.add_bar(x=pr["strike"], y=pr.get("oi_chg_ce", 0) / 1e5, name="Call OI change", marker_color=chart_color("rose"),
                 customdata=_lakh(pr.get("oi_chg_ce", 0) / 1e5, True), hovertemplate="Call OI change: %{customdata}<extra></extra>")
    fig2.add_bar(x=pr["strike"], y=-pr.get("oi_chg_pe", 0) / 1e5, name="Put OI change", marker_color=chart_color("emerald"),
                 customdata=_lakh(pr.get("oi_chg_pe", 0) / 1e5, True), hovertemplate="Put OI change: %{customdata}<extra></extra>")
    fig2.add_vline(x=S, line_dash="dot", line_color=chart_color("accent"))
    fig2.update_layout(**chart_layout(height=280), barmode="relative")
    style_axes(fig2)
    ui.render_chart_panel(fig2, f"oichg-{sym}", "The day's change in open interest", units="lakh units · calls added up, puts added down",
                          footer="A call bar below the line, or a put bar above it, is open interest that was closed.")


def _gex_chart(v, sym, r):
    g = v["gex"]
    S = v["spot"]
    g = g[(g["strike"] >= S * 0.94) & (g["strike"] <= S * 1.06)]
    fig = go.Figure(go.Bar(x=g["strike"], y=g["gex_cr"],
                           marker_color=[chart_color("emerald") if y >= 0 else chart_color("rose") for y in g["gex_cr"]]))
    fig.update_layout(**chart_layout(height=320, show_legend=False))
    style_axes(fig)
    _vlines(fig, ((S, "spot", "accent", "dot"), (r.get("flip", np.nan), "gamma flip", "violet", "dash")), span=S * 0.12)
    ui.render_chart_panel(fig, f"gex-{sym}", f"{sym} dealer gamma by strike (options ≤ 60 days)",
                          units="₹ Cr that dealers would trade for each 1% move",
                          footer=_terms("Dealer gamma", "Gamma flip"))


def _vol_charts(P, dk, sym, start):
    h = P[(P["symbol"] == sym) & (P["date"] >= start)].sort_values("date")
    fig = go.Figure()
    fig.add_scatter(x=h["date"], y=h["iv_30"] * 100, name="30-day IV", line_color=chart_color("accent"))
    if "rv20" in h:
        fig.add_scatter(x=h["date"], y=h["rv20"] * 100, name="20-session realised", line_color=chart_color("amber"))
    else:
        r = np.log(h["spot"]).diff()
        fig.add_scatter(x=h["date"], y=r.rolling(20).std() * np.sqrt(252) * 100, name="20-session realised",
                        line_color=chart_color("amber"))
    fig.update_layout(**chart_layout(height=300))
    style_axes(fig)
    ui.render_chart_panel(fig, f"iv-{sym}", f"{sym}: the swing priced in against the swing that came", units="% a year", footer=say.glossary({
        "30-day IV": "What at-the-money options price in for the next 30 days.",
        "Realised": "How much the index has moved over the last 20 sessions, on the same yearly scale. The two lines look opposite ways in time."}))
    v = dk.views.get(sym, {})
    c1, c2 = st.columns(2)
    if v and len(v.get("term", [])):
        t = v["term"]
        f = go.Figure(go.Scatter(x=t["dte"], y=t["atm_iv"] * 100, mode="lines+markers", line_color=chart_color("accent")))
        f.update_layout(**chart_layout(height=260, show_legend=False))
        style_axes(f)
        with c1:
            ui.render_chart_panel(f, f"term-{sym}", "IV by expiry", units="at-the-money IV, % · days to expiry")
    if v and len(v.get("smile", [])):
        sm = v["smile"].sort_values("strike")
        f = go.Figure(go.Scatter(x=sm["strike"], y=sm["iv"] * 100, mode="lines+markers", line_color=chart_color("violet")))
        f.add_vline(x=v["spot"], line_dash="dot", line_color=chart_color("accent"))
        f.update_layout(**chart_layout(height=260, show_legend=False))
        style_axes(f)
        with c2:
            ui.render_chart_panel(f, f"smile-{sym}", f"IV by strike, {pd.Timestamp(v['term']['expiry'].iloc[0] if len(v['term']) else v['expiry']):%d %b} expiry",
                                  units="IV, % · puts below the price, calls above")


def _participants(dk, start):
    raw = dk.part_raw
    if raw is None or raw.empty:
        ui.render_empty_state("No participant data", "NSE's file of who holds what could not be read.", eyebrow="Participants")
        return
    t = raw.set_index("client")
    rows = []
    for g in ("FII", "DII", "Pro", "Client"):
        if g not in t.index:
            continue
        x = t.loc[g]
        fl, fs = x["fut_idx_long"], x["fut_idx_short"]
        rows.append({"Participant": g, "Index futures long": _num(fl), "Index futures short": _num(fs),
                     "Futures, long − short": f"{fl - fs:+,.0f}", "Share long": _pct(fl / (fl + fs), 1, False),
                     "Calls long − short": f"{x['opt_idx_call_long'] - x['opt_idx_call_short']:+,.0f}",
                     "Puts long − short": f"{x['opt_idx_put_long'] - x['opt_idx_put_short']:+,.0f}"})
    ui.render_section_header("Who Holds the Index", f"Index futures and options open with each group at the {raw['date'].max():%d %b %Y} "
                             "close, by NSE's count. All indices together.", icon="briefcase")
    ui.render_table_panel(pd.DataFrame(rows), "part-table", units="contracts", show_index=False, label_col="Participant",
                          footer=say.glossary({"FII": "Foreign institutions.", "DII": "Indian institutions, such as mutual funds and insurers.",
                                               "Pro": "Brokers trading for themselves.", "Client": "Everyone else: individuals and companies."}))
    pf = dk.participants
    pf = pf[pf.index >= start]
    fig = go.Figure()
    for g, c in (("fii", "accent"), ("client", "amber"), ("pro", "violet"), ("dii", "emerald")):
        if f"{g}_fut_long" in pf:
            fig.add_scatter(x=pf.index, y=pf[f"{g}_fut_long"] * 100, name=PARTY[g],
                            line_color=chart_color(c))
    fig.add_hline(y=50, line_dash="dot", line_color=chart_color("slate"))
    fig.update_layout(**chart_layout(height=320))
    style_axes(fig)
    ui.render_chart_panel(fig, "part-fut", "Index futures: share long, by group", units="% of each group's open futures",
                          footer="Above the dotted line at 50%, the group holds more long than short.")
    fig = go.Figure()
    for g, c in (("fii", "accent"), ("client", "amber"), ("pro", "violet")):
        fig.add_scatter(x=pf.index, y=pf[f"{g}_opt_bias"] * 100, name=PARTY[g], line_color=chart_color(c))
    fig.add_hline(y=0, line_dash="dot", line_color=chart_color("slate"))
    fig.update_layout(**chart_layout(height=300))
    style_axes(fig)
    ui.render_chart_panel(fig, "part-opt", "Index options stance, by group", units="% of each group's open options",
                          footer="Calls bought and puts sold, less calls sold and puts bought. Above zero the group is placed for a rise. "
                                 "DII is left out: it holds few index options.")


def _futures(P, sym, start):
    h = P[(P["symbol"] == sym) & (P["date"] >= start)].sort_values("date")
    h = h.assign(basis_c=h["basis"].where(h["fut_dte"] >= 5))
    fig = go.Figure()
    fig.add_scatter(x=h["date"], y=h["basis_c"] * 100, name="Near future over index", line_color=chart_color("accent"))
    fig.add_scatter(x=h["date"], y=(h["roll_cost"] - 0.065) * 100, name="Next future over near", line_color=chart_color("amber"))
    fig.add_hline(y=0, line_dash="dot", line_color=chart_color("slate"))
    fig.update_layout(**chart_layout(height=280))
    style_axes(fig)
    ui.render_chart_panel(fig, f"basis-{sym}", f"{sym}: futures premium over interest", units="% a year above 6.5%", footer=say.glossary({
        "Near future": "Its premium over the index, less interest. Left blank within 5 days of expiry, where a small gap becomes a large yearly rate.",
        "Next future": "Its premium over the near one, less interest: what a long position pays to roll."}))
    # rollover now vs the same days-to-expiry in earlier months
    r = h.iloc[-1]
    same = P[(P["symbol"] == sym) & (P["fut_dte"] == r["fut_dte"])].sort_values("date").tail(13)
    fig = go.Figure(go.Bar(x=[f"{pd.Timestamp(e):%b %y}" for e in same["fut_expiry"]], y=same["rollover"] * 100,
                           marker_color=[chart_color("accent") if d == r["date"] else chart_color("slate") for d in same["date"]]))
    fig.update_layout(**chart_layout(height=260, show_legend=False))
    style_axes(fig)
    ui.render_chart_panel(fig, f"roll-{sym}", f"Rollover with {say.count(r['fut_dte'], 'day')} to expiry: this month and earlier ones",
                          units="% of open futures in later months" + _left_out(same["fut_expiry"]))
    fig = go.Figure()
    fig.add_scatter(x=h["date"], y=h["fut_oi"] / 1e5, name="Futures OI", line_color=chart_color("violet"))
    fig.update_layout(**chart_layout(height=240, show_legend=False))
    style_axes(fig)
    ui.render_chart_panel(fig, f"futoi-{sym}", f"{sym} futures open interest", units="lakh units · all months")


#: The combined readings by the name the page gives them, and the name their saved test has.
COMBINED = {"Precedent": "N3 precedent", "Agreement": "N4 agreement"}


def _combined_text(dk) -> str:
    """What the saved tests say of the two combined readings, read from the tests themselves."""
    text = "Weak readings put together, with none given more weight for having done well. "
    N, TR = getattr(dk, "ntests", None), getattr(dk, "ntrades", None)
    if N is None or not len(N):
        return text + "On paper only."
    said = []
    for nm, code in COMBINED.items():
        hs = [int(h) for h, ok in zip(N.loc[N["read"] == code, "h"], N.loc[N["read"] == code, "accept"]) if ok]
        said.append(f"{nm} passes the stricter test over {' and '.join(map(str, hs))} sessions" if hs else f"{nm} fails the stricter test")
    text += "; ".join(said).replace("; " + "Agreement", ", and Agreement") + "."
    if TR is not None and len(TR):
        v = TR.set_index(TR.columns[0])["Vali"]
        if all(v[c] < v["always long"] for c in COMBINED.values()):
            text += " As trades, both did worse than simply holding NIFTY futures in 2023 to mid 2024."
    return text


def _breadth_side(B) -> dict:
    """The market-breadth idea's side on paper: long NIFTY while breadth is above its one-year median, out otherwise."""
    if B is None or not len(B):
        return {}
    med, b = B["breadth"].rolling(250, min_periods=120).median().iloc[-1], B["breadth"].iloc[-1]
    if not (np.isfinite(med) and np.isfinite(b)):
        return {}
    dp = 1 if round(b * 100, 1) != round(med * 100, 1) else 3
    return {"Market breadth": f"A third idea holds NIFTY while breadth is above its one-year median, and is out otherwise. Breadth is {b:.{dp}%} "
                              f"against {med:.{dp}%}, so on paper it is {'long' if b > med else 'out'}."}


def _agree(ag, stt) -> str:
    """Two readings that point one way, two that do not, or one that is missing: a missing one is not a disagreement."""
    if not all(np.isfinite(stt.get(k, np.nan)) for k in ("fii", "breadth")):
        return "—"
    return "▲ both up" if ag > 0 else "▼ both down" if ag < 0 else "they differ"


def _combined_reads(dk):
    rd = getattr(dk, "reads", None) or {}
    if not rd:
        return
    ui.render_section_header("NIFTY: Two Combined Readings, on Paper", _combined_text(dk), icon="layers")
    pr = rd.get("precedent", {})
    stt = rd.get("state", {})
    ag = rd.get("agreement", 0.0)
    ui.render_kpi_strip([
        dict(label="Agreement", value=_agree(ag, stt),
             subtext=f"FII options stance {stt.get('fii', np.nan):+.2f} · market breadth {stt.get('breadth', np.nan):+.2f}, each against its "
                     "250-session average, in standard deviations",
             color_class="success" if ag > 0 else ("danger" if ag < 0 else "neutral")),
        dict(label="Precedent, next 5 sessions against usual", value=_pct(pr.get("read"), 2) if pr else "—",
             subtext=(f"after the {say.count(len(pr.get('analogs') or []) or 10, 'session')} most like this one · {pr['up']:.0%} of them rose, usually "
                      f"{pr['base_up']:.0%}: {'could well be chance' if pr['p'] >= 0.05 else 'unlikely to be chance'}" if pr else
                      "not enough past sessions with every reading"),
             color_class="neutral" if not pr or pr["p"] >= 0.05 else ("success" if pr["read"] > 0 else "danger")),
    ], max_cols=2, key="combined-reads")
    if pr and pr.get("analogs"):
        ui.render_table_panel(pd.DataFrame([{"Past session": f"{pd.Timestamp(d):%d %b %Y}", "NIFTY futures, next 5 sessions": _pct(o, 2),
                                             "Distance": f"{dist:.2f}"} for d, o, dist in pr["analogs"]]),
                              "desk-analogs", context="NIFTY · the past sessions most like this one, nearest first",
                              show_index=False, label_col="Past session", max_height=380,
                              sign_color_cols={"NIFTY futures, next 5 sessions"}, footer=say.glossary({
                                  "Alike in": "The 60-session trend, market breadth, put/call OI, FII options stance, 30-day IV and dealer gamma.",
                                  "Distance": "How different the six are, taken together: 0 is the same. Of sessions less than 5 apart, "
                                              "only the nearest counts."}))


#: The tested readings by the names the page gives them; the saved tests keep their own codes.
READING = {
    "H1 trend 60d": "60-session trend", "H1b Pragyam trend": "Pragyam's trend", "H2 IV forecasts realised vol": "IV, for the swing that follows",
    "H3a positive gamma damps vol": "Dealer gamma, for the swing that follows", "H4 PCR OI": "Put/call OI", "H5a FII fut long": "FII futures, share long",
    "H5b Client fut long": "Client futures, share long", "H6a FII opt bias": "FII options stance", "H6b Client opt bias": "Client options stance",
    "H8 hedge flow": "Option writers' hedging", "H9a VRP": "IV less realised swing", "H9b VIX": "India VIX", "H10 basis": "Futures premium over interest",
    "H11 skew": "Skew", "H12 breadth": "Build-up in stock futures",
    "W1 breadth": "Market breadth", "W2 rel_breadth": "Smoothed breadth", "W3 rel_ad": "Advance/decline momentum", "W4 regime": "Regime",
    "W5 signal_str": "Signal strength", "W8 spread flag": "Above both long averages", "W9 pe_dev": "P/E against its fair value",
    "W10 ey gap": "Earnings yield less 10-year rate", "W11 in_yc": "10-year less 2-year rate", "W12 count": "Big days, up less down",
    "N1 market breadth": "Market breadth", "N1 A/D momentum": "Advance/decline momentum", "N1 A2 breadth > median": "Breadth above its median",
    "N1 FII options stance": "FII options stance", "N2 composite": "Average of 16 readings", "N3 precedent": "Precedent", "N4 agreement": "Agreement",
    "always long": "Always long", "A2 breadth": "Long above median breadth",
}
EXPECTED = {"+": "higher", "−": "lower", "-": "lower", "±": "either"}
PERIOD = {"discovery": "2019–22", "validation": "2023 – mid 2024", "final": "Since mid 2024", "all": "2019 on"}
MEASURED = "Measured in November 2026; a nightly run does not change it."
T_STAT = "The average effect divided by its own error. Beyond 2 either way is unlikely to be chance."
SHARPE = "The average return divided by how much it swings, both for a year, after costs. Below zero is a loss."


def _cost(v) -> str:
    """'38 bp' as a percentage, like every other cost on the page."""
    s = str(v).replace(" bp", "")
    try:
        return f"{float(s) / 100:.2f}%"
    except ValueError:
        return "—"


def _all_trail(TR: pd.DataFrame) -> bool:
    """Whether every rule had a lower Sharpe ratio than always long in the check period."""
    v = TR.set_index(TR.columns[0])["Vali"]
    return bool((v.drop("always long") < v["always long"]).all())


def _strict_note(N: pd.DataFrame) -> str:
    """How the single readings stand against the smallest correlation this history can show, read from the test itself."""
    x = N[N["h"] == 5].set_index("read")
    small = [READING[k].lower() for k in ("N1 market breadth", "N1 A/D momentum") if k in x.index and x.loc[k, "IC"] < x.loc[k, "MDE"] / 2]
    out = []
    if small:
        out.append(f"{' and '.join(small).capitalize()}: far below the smallest correlation this much history can show, so unproven and not disproved.")
    if "N1 FII options stance" in x.index and not x.loc["N1 FII options stance", "accept"]:
        out.append(f"The FII options stance is above it, but was right in only {x.loc['N1 FII options stance', 'yrs+'].replace('% of', '% of its')} years.")
    out.append("Precedent, Agreement and the average all use the FII options stance, so one does not confirm another.")
    return " ".join(out)


def _evidence(dk):
    T = dk.tests
    ui.render_section_header("Does a Reading Say Where the Index Goes?", "Fifteen readings of NIFTY and BANKNIFTY, each tested on the "
                             "futures return over the next 5 sessions. What each should show was written down first.", icon="shield")
    if len(T):
        x = T[T["h"] == 5].pivot_table(index="reading", columns="period", values="t")
        x = x.reindex(sorted(x.index, key=_natural))
        sg = T.drop_duplicates("reading").set_index("reading")["sign"].reindex(x.index)
        cols = [c for c in ("discovery", "validation", "final", "all") if c in x]
        x = x[cols]
        verdict = []
        for nm, row in x.iterrows():
            s = sg.get(nm, 0)
            if nm.startswith(("H2", "H3")):
                ok = (row[["discovery", "validation", "final"]] * s > 0).all() and row["all"] * s >= 2
                verdict.append("holds, for the swing only" if ok else "fails")
            elif not s:
                verdict.append("no direction expected")
            elif (row[["discovery", "validation", "final"]] * s >= 1).all() and row["all"] * s >= 2:
                verdict.append("passes")
            else:
                verdict.append("fails")
        x = x.round(2).rename(columns=PERIOD)
        x.insert(0, "Verdict", verdict)
        x.insert(1, "Expected", ["higher" if s > 0 else ("lower" if s < 0 else "either") for s in sg])
        x.index = [READING.get(k, k) for k in x.index]
        ui.render_table_panel(x.rename_axis("Reading").reset_index(), "ev-readings",
                              context="NIFTY and BANKNIFTY together · t-statistic by period", show_index=False, label_col="Reading",
                              footer=say.glossary({
                                  "t-statistic": T_STAT,
                                  "Expected": "Whether a high reading should be followed by a higher or a lower return. For the two marked for the "
                                              "swing, it is how much the index moves, not which way.",
                                  "To pass": "The expected direction in every period, with a t-statistic of at least 1, and at least 2 overall.",
                                  "Measured": MEASURED}))
    ui.render_section_header("Rules Against Simply Being Long", "Half in NIFTY futures and half in BANKNIFTY futures, after 0.03% for each "
                             "purchase or sale.",
                             icon="trending-up")
    ui.render_table_panel(pd.DataFrame([
        {"Rule": "Always long", "2019–22": 0.48, "2023 – mid 2024": 0.66, "Since mid 2024": -0.10, "2019 on": 0.36},
        {"Rule": "Long, with less when IV is high", "2019–22": 0.38, "2023 – mid 2024": 0.79, "Since mid 2024": -0.30, "2019 on": 0.25},
        {"Rule": "With the 60-session trend, sized the same way", "2019–22": 0.27, "2023 – mid 2024": 0.29, "Since mid 2024": -0.21, "2019 on": 0.14},
    ]), "ev-strategies", context="Sharpe ratio by period", show_index=False, label_col="Rule", footer=say.glossary({
        "Sharpe ratio": SHARPE,
        "What it shows": "Neither rule beat always long in every period. Always long itself lost since mid 2024 though both indices rose: a future "
                         "has interest built into its price, and the rise was smaller than that.",
        "Measured": MEASURED}))
    C = dk.cycles
    if len(C):
        ui.render_section_header("Selling Options for Their Premium", "Two ways of selling options with the loss capped, once for every "
                                 "expiry, at NSE's opening prices and held to the final settlement. Both lost.",
                                 icon="activity")
        fig = go.Figure()
        for (s, k), g in C.groupby(["symbol", "structure"]):
            g = g.sort_values("expiry")
            fig.add_scatter(x=g["expiry"], y=g["ret"].cumsum() * 100, name=f"{s} {k}", mode="lines")
        fig.add_hline(y=0, line_dash="dot", line_color=chart_color("slate"))
        fig.update_layout(**chart_layout(height=320))
        style_axes(fig)
        ui.render_chart_panel(fig, "cyc", "Every trade's result, added up", context=f"{C['expiry'].min():%b %Y} – {C['expiry'].max():%b %Y} · % of the most one trade can lose",
                              footer=say.glossary({
                                  "Iron condor": "Sell a call and a put about three quarters of a normal move away, and buy ones two normal moves away.",
                                  "Iron fly": "Sell the call and the put at the price, and buy ones about one and a half normal moves away.",
                                  "Normal move": "One standard deviation to the expiry, by the IV when the trade starts."}))
        summ = C.groupby(["structure", "symbol"]).agg(cycles=("ret", "size"), mean=("ret", "mean"), won=("pnl", lambda x: (x > 0).mean()),
                                                      worst=("ret", "min")).reset_index()
        summ = _index_first(summ, "symbol").sort_values("structure", kind="stable")
        ui.render_table_panel(pd.DataFrame({"Structure": summ["structure"].map(lambda k: f"Iron {k}"), "Index": summ["symbol"], "Trades": summ["cycles"],
                                            "Average": summ["mean"].map(lambda v: _pct(v, 1)),
                                            "Won": summ["won"].map(lambda v: _pct(v, 0, False)),
                                            "Worst": summ["worst"].map(lambda v: _pct(v, 0))}), "ev-cycles",
                              context="one trade for each expiry · % of the most it can lose", show_index=False, label_col="Structure",
                              sign_color_cols={"Average", "Worst"})
    W = getattr(dk, "wb_tests", None)
    if W is not None and len(W):
        ui.render_section_header("NIFTY: Breadth, Trend and Value", "The readings of a NIFTY workbook, worked out again from only what was "
                                 "known on each day. Tested on the index from 2006, and on its futures from 2019.",
                                 icon="layers")
        w = W.copy()
        for c in ("P1", "P2", "P3", "all", "disc", "vali", "fina", "fut"):
            w[c] = w[c].round(2)
        w.insert(1, "Verdict", np.where(w["accept"], "passes", "fails"))
        w["reading"] = w["reading"].map(lambda v: READING.get(v, v))
        w["sign"] = w["sign"].map(lambda v: EXPECTED.get(str(v).strip(), v))
        ui.render_table_panel(w.rename(columns={"reading": "Reading", "sign": "Expected", "h": "Sessions", "P1": "Index 2006–12", "P2": "Index 2013–18",
                                                "P3": "Index 2019 on", "all": "Index, all", "disc": "Futures 2019–22",
                                                "vali": "Futures to mid 2024", "fina": "Futures since",
                                                "fut": "Futures, all"}).drop(columns=["accept"]), "ev-workbook",
                              context="NIFTY · t-statistic by period", show_index=False, label_col="Reading", footer=say.glossary({
                                  "t-statistic": T_STAT, "Sessions": "How far ahead the return is measured.",
                                  "To pass": "On the index, the expected direction with at least 1 in all three periods and at least 2 overall; and at least 1 "
                                             "on the futures.",
                                  "A dash": "Too little history in that period.", "Measured": MEASURED}))
        ui.render_table_panel(pd.DataFrame([
            {"Rule": "Always long", "Index 2006–12": 0.34, "Index 2013–18": 0.31, "Index 2019 on": 0.41, "Futures 2019–22": 0.58, "Futures to mid 2024": 1.15, "Futures since": -0.22},
            {"Rule": "Long while regime is above 0", "Index 2006–12": 0.85, "Index 2013–18": 0.12, "Index 2019 on": 0.29, "Futures 2019–22": 0.86, "Futures to mid 2024": 0.33, "Futures since": -0.31},
            {"Rule": "Long above median breadth", "Index 2006–12": 0.72, "Index 2013–18": 0.31, "Index 2019 on": 0.90,
             "Futures 2019–22": 1.33, "Futures to mid 2024": 1.00, "Futures since": -0.37},
        ]), "ev-workbook-rules", context="NIFTY · Sharpe ratio by period", show_index=False, label_col="Rule", footer=say.glossary({
            "Sharpe ratio": SHARPE,
            "What it shows": "Holding NIFTY only while breadth is above its one-year median was as good as always long, or better, in each period "
                             "of the index, and in the market about half the time. On futures it was behind in both periods from 2023, so it "
                             "stays on paper.",
            "Measured": MEASURED}))
    N = getattr(dk, "ntests", None)
    if N is not None and len(N):
        ui.render_section_header("NIFTY: A Stricter Test", "The test that Nishkarsh, this family's NIFTY system, uses: does a high reading come before "
                                 "a good return, in most years, and better than NIFTY's own momentum does?",
                                 icon="shield")
        n = N.copy()
        for c in ("IC", "MDE", "HAC t", "mom IC", "IC disc", "IC vali", "IC fina"):
            n[c] = n[c].round(3)
        n["accept"] = np.where(n["accept"], "passes", "fails")
        n["read"] = n["read"].map(lambda v: READING.get(v, v))
        n = n[["read", "h", "accept", "IC", "MDE", "HAC t", "CI", "yrs+", "mom IC", "IC disc", "IC vali", "IC fina", "n"]]      # the verdict beside the name: last, it was off the frame
        ui.render_table_panel(n.rename(columns={"read": "Reading", "h": "Sessions", "accept": "Verdict", "IC": "Correlation", "MDE": "Smallest seen", "HAC t": "t-statistic",
                                        "CI": "95% range", "yrs+": "Years right", "mom IC": "Momentum", "n": "Periods",
                                        "IC disc": "2019–22", "IC vali": "2023 – mid 2024", "IC fina": "Since mid 2024"}),
                              "ev-nishkarsh", context="NIFTY futures · rank correlation with the return that followed", show_index=False, label_col="Reading",
                              footer=say.glossary({
                                  "Correlation": "How well the order of the readings matched the order of the returns after them. 1 is a perfect match and 0 is none.",
                                  "Smallest seen": "The smallest correlation that this much history can tell from nothing.",
                                  "Momentum": "The same correlation for NIFTY's own last 20 sessions.",
                                  "To pass": "A t-statistic of at least 2, a 95% range wholly above 0, right in at least 70% of years, and above momentum.",
                                  "What it shows": _strict_note(N), "Measured": MEASURED}))
        TR = getattr(dk, "ntrades", None)
        if TR is not None and len(TR):
            first = TR.columns[0]
            t = TR.assign(**{first: TR[first].map(lambda v: READING.get(v, v)), "Break-even": TR["Break-even"].map(_cost)})
            ui.render_table_panel(t.rename(columns={first: "Trade", "Disc": "2019–22", "Vali": "2023 – mid 2024", "Fina": "Since mid 2024", "All": "2019 on",
                                                    "Break-even": "Cost it can bear"}),
                                  "ev-nishkarsh-trades", context="NIFTY futures · Sharpe ratio by period", show_index=False,
                                  label_col="Trade", footer=say.glossary({
                "How it trades": "A fifth of the money each session, held for 5 sessions, so the figures differ a little from the table above it.",
                "Sharpe ratio": SHARPE,
                "Cost it can bear": "The cost of each purchase or sale at which the profit is gone. The test charges 0.03%.",
                "What it shows": "All of them did worse than always long in 2023 to mid 2024." if _all_trail(TR) else
                                 "None did better than always long in every period."}))
    ui.render_section_header("Common Claims, Checked", "What is often said of index options, against 2019 to 2026.",
                             icon="alert-triangle")
    ui.render_kv_table({
        "Max pain pulls the index into expiry": "NIFTY and BANKNIFTY moved toward it into 47.5% of 737 expiries: no better than a coin",
        "Positive dealer gamma calms the market": "a little: the index moved 84% as much as options had priced in, against 89% otherwise. Too small a difference to rely on",
        "Option writers' hedging pushes the future": "the opposite in two of three periods",
        "A high put/call ratio is bullish": "weakly in 2019–22 and since mid 2024, and the opposite between them",
    }, header_left="Claim", header_right="What happened")


def _breadth(dk, start):
    B = dk.breadth
    if B is None or B.empty:
        ui.render_empty_state("No breadth history", "The stored history of rising and falling stocks could not be read.", eyebrow="Breadth")
        return
    B = B.copy()
    B["median"] = B["breadth"].rolling(250, min_periods=120).median()
    r = B.iloc[-1]
    ui.render_section_header("Market Breadth", "How many NSE stocks rise and fall, how NIFTY stands against its own past, and "
                             "what it costs.", icon="activity")
    ui.render_kpi_strip([
        dict(label="Advance / decline", value=f"{r['AD_RATIO']:.2f}", subtext=f"stocks up for each one down · {pd.Timestamp(r['DATE']):%d %b}"),
        dict(label="Breadth, 10 sessions", value=_pct(r["breadth"], 1, False), subtext=f"one-year median {_pct(r['median'], 1, False)}"),
        dict(label="Regime", value="0.0" if round(r["regime"], 1) == 0 else f"{r['regime']:+.1f}", subtext="from −3 (weak) to +3 (strong)"),
        dict(label="NIFTY RSI, 14 sessions", value=f"{r['rsi']:.1f}", subtext="below 30 weak · above 70 strong"),
        dict(label="NIFTY P/E", value=f"{r['NIFTY50_PE']:.2f}" if np.isfinite(r.get("NIFTY50_PE", np.nan)) else "—",
             subtext=f"P/B {r.get('NIFTY50_PB', np.nan):.2f} · dividend yield {r.get('NIFTY50_DY', np.nan):.2f}%"),
    ], key="breadth-kpi")
    h = B[B["DATE"] >= start]
    fig = go.Figure()
    fig.add_scatter(x=h["DATE"], y=h["breadth"] * 100, name="Breadth", line_color=chart_color("accent"))
    fig.add_scatter(x=h["DATE"], y=h["median"] * 100, name="One-year median", line_color=chart_color("amber"), line_dash="dot")
    fig.update_layout(**chart_layout(height=300))
    style_axes(fig)
    ui.render_chart_panel(fig, "breadth", "Share of NSE stocks rising", context=f"{h['DATE'].min():%b %Y} – {h['DATE'].max():%d %b %Y} · % of those that moved · average of about 10 sessions")
    fig = go.Figure()
    fig.add_scatter(x=h["DATE"], y=h["NIFTY"], name="NIFTY", line_color=chart_color("slate"))
    on = h[h["breadth"] > h["median"]]
    fig.add_scatter(x=on["DATE"], y=on["NIFTY"], mode="markers", marker=dict(size=3, color=chart_color("emerald")),
                    name="Breadth above its median")
    for col, nm, c in (("btd", "Dip signal", "amber"), ("stt", "Top signal", "rose")):
        ev = h[h[col] > 0]
        fig.add_scatter(x=ev["DATE"], y=ev["NIFTY"], mode="markers", marker=dict(size=8, symbol="diamond", color=chart_color(c)), name=nm)
    fig.update_layout(**chart_layout(height=320))
    style_axes(fig)
    fig.update_xaxes(tickformatstops=[dict(dtickrange=["M1", "M12"], value="%b\n%Y")])      # the year under its month: a phone tilted them
    ui.render_chart_panel(fig, "breadth-nifty", "NIFTY, its breadth, and the dip and top signals", units="index", footer=say.glossary({
        "Dip signal": "NIFTY closed under its lower band with an RSI below 40.",
        "Top signal": "NIFTY closed over its upper band with an RSI above 70 and breadth above 50%.",
        "Bands": "The average of 20 closes, two standard deviations either side.",
        "What followed": "When tested on 2006 to 2026, returns after a dip signal were lower than on an average day, and after a top signal "
                         "higher. Neither is a reason to trade."}))
    rows = [("Stocks rising, this session", _pct(r["adv_share"], 1, False)), ("Smoothed breadth", _pct(r["rel_breadth"], 1, False)),
            ("Advance/decline momentum", f"{r['rel_ad']:+.2f}"), ("NIFTY against its 90-session average", _pct(r["spread90"] / 100, 1)),
            ("NIFTY against its long average", _pct(r["spread200"] / 100, 1)), ("Big days, up less down", f"{r['count']:+.1f}"),
            ("NIFTY's swing, 20 sessions", _pct(r["rvol20"] / 100, 1, False)), ("Signal strength", f"{r['signal_str']:+.2f}"),
            ("NIFTY's 20-session bands", f"{_num(r['lower'])} – {_num(r['upper'])}"),
            ("Earnings yield", _pct(1 / r["NIFTY50_PE"], 2, False) if np.isfinite(r.get("NIFTY50_PE", np.nan)) else "—"),
            ("Dip or top signal", "dip" if r["btd"] else ("top" if r["stt"] else "none"))]
    ui.render_table_panel(pd.DataFrame(rows, columns=["Reading", "Now"]), "breadth-now", context=f"NIFTY · {pd.Timestamp(r['DATE']):%d %b %Y}",
                          show_index=False, label_col="Reading", max_height=460, footer=say.glossary({
        "Breadth": "Rising stocks as a share of those that rose or fell, for every stock in NSE's main (EQ) series, small companies "
                   "included. The 10-session figure weighs recent sessions more.",
        "Smoothed breadth": "Breadth averaged with its own averages over 2 to 21 sessions.",
        "Momentum": "The change in the advance/decline ratio, averaged over up to 5 sessions.",
        "Regime": "Up to one point each for RSI, breadth and NIFTY against its 90-session average: added when strong, taken off when weak.",
        "Long average": "192 closes ending 8 sessions ago.",
        "Big days": "Days up over 1% less days down over 1%, against that count's 50-session average.",
        "Signal strength": "RSI's distance from 50, plus half of NIFTY's distance from its 20-session average in standard deviations. Above zero is strong.",
        "Earnings yield": "One divided by the P/E."}))


@st.fragment
def _oi_tab(dk, P):
    ui.render_section_header("Option Chain", "Where the open options sit, strike by strike. It describes the market and does "
                             "not forecast it.", icon="crosshair")
    sym = _index_picker("desk_sym_oi")
    v = dk.views.get(sym)
    if not v:
        ui.render_empty_state("No option chain", "NSE's options file for this session could not be read.", eyebrow="Gamma & OI")
    else:
        r = _last(P, sym)
        ui.render_kpi_strip([
            dict(label="Spot", value=_num(v["spot"], 2), subtext=f"nearest expiry {pd.Timestamp(v['expiry']):%d %b}"),
            dict(label="Max pain", value=_num(r.get("max_pain")), subtext=_pct(r.get("max_pain_d"), 2) + " from the forward · not a target"),
            dict(label="Call wall", value=_num(r.get("wall_call")), subtext="most open calls, at or above"),
            dict(label="Put wall", value=_num(r.get("wall_put")), subtext="most open puts, at or below"),
            dict(label="Gamma flip", value=_num(r.get("flip")), subtext=_regime(r)[0]),
        ], key=f"oi-kpi-{sym}")
        _oi_chart(v, sym, r)
        _gex_chart(v, sym, r)


@st.fragment
def _vol_tab(dk, P, start):
    ui.render_section_header("Volatility", "How much movement the options price in, and how much there has been.",
                             icon="activity")
    sym = _index_picker("desk_sym_vol")
    h = P[P["symbol"] == sym].sort_values("date")
    r = h.iloc[-1]
    rv = np.log(h["spot"]).diff().rolling(20).std().iloc[-1] * np.sqrt(252)
    ui.render_kpi_strip([
        dict(label="Near IV", value=_pct(r.get("iv_front"), 1, False), subtext=f"{say.count(r.get('front_dte', 0) or 0, 'day')} to expiry"),
        dict(label="30-day IV", value=_pct(r.get("iv_30"), 1, False),
             subtext=f"higher than on {_pct(_pctile(h['iv_30'], r.get('iv_30')), 0, False)} of the last 250 sessions"),
        dict(label="Realised, 20 sessions", value=_pct(rv, 1, False), subtext="how much the index has moved"),
        dict(label="India VIX", value=_num(dk.vix.iloc[-1], 2) if len(dk.vix) else "—",
             subtext=f"higher than on {_pct(_pctile(dk.vix, dk.vix.iloc[-1]), 0, False)} of the last 250 sessions" if len(dk.vix) else "could not be read"),
        dict(label="Priced move", value=f"±{_pct(r.get('straddle'), 2, False)}",
             subtext=f"±{_num(r.get('straddle', np.nan) * r['spot'])} points by {pd.Timestamp(r['front_expiry']):%d %b}"),
    ], key=f"vol-kpi-{sym}")
    _vol_charts(P.assign(rv20=P.groupby("symbol")["spot"].transform(lambda s: np.log(s).diff().rolling(20).std() * np.sqrt(252))),
                dk, sym, start)
    if len(dk.vix):
        vx = dk.vix[dk.vix.index >= start]
        fig = go.Figure(go.Scatter(x=vx.index, y=vx.values, line_color=chart_color("rose")))
        for q, c in ((0.2, "emerald"), (0.8, "amber")):
            fig.add_hline(y=float(dk.vix.tail(250).quantile(q)), line_dash="dot", line_color=chart_color(c))
        fig.update_layout(**chart_layout(height=260, show_legend=False))
        style_axes(fig)
        ui.render_chart_panel(fig, "vix", "India VIX", units="index",
                              footer="A fifth of the last 250 sessions were below the lower dotted line, and a fifth above the upper one.")


@st.fragment
def _fut_tab(P, start):
    ui.render_section_header("Futures and Rollover", "What the futures cost against the index, how much has moved to later "
                             "months, and how much is open.", icon="trending-up")
    sym = _index_picker("desk_sym_fut")
    _futures(P, sym, start)


def render(dk, meta: dict):
    P = dk.panel
    start = pd.Timestamp(meta.get("start") or (dk.asof - pd.Timedelta(days=730)))
    # Panel context lines (universe · date · units) read these, as on the stock pages.
    st.session_state["active_universe"] = "Indices"
    st.session_state["active_timeframe"] = f"{dk.asof:%d %b %Y}"
    n, b = _last(P, "NIFTY"), _last(P, "BANKNIFTY")
    vix = dk.vix.iloc[-1] if len(dk.vix) else np.nan
    ui.render_top_bar(target="INDICES", status_label="No trades", status_tone="neutral",
                      meta_items=[("As of", dk.asof.strftime("%d %b %Y")), ("NIFTY", _num(n.get("spot"), 2)),
                                  ("BANKNIFTY", _num(b.get("spot"), 2)), ("India VIX", _num(vix, 2))])
    notices = [dict(kind="info", title="The desk gives no index trades",
                    body="Every idea for trading NIFTY and BANKNIFTY was tested on 2019 to 2026, and none was good enough to trade (Evidence tab). "
                         "Five are shown on paper, with no money behind them.")]
    notices += [dict(kind="warning", title="About this run", body=html.escape(x)) for x in dk.notes]
    ui.render_notice_rail(notices)
    tabs = st.tabs(["Desk", "Breadth", "Gamma & OI", "Volatility", "Participants", "Futures & Rollover", "Evidence"])
    with tabs[0]:
        ui.render_section_header("NIFTY and BANKNIFTY", "Where each index's options and futures stand at this close. It "
                                 "describes the market and does not forecast it.", icon="compass")
        c1, c2 = st.columns(2, gap="small")
        with c1:
            _index_card(P, "NIFTY", dk)
        with c2:
            _index_card(P, "BANKNIFTY", dk)
        with ui.panel("desk-terms", "What each line means"):
            st.markdown(_terms(*[k for k in TERMS if k != "Term"]), unsafe_allow_html=True)
        ui.render_section_header("On Paper Only", "Ideas that did not pass the test for trading. Shown as each would stand at this "
                                 "close; no result is kept or counted.", icon="eye")
        pp = dk.paper
        if len(pp):
            pp = _index_first(pp, "symbol")
            ui.render_table_panel(pd.DataFrame({
                "Index": pp["symbol"],
                "FII options stance": pp["fii_opt_z"].map(lambda v: f"{v:+.2f}" if v is not None and np.isfinite(v) else "—"),
                "Futures, on paper": [_side(v) for v in pp["fii_side"]],
                "Near IV": pp["iv_front"].map(lambda v: _pct(v, 1, False)),
                "High-IV line": pp["iv_q90"].map(lambda v: _pct(v, 1, False)),
                "Iron condor, on paper": pp["stress"].map(lambda s: "sell" if s else "stand aside"),
            }), "desk-paper", context=f"{dk.asof:%d %b %Y} · on paper only", show_index=False, label_col="Index",
                direction_cols={"Futures, on paper"}, footer=say.glossary({
                    "FII options stance": "How far foreign institutions' index options lean to a rise, in standard deviations from their "
                                          "250-session average. Above zero the paper side is long, otherwise short.",
                    "Iron condor": "Selling a call and a put away from the price, and buying ones further out for safety. On paper it is sold "
                                   "only when near IV is at or above its high line, which nine in ten of the last 250 sessions were below.",
                    **_breadth_side(dk.breadth)}))
        _combined_reads(dk)
        ui.render_section_header("Each Reading Against Its Own Past", "Each reading now, and how many of its last "
                                 "250 sessions it is higher than.", icon="grid")
        rows = []
        for sym in ("NIFTY", "BANKNIFTY"):
            h = P[P["symbol"] == sym].sort_values("date")
            r = h.iloc[-1]
            for nm, col, f in (("Put/call OI", "pcr_oi", lambda v: f"{v:.2f}"), ("30-day IV", "iv_30", lambda v: _pct(v, 1, False)),
                               ("Skew, points", "skew", lambda v: f"{v * 100:+.1f}"), ("Dealer gamma, % of open futures", "gex_dealer", lambda v: _pct(v, 0)),
                               ("Rollover", "rollover", lambda v: _pct(v, 0, False)), ("Term, near IV / 30-day IV", "term", lambda v: f"{v:.2f}")):
                v = r.get(col, np.nan)
                rows.append({"Index": sym, "Reading": nm, "Now": f(v) if np.isfinite(v) else "—",
                             "Higher than": _pct(_pctile(h[col], v), 0, False)})
        ui.render_table_panel(pd.DataFrame(rows), "desk-readings", context=f"{dk.asof:%d %b %Y} · % of the last 250 sessions",
                              show_index=False, label_col="Index", footer=say.glossary({"Term": TERMS["Term"],
                                  "Dealer gamma": "What dealers would trade for a 1% move, as a share of the index futures that are open."}))
    with tabs[1]:
        _breadth(dk, start)
    with tabs[2]:
        _oi_tab(dk, P)
    with tabs[3]:
        _vol_tab(dk, P, start)
    with tabs[4]:
        _participants(dk, start)
    with tabs[5]:
        _fut_tab(P, start)
    with tabs[6]:
        _evidence(dk)
