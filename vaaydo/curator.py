"""
One run of the screener, for any session since the bundle starts.

    run(asof) -> Run        every F&O stock's state and readings, the model book with
                            leg-by-leg history, closed trades, and the day's option contracts

States, per stock, at the close of `asof`:
    ▲ NEW / ▼ NEW     the score entered the top / bottom 5% today: enter at the next open
    LONG / SHORT      held (since the signal date shown)
    EXIT              leaves the book at the next open (signal left the band, or stop)
    STOPPED           stopped out; out until its signal leaves the band
    READY ▲ / ▼       in the 5–15% band and moving toward an entry
    —                 nothing
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import banlist, bundle, ledger as LG, renames as RN, session, signal
from .data import bhavcopy
from .logger_config import console
from .simulate import futures_cost

STATE_ORDER = {"▲ NEW": 0, "▼ NEW": 1, "EXIT": 2, "LONG": 3, "SHORT": 4, "STOPPED": 5, "READY ▲": 6, "READY ▼": 7, "—": 8}


@dataclass
class Run:
    asof: pd.Timestamp
    screen: pd.DataFrame          # one row per F&O stock
    positions: pd.DataFrame       # one row per open / exiting position (model book)
    legs: pd.DataFrame            # one row per contract leg of every position shown
    trades: pd.DataFrame          # closed trades since the bundle start
    contracts: pd.DataFrame       # the day's option contracts with their flow
    scores: pd.DataFrame
    market: object
    daily: dict
    ratios: dict
    dates: list
    notes: list = field(default_factory=list)
    ban: frozenset = frozenset()
    ban_next: tuple = (None, None)
    renames: dict = field(default_factory=dict)   # new symbol -> (old symbol, last session under the old name)
    levels: str = ""                              # where the newest Pragyam levels came from


def _sessions_up_to(asof: date | None) -> list[date]:
    """Make sure the six sessions up to `asof` (or the latest) are on disk."""
    if asof is None:
        return session.recent_sessions(6)
    s = __import__("requests").Session()
    got, d = [], asof
    while len(got) < 6 and (asof - d).days < 30:
        if d.weekday() < 5 and bhavcopy.fetch_day(d, s) is not None:
            got.append(d)
        d -= timedelta(days=1)
    return sorted(got)


def _events(ren: dict, A: pd.Timestamp, notes: list):
    """Corporate events (vaaydo/corporate.py): the shipped list, plus any in sessions newer than the bundle, read
    from their own bhavcopies against the bundle's last session."""
    from . import corporate as C
    out = C.load(ren)
    try:
        end = pd.to_datetime(pd.read_parquet(bundle.FUT, columns=["date"])["date"]).max()
        newer = [d for d in bhavcopy.available_days() if end < pd.Timestamp(d) <= A]
        if newer:
            prev = end.date() if bhavcopy.fetch_day(end.date()) is not None else None    # a fresh server has only the new files
            ev = C.detect(newer, bhavcopy.load_day, prev=prev)
            out = out.merged(C.to_events(ev, ren))
            if prev is None:
                notes.append(f"Splits, bonuses and demergers on {newer[0]:%d %b} were not checked, because NSE's file for {end:%d %b} "
                             "could not be read. An entry price or stop from before that day may be out of scale.")
            for x in C.unexplained(ev).itertuples():
                notes.append(f"{x.symbol}: NSE changed its option strikes on {x.date:%d %b} in a way VAAYDO does not recognise. "
                             "Check NSE's circular before acting on it.")
    except Exception as e:
        console.event("source", "failed", "corporate events", why=f"{type(e).__name__}: {e}", instead="the shipped list")
        notes.append("Splits, bonuses and demergers since the stored history were not checked. An entry price or stop may be out of scale.")
    return out


def _bundle_futures(last_needed: pd.Timestamp) -> pd.DataFrame:
    F = pd.read_parquet(bundle.FUT)
    F["date"] = pd.to_datetime(F["date"])
    end = F["date"].max()
    if last_needed > end:
        extra = [d for d in bhavcopy.available_days() if end < pd.Timestamp(d) <= last_needed]
        if extra:
            F = pd.concat([F, bundle.futures_rows(extra)], ignore_index=True)
    return F[F["date"] <= last_needed]


def _bundle_pragyam(symbols, asof: pd.Timestamp, events=None, ren: dict | None = None) -> tuple[pd.DataFrame, str, bool]:
    """Pragyam levels to `asof`: the bundle's, and for sessions after it, computed from the shipped
    price history plus NSE's own bars for those sessions (Yahoo only if the shipped history is
    missing). `symbols`: the stocks that need a level (in F&O at `asof`).
    Returns (levels, a line saying where the newest levels came from, whether that line is a warning)."""
    from .data import history
    P = pd.read_parquet(bundle.PRG)
    P["date"] = pd.to_datetime(P["date"])
    end = P["date"].max()
    if end >= asof:
        return P[P["date"] <= asof], f"through {asof:%d %b %Y} from the bundle", False
    want = sorted(symbols)
    how = "shipped price history + NSE bars"
    try:
        if bundle.HIST.exists():
            h = bundle.extended_history(want, asof, events, ren)
        else:
            h, how = history.load(want, until=asof), "Yahoo history + NSE bars"
        newp = bundle.pragyam_rows(want, end + pd.Timedelta(days=1), until=asof, history_df=h, events=events)
        err = ""
    except Exception as e:                       # never lose the run: the last level carries (within 5 sessions)
        newp, err = pd.DataFrame(), f"{type(e).__name__}: {e}"
    if len(newp):
        P = pd.concat([P, newp], ignore_index=True)
    got = set(newp.loc[pd.to_datetime(newp["date"]) == asof, "symbol"]) if len(newp) else set()
    lost = sorted(set(want) - got)
    if not lost:
        return P[P["date"] <= asof], f"bundle to {end:%d %b}, {asof:%d %b} computed ({how})", False
    head = (f"{asof:%d %b %Y} levels could not be computed ({err or 'no price bar'})" if not got else
            f"{asof:%d %b %Y} levels missing for {len(lost)} of {len(want)} stocks ({', '.join(lost[:8])}"
            f"{' …' if len(lost) > 8 else ''})")
    return P[P["date"] <= asof], f"{head}: a new position in {'them' if got else 'any stock'} takes its stop from the {end:%d %b} level" \
        + (", and their 10-session range is blank" if got else ""), True


def _trade_rupees(p: LG.Position, cost: float) -> float:
    """Rupee P&L of the position across its legs, after costs (cost charged on each leg's entry value)."""
    tot = 0.0
    for l in p.legs:
        if l.exit_px is None or not np.isfinite(l.exit_px) or not np.isfinite(l.entry_px):
            return np.nan
        e = l.entry_px * l.adj
        tot += p.side * (l.exit_px - e) * l.lot - cost * e * l.lot
    return tot


def _trade_return(p: LG.Position, cost: float) -> float:
    r = 1.0
    for l in p.legs:
        if l.exit_px is None or not np.isfinite(l.exit_px) or not np.isfinite(l.entry_px):
            return np.nan
        r *= 1 + p.side * (l.exit_px / (l.entry_px * l.adj) - 1) - cost
    return r - 1


def run(asof: date | None = None, progress=None) -> Run:
    notes = []
    say = progress or (lambda pct, label: None)
    say(5, "fetching nse files")
    days = _sessions_up_to(asof)
    if not days:
        raise RuntimeError("No NSE F&O file found for that date or the 30 days before it.")
    A = pd.Timestamp(days[-1])
    F = _bundle_futures(A)
    ren = RN.detect(F)                      # symbol renames: one continuous identity everywhere
    ren_last = {new: (old, pd.Timestamp(F.loc[F["symbol"] == old, "date"].max())) for old, new in ren.items()}
    F = RN.apply(F, ren, keys=("date", "expiry"))
    say(25, "scoring positioning")
    sc = signal.scores(RN.apply(signal.extend_inputs(days), ren))
    sc = sc[sc["date"] <= A]
    daily: dict = {}
    signal.replay(sc, daily=daily)
    ev = _events(ren, A, notes)
    M = LG.Market(F, events=ev)
    cal = set(M.cal)
    dates = [d for d in sorted(daily) if d in cal]
    say(40, "pragyam levels")
    live = set(F.loc[F["date"] == A, "symbol"])          # in F&O today (current names): the only ones that need a level
    P, levels_from, levels_warn = _bundle_pragyam(live, A, ev, ren)
    P = RN.apply(P, ren)
    if levels_warn:
        notes.append("Stop levels: " + levels_from + ".")
        console.warning(levels_from)
    ratios = {}
    med = P.groupby("date")[["stopL_r", "stopS_r"]].median()
    ratios[("*", 1)], ratios[("*", -1)] = med["stopL_r"], med["stopS_r"]   # fallback: the day's median distance
    for s, g in P.groupby("symbol"):
        g = g.set_index("date")
        # a missing day's level falls back to the last one within 5 sessions (never a position without a stop)
        ratios[(s, 1)], ratios[(s, -1)] = g["stopL_r"].ffill(limit=5), g["stopS_r"].ffill(limit=5)
    say(50, "checking the F&O ban list")
    try:
        ban, unread = banlist.live(dates)
        if unread:
            notes.append(f"NSE's F&O ban list could not be read for {', '.join(f'{d:%d %b}' for d in unread)}. An entry or roll "
                         "shown for that day may not have been allowed.")
        ban = frozenset((d, ren.get(x, x)) for d, x in ban)
        nb_date, nb = banlist.next_session(A) if asof is None or pd.Timestamp(asof) >= A else (None, None)
    except Exception as e:
        console.event("source", "failed", "F&O ban list", why=f"{type(e).__name__}: {e}", instead="the shipped sessions")
        ban, nb_date, nb = frozenset((d, ren.get(x, x)) for d, x in banlist.banned()), None, None
        notes.append("NSE's F&O ban list for the newest sessions could not be read. Check that a stock is not in the ban before you place an order.")
    say(55, "replaying the book")
    led = LG.replay(M, dates, daily, ratios, fno_ban=ban)
    if nb:
        for s_, (act, why) in list(led.decisions.items()):
            if act == "ENTER" and s_ in nb:
                led.decisions[s_] = ("ENTER", f"in the F&O ban on {nb_date:%d %b}: do not place it until the ban lifts")

    say(70, "reading option flow")
    # ── per-stock screen ──
    last = sc[sc["date"] == A].set_index("symbol")
    earlier = sorted(sc.loc[sc["date"] < A, "date"].unique())
    prev5 = sc[sc["date"] == earlier[-5]].set_index("symbol")["pct"] if len(earlier) >= 5 else pd.Series(dtype=float)
    plast = P[P["date"] == P["date"].max()].set_index("symbol")
    from .features import day_features
    from . import flowscan as FS
    feats = day_features(A.date()).set_index("symbol")
    try:
        prev_day = [d for d in bhavcopy.available_days() if d < A.date()][-1]
        cf = FS.contract_flow(*[RN.apply(FS._load(x, False), ren, keys=()) for x in (A.date(), prev_day)])
        uf = FS.underlying_flow(cf).set_index("symbol")
    except Exception as e:
        cf, uf = pd.DataFrame(), pd.DataFrame()
        console.event("source", "failed", "option flow", why=f"{type(e).__name__}: {e}", instead="no option flow")
        notes.append("NSE's option files for this session and the one before could not be compared, so the Flow and Contracts tabs "
                     "have no option figures.")
    fc = session.futures_context(days).set_index("symbol")
    dl = session.delivery(A.date()).set_index("symbol")
    try:
        sect = pd.read_parquet(bundle.SECT).set_index("symbol")
    except Exception as e:
        console.event("source", "failed", "sector map", why=f"{type(e).__name__}: {e}", instead="no industries")
        sect = pd.DataFrame(columns=["name", "industry"])

    def g(row, key):
        try:
            v = row.get(key, np.nan)
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    rows = []
    done = {id(p) for p, _, d in led.closed if d == A and p.legs and p.legs[-1].exit_date is not None}
    for p, why, d in led.closed:
        if id(p) in done:                        # closed at tonight's close by NSE or the calendar: nothing to order
            again = led.decisions.get(p.symbol, ("",))[0] == "ENTER"
            notes.append(f"{p.symbol} {'long' if p.side > 0 else 'short'} closed at ₹{p.legs[-1].exit_px:,.2f} tonight: {why}. "
                         "No exit order is needed" + ("; its signal still holds, so it is a new entry in the new contract." if again else "."))
    exiting = {p.symbol for p, _, d in led.closed if d == A}
    for s in sorted(set(last.index) | set(led.held) | exiting):
        pct = g(last.loc[s], "pct") if s in last.index else np.nan
        d5 = pct - float(prev5[s]) if s in prev5.index and np.isfinite(pct) else np.nan
        dec = led.decisions.get(s, (None, ""))
        p = led.held.get(s)
        if dec[0] == "ENTER":
            state = "▲ NEW" if p.side > 0 else "▼ NEW"
        elif dec[0] == "EXIT":
            state = "EXIT"
        elif p is not None:
            state = "LONG" if p.side > 0 else "SHORT"
        elif s in led.banned:
            state = "STOPPED"
        elif np.isfinite(pct) and 1 - signal.STAY < pct <= 1 - signal.ENTER and np.isfinite(d5) and d5 > 0:
            state = "READY ▲"
        elif np.isfinite(pct) and signal.ENTER < pct <= signal.STAY and np.isfinite(d5) and d5 < 0:
            state = "READY ▼"
        else:
            state = "—"
        fe = feats.loc[s] if s in feats.index else pd.Series(dtype=float)
        u = uf.loc[s] if len(uf) and s in uf.index else pd.Series(dtype=float)
        c = fc.loc[s] if s in fc.index else pd.Series(dtype=float)
        pr = plast.loc[s] if s in plast.index else pd.Series(dtype=float)
        dv = dl.loc[s] if s in dl.index else pd.Series(dtype=float)
        fwd = g(fe, "fwd")
        reg = g(pr, "reg")
        rows.append(dict(
            symbol=s, name=sect["name"].get(s, "") if len(sect) else "", industry=sect["industry"].get(s, "—") if len(sect) else "—",
            state=state, why=dec[1], score=pct, score_chg5=d5, opi_today=g(last.loc[s], "opi_pct") if s in last.index else np.nan,
            to_entry=(1 - signal.ENTER - pct) if np.isfinite(pct) and pct >= 0.5 else ((pct - signal.ENTER) if np.isfinite(pct) else np.nan),
            spot=g(fe, "spot"), fut=g(fe, "fut_close"), atm_iv=g(fe, "atm_iv"), pcr_vol=g(fe, "pcr_vol"), pcr_oi=g(fe, "pcr_oi"),
            skew=g(fe, "skew"), cskew=g(fe, "cskew"), cpiv=g(fe, "cpiv"), term=g(fe, "term"),
            event=bool(np.isfinite(g(fe, "term")) and g(fe, "term") > 1.08),
            wall_put=fwd * np.exp(g(fe, "wall_put_d")), wall_call=fwd * np.exp(g(fe, "wall_call_d")),
            max_pain=fwd * np.exp(g(fe, "max_pain_d")), basis=g(fe, "basis"),
            fut_ret1=g(c, "fut_ret1"), fut_oi1=g(c, "fut_oi1"), fut_ret5=g(c, "fut_ret5"), fut_oi5=g(c, "fut_oi5"),
            build1=c.get("build1", None), build5=c.get("build5", None),
            buyer_tilt=g(u, "buyer_tilt"), writer_tilt=g(u, "writer_tilt"), unusual_tilt=g(u, "unusual_tilt"), surge_tilt=g(u, "surge_tilt"),
            deliv_pct=g(dv, "deliv_pct"), risk_regime={0: "calm", 1: "normal", 2: "stressed"}.get(int(reg)) if np.isfinite(reg) else None,
            trend=g(pr, "trend"), range_lo_r=g(pr, "lo_r"), range_hi_r=g(pr, "up_r")))
    screen = pd.DataFrame(rows)
    screen["o"] = screen["state"].map(STATE_ORDER)
    screen = screen.sort_values(["o", "score"], ascending=[True, False]).drop(columns="o").reset_index(drop=True)

    say(90, "assembling the screen")
    positions, legs = _positions(M, led, A, screen)
    cost = futures_cost()
    trades = []
    for p, why, d in led.closed:
        if not p.legs or p.legs[-1].exit_date is None:            # an exit decided tonight is still an order
            continue
        trades.append(dict(symbol=p.symbol, side="LONG" if p.side > 0 else "SHORT", signal=p.signal.date(),
                           entry=p.legs[0].entry_date.date(), entry_px=p.legs[0].entry_px,
                           entry_contract=p.legs[0].contract.date(),
                           exit=p.legs[-1].exit_date.date(), exit_px=p.legs[-1].exit_px,
                           exit_contract=p.legs[-1].contract.date(), legs=len(p.legs), why=why,
                           sessions=int(((M.cal >= p.legs[0].entry_date) & (M.cal <= p.legs[-1].exit_date)).sum()),
                           ret=_trade_return(p, cost), pnl_rs=_trade_rupees(p, cost),
                           qty=p.legs[0].lot))
    stopped = {}
    for p, why, d in led.closed:
        if "stop" in why and p.symbol in led.banned:
            stopped[p.symbol] = dict(side="LONG" if p.side > 0 else "SHORT", stopped_on=d.date())
    screen["stopped_side"] = screen["symbol"].map(lambda x: stopped.get(x, {}).get("side"))
    screen["stopped_on"] = screen["symbol"].map(lambda x: stopped.get(x, {}).get("stopped_on"))
    return Run(A, screen, positions, legs, pd.DataFrame(trades), cf, sc, M, daily, ratios, dates, notes, ban, (nb_date, nb), ren_last, levels=levels_from)


def _roll_plan(M, A, s, contract) -> tuple:
    """(roll date, what happens): the close at which this contract is rolled (3 sessions before
    expiry), known in advance from the calendar, and whether a later contract is listed today."""
    if contract is None:
        return None, ""
    left = M.cal_pos.get(pd.Timestamp(contract), None)
    if left is None:
        return None, ""
    left -= M.cal_pos.get(A, 0)
    k = left - M.roll_before
    if 0 <= k and M.cal_pos[A] + k < len(M.cal):
        when = M.cal[M.cal_pos[A] + k]
    else:
        from .nse_calendar import holidays, session_offset
        when = session_offset(A, max(k, 0), holidays(M.contracts_on.get((A, s), []))) if k > 0 else A
    later = sorted(e for e in M.contracts_on.get((A, s), []) if e > pd.Timestamp(contract))
    what = f"roll to FUT {later[0]:%d %b %y}" if later else "close: no later contract listed (leaving F&O?)"
    return when, what


def _roll_qty(M, A, s, contract):
    later = sorted(e for e in M.contracts_on.get((A, s), []) if e > pd.Timestamp(contract)) if contract is not None else []
    return int(M.lot.get((A, s, later[0]), 0) or 0) if later else 0


def _positions(M, led, A, screen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scr = screen.set_index("symbol")
    rows, legrows = [], []
    items = [(s, p, "ENTER" if led.decisions.get(s, ("",))[0] == "ENTER" else "HOLD", "") for s, p in led.held.items()]
    # exits decided tonight fill at the next open; a position already closed tonight is not an order
    items += [(p.symbol, p, "EXIT", why) for p, why, d in led.closed if d == A and p.legs and p.legs[-1].exit_date is None]
    for s, p, action, why in items:
        first_contract = first_px = first_adj = leg_since = leg_px = None
        if action == "ENTER":
            contract = M.fill_contract.get((A, s), M.active.get((A, s)))
            last = M.px(A, s, contract) if contract is not None else np.nan
            lot = int(M.lot.get((A, s, contract), 0) or 0) if contract is not None else 0
            stop = last * p.k if (p.k and np.isfinite(last)) else np.nan     # from today's close
            entry_px, entry_date, realised, open_pnl, total, pnl_pct = np.nan, None, np.nan, np.nan, np.nan, np.nan
            first_contract = contract
        else:
            leg = p.leg
            contract, lot = leg.contract, leg.lot
            last = M.px(A, s, leg.contract)
            stop = p.stop if p.stop is not None else np.nan
            entry_px, entry_date = p.legs[0].entry_px * p.legs[0].adj, p.legs[0].entry_date
            # what was actually traded: the first fill's contract and exchange price (before any
            # corporate-action factor), and the current leg's contract, start and price
            first_contract, first_px, first_adj = p.legs[0].contract, p.legs[0].entry_px, p.legs[0].adj
            leg_since, leg_px = leg.entry_date, leg.entry_px
            realised = p.realised()
            open_pnl = p.side * (last - leg.entry_px * leg.adj) * lot if np.isfinite(last) else np.nan
            total = realised + (open_pnl if np.isfinite(open_pnl) else 0.0)
            # compounded return across legs, the backtest's own measure (before charges)
            g = 1.0
            for i, l in enumerate(p.legs):
                xp = l.exit_px if l.exit_px is not None else last
                if xp is None or not np.isfinite(xp):
                    g = np.nan
                    break
                g *= 1 + p.side * (xp / (l.entry_px * l.adj) - 1)
            pnl_pct = g - 1
            for i, l in enumerate(p.legs):
                xp = l.exit_px if l.exit_px is not None else None
                legrows.append(dict(symbol=s, side="LONG" if p.side > 0 else "SHORT", leg=i + 1, contract=l.contract.date(),
                                    entry_date=l.entry_date.date(), entry_px=l.entry_px * l.adj, fill_px=l.entry_px,
                                    adj=l.adj, lot=l.lot,
                                    exit_date=l.exit_date.date() if l.exit_date is not None else None, exit_px=xp,
                                    status=l.exit_why or ("open" if i == len(p.legs) - 1 else ""),
                                    pnl=p.side * ((xp if xp is not None else last) - l.entry_px * l.adj) * l.lot,
                                    adjusted=l.adj != 1.0))
        sr = scr.loc[s] if s in scr.index else pd.Series(dtype=float)
        risk = abs(last - stop) * lot if (np.isfinite(stop) and np.isfinite(last)) else np.nan
        roll_on, roll_what = _roll_plan(M, A, s, contract) if action != "EXIT" else (None, "")
        rows.append(dict(
            action=action, symbol=s, side="LONG" if p.side > 0 else "SHORT", signal=p.signal.date(),
            contract=pd.Timestamp(contract).date() if contract is not None else None, lot=lot, legs=max(len(p.legs), 1),
            entry_date=entry_date.date() if entry_date is not None else None, entry_px=entry_px, last=last,
            realised=realised, open_pnl=open_pnl, pnl=total, pnl_pct=pnl_pct,
            stop=stop, stop_from_last=(stop / last - 1) if np.isfinite(stop) and np.isfinite(last) and last else np.nan,
            risk_to_stop=risk, range_lo=last * sr.get("range_lo_r", np.nan), range_hi=last * sr.get("range_hi_r", np.nan),
            notional=last * lot if np.isfinite(last) else np.nan, why=why or (sr.get("why") or ""),
            first_contract=pd.Timestamp(first_contract).date() if first_contract is not None else None,
            first_px=first_px, first_adj=first_adj,
            leg_since=leg_since.date() if leg_since is not None else None, leg_px=leg_px,
            roll_on=roll_on.date() if roll_on is not None else None, roll_what=roll_what,
            lot_now=int(M.lot.get((A, s, contract), 0) or 0) if contract is not None else 0,   # the exchange's lot today
            roll_qty=_roll_qty(M, A, s, contract) if roll_on is not None else 0,               # the next contract's lot
            industry=sr.get("industry", "—"), score=sr.get("score", np.nan)))
    pos = pd.DataFrame(rows)
    if len(pos):
        pos["o"] = pos["action"].map({"EXIT": 0, "ENTER": 1, "HOLD": 2})
        pos = pos.sort_values(["o", "side", "symbol"]).drop(columns="o").reset_index(drop=True)
    return pos, pd.DataFrame(legrows)
