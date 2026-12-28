"""How the pages say a figure: a count with its noun, a colour only where there is a gain or a loss, a term with its meaning."""
from __future__ import annotations

import html

import numpy as np


def count(n, noun: str, many: str = "") -> str:
    """``1 day``, ``8 days``: a count never stands beside the wrong form of its noun."""
    return f"{int(n):,} {noun if int(n) == 1 else many or noun + 's'}"


def tone(x) -> str:
    """Green for a gain and red for a loss, in rupees or a return; nothing, or nothing known, takes neither."""
    if x is None or not np.isfinite(x) or x == 0:
        return "neutral"
    return "success" if x > 0 else "danger"


def strike(x) -> str:
    """A strike as NSE lists it: 152.5 is not 152."""
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{round(float(x), 2):,.2f}"
    return s.rstrip("0").rstrip(".")


def _sentence(s: str) -> str:
    """A meaning as a sentence, whichever table it came from."""
    s = s[:1].upper() + s[1:]
    return s if s.endswith((".", "?")) else s + "."


def glossary(defs: "dict[str, str]") -> str:
    """``{term: explanation}`` as the definition list at the foot of a panel."""
    import ui.components as ui
    if not defs:
        return ""
    return ('<div class="panel-specs glossary">' + "".join(
        f'<div class="lookback-row"><span class="lbl">{html.escape(str(k))}</span>'
        f'<span class="val">{ui._glue(html.escape(_sentence(str(v))))}</span></div>'
        for k, v in defs.items()) + "</div>")
