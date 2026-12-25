"""The shipped track record is the engine's own: every session since 2025 recomputed from the shipped bundle.
Run: PYTHONPATH=. python scripts/audit/track.py"""
import sys, warnings; warnings.filterwarnings('ignore')
import pandas as pd
from vaaydo import book as B, health as H
F, inp, sc, st, ban = H._bundle()
R = B.simulate(sc[['date', 'symbol', 'score']], B.Prices(F), enter=0.05, stay=0.15, stops=st, stop_mult=1.5, trail=True,
               ban_after_stop=True, fno_ban=ban)
T = pd.read_parquet(H.TRACK); T.index = pd.to_datetime(T.index)
off = H.disagreement(T, R)
print(f'sessions checked {int((T.index >= H.CHECK_FROM).sum())}, differing by more than 1 bp: {len(off)}')
print(off.sort_values(ascending=False).head(10).to_string() if len(off) else '')
sys.exit(1 if len(off) else 0)
