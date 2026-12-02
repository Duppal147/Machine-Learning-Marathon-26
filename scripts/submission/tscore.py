"""Train-set scores with export rules (development only). usage: tscore.py RUN [RUN ...] [--vote]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowscore as rs, post, vote  # noqa: E402
gold = rs.load('WattBot2026/train_QA.csv')
args = [a for a in sys.argv[1:] if not a.startswith('--')]
runs = [{k: post.clean_row(v) for k, v in rs.load(a if '/' in a else 'documents/runs/' + a).items()} for a in args]
def show(name, p):
    s = rs.scores(gold, p)
    print(f"{name}: n={len(s)} score={sum(v[0] for v in s.values()) / len(s):.4f} wrong={sum(not v[1]['val'] for v in s.values())}")
    return s
for a, p in zip(args, runs): show(a, p)
if '--vote' in sys.argv:
    show('VOTE', vote.vote(runs))
