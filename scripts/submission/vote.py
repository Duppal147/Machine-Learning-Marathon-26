"""Majority vote over prediction sets.

usage: vote.py out.csv run1 run2 ... [--refs=union|majority|first] [--gold=train_QA.csv]
--gold scores the vote against an answer key (development only; never pass it when building a test submission).
"""
import sys, json, csv, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowscore as rs, post  # noqa: E402
sys.path.insert(0, str(ROOT / "WattBot2026"))
import Score  # noqa: E402

def key(v, unit=''):
    s = v.strip()
    bare = Score.strip_unit_echo(s, unit) if unit else s
    if bare and bare != s:
        try: return ('n', round(float(bare), 6))
        except ValueError: pass
    try: return ('n', round(float(s), 6))
    except ValueError: pass
    l = Score.parse_listish(s)
    if l is not None: return ('l', tuple(sorted(map(str, l))))
    return ('t', Score.canon_text(s))

def vote(runs, refs_mode='majority'):
    ids = set.union(*[set(r) for r in runs])
    out = {}
    for q in ids:
        rows = [post.clean_row(r[q]) for r in runs if q in r]
        c = collections.Counter(key(x['answer_value'], x.get('answer_unit','')) for x in rows)
        best = max(c.values())
        # first run whose answer has the top count
        win = next(x for x in rows if c[key(x['answer_value'], x.get('answer_unit',''))] == best)
        row = dict(win)
        if refs_mode != 'first' and win['answer_value'] != 'is_blank':
            agree = [x for x in rows if key(x['answer_value'], x.get('answer_unit','')) == key(win['answer_value'], win.get('answer_unit',''))]
            cnt = collections.Counter(r for x in agree for r in json.loads(x['ref_id']))
            if refs_mode == 'union': keep = list(cnt)
            else: keep = [r for r, n in cnt.items() if n * 2 > len(agree)] or list(json.loads(win['ref_id']))
            row['ref_id'] = json.dumps(keep)
        out[q] = row
    return out

def tf_one_ref(out, runs):
    """True/False answers are keyed to the one document making the claim: keep the ref most agreeing runs cite."""
    res = {}
    for q, row in out.items():
        keep = json.loads(row['ref_id']) if row['answer_value'] != 'is_blank' else []
        if row['question'].lower().startswith('true or false') and len(keep) > 1:
            k = key(row['answer_value'], row.get('answer_unit', ''))
            agree = [post.clean_row(r[q]) for r in runs if q in r]
            cnt = collections.Counter(x for a in agree if key(a['answer_value'], a.get('answer_unit', '')) == k
                                      for x in json.loads(a['ref_id']))
            row = dict(row)
            row['ref_id'] = json.dumps([max(keep, key=lambda x: (cnt[x], -keep.index(x)))])
        res[q] = row
    return res

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    mode = next((a.split('=')[1] for a in sys.argv if a.startswith('--refs=')), 'majority')
    runs = [rs.load(a) for a in args[1:]]
    out = vote(runs, mode)
    gold_path = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--gold=')), None)
    s = rs.scores(rs.load(gold_path), out) if gold_path else {}
    if s: print('vote score', round(sum(v[0] for v in s.values()) / len(s), 4), 'n', len(s), 'wrong', sum(not v[1]['val'] for v in s.values()))
    if args[0] != '-':
        cols = ["id", "question", "answer", "answer_value", "answer_unit", "ref_id", "ref_url", "supporting_materials", "explanation"]
        for q in out:  # keep ref_url aligned with the voted ref_id set when refs were changed
            if out[q]['answer_value'] != 'is_blank':
                urlmap = {}
                for r in runs:
                    if q not in r: continue
                    try:
                        for a, b in zip(json.loads(r[q]['ref_id']), json.loads(r[q]['ref_url'])): urlmap[a] = b
                    except Exception: pass
                out[q]['ref_url'] = json.dumps([urlmap[x] for x in json.loads(out[q]['ref_id']) if x in urlmap])
        with open(args[0], 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(out[q] for q in sorted(out))
