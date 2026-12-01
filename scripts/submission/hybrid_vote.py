"""Vote where questions that the new runs answered with a direct figure reading use only the new runs.

usage: hybrid_vote.py OUT.csv [--readvote] [--numtol] [--gold FILE] --new RUN [RUN ...] [--rescue RUN] --old RUN [RUN ...]
RUN is a run directory or a name under documents/runs. --gold scores the result against an answer key
(development only; a test submission is built without it, so the submission path never reads train_QA.csv).
A question uses the new runs alone when most of them carry figure_reads (old runs never saw the image);
every other question is voted over new + old runs, new first (ties go to the new config).
"""
import csv
import glob
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collections, post, rowscore as rs, vote  # noqa: E402

argv = [a for a in sys.argv[1:] if a not in ('--readvote', '--numtol')]
readvote = '--readvote' in sys.argv  # figure questions: vote only over runs that actually read the image
numtol = '--numtol' in sys.argv  # numbers within the scorer's 0.1% tolerance count as one answer
gold_path = None
if '--gold' in argv:
    gold_path = argv[argv.index('--gold') + 1]
    argv = argv[:argv.index('--gold')] + argv[argv.index('--gold') + 2:]
out = argv[0]
rescue = argv[argv.index('--rescue') + 1] if '--rescue' in argv else None
if rescue:
    argv = argv[:argv.index('--rescue')] + argv[argv.index('--rescue') + 2:]
new = argv[argv.index('--new') + 1:argv.index('--old')]
old = argv[argv.index('--old') + 1:]
path = lambda n: n if '/' in n else 'documents/runs/' + n
new_runs = [rs.load(path(n)) for n in new]
old_runs = [rs.load(path(n)) for n in old]
reads, readers = {}, collections.defaultdict(list)
for n, run in zip(new, new_runs):
    for f in glob.glob(path(n) + '/answers/*.json'):
        r = json.load(open(f))
        reads.setdefault(r['question']['id'], []).append(bool(r.get('figure_reads')))
        if r.get('figure_reads'):
            readers[r['question']['id']].append(run)
fig = {q for q, v in reads.items() if sum(v) * 2 > len(v)}
a = vote.vote(new_runs)
b = vote.vote(new_runs + old_runs)


def majority(q):
    """True when the new runs' winning answer has more than half of their votes for q."""
    rows = [post.clean_row(r[q]) for r in new_runs if q in r]
    c = collections.Counter(vote.key(x['answer_value'], x.get('answer_unit', '')) for x in rows)
    return c.most_common(1)[0][1] * 2 > len(rows)


res = {q: (a[q] if q in fig and q in a and majority(q) else b[q]) for q in b}
if readvote:
    for q, rr in readers.items():
        if len(rr) < 2:
            continue
        rows = [post.clean_row(r[q]) for r in rr]
        c = collections.Counter(vote.key(x['answer_value'], x.get('answer_unit', '')) for x in rows)
        k, n = c.most_common(1)[0]
        if n * 2 > len(rows) and vote.key(res[q]['answer_value'], res[q].get('answer_unit', '')) != k:
            print('readvote', q, res[q]['answer_value'], '->', vote.vote(rr)[q]['answer_value'], dict(c))
            res[q] = vote.vote(rr)[q]
# a blank that relaxed figure re-reads answered: majority over every rescued reading (new runs + rescue run)
rescued = collections.defaultdict(list)
for n in new + ([rescue] if rescue else []):
    for f in glob.glob(path(n) + '/answers/*.json'):
        r = json.load(open(f))
        if r.get('figure_rescue') and r['row']['answer_value'] != 'is_blank':
            rescued[r['question']['id']].append(post.clean_row(r['row']))
for q, rows in rescued.items():
    if res[q]['answer_value'] == 'is_blank':
        c = collections.Counter(vote.key(x['answer_value'], x.get('answer_unit', '')) for x in rows)
        res[q] = next(x for x in rows if c[vote.key(x['answer_value'], x.get('answer_unit', ''))] == max(c.values()))
        print('rescued', q, res[q]['answer_value'], dict(c))
if numtol:
    # the scorer accepts any value within 0.1%, so 16.77 / 16.774 / 16.7739 are one answer: count support that way
    for q in res:
        pool = readers[q] if readvote and q in readers and len(readers[q]) >= 2 else (
            new_runs if q in fig and q in a and majority(q) else new_runs + old_runs)
        rows = [post.clean_row(r[q]) for r in pool if q in r]
        nums = []
        for x in rows:
            try: nums.append((float(x['answer_value']), x))
            except ValueError: pass
        if not nums:
            continue
        near = lambda u, v: abs(u - v) <= 1e-3 * max(abs(u), abs(v)) + 1e-12
        sup = lambda v: sum(near(v, u) for u, _ in nums)
        try: cur = float(res[q]['answer_value'])
        except ValueError: cur = None
        cur_sup = sup(cur) if cur is not None else sum(x['answer_value'] == res[q]['answer_value'] for x in rows)
        best = max(nums, key=lambda t: (sup(t[0]), collections.Counter(u for u, _ in nums)[t[0]]))
        if cur is not None and cur_sup and sup(best[0]) > cur_sup and not near(cur, best[0]):
            agree = [x for u, x in nums if near(u, best[0])]
            top = collections.Counter(x['answer_value'] for x in agree).most_common(1)[0][0]
            win = dict(next(x for x in agree if x['answer_value'] == top))
            cnt = collections.Counter(r for x in agree for r in json.loads(x['ref_id']))
            win['ref_id'] = json.dumps([r for r, n in cnt.items() if n * 2 > len(agree)] or json.loads(win['ref_id']))
            print('numtol', q, res[q]['answer_value'], '->', win['answer_value'], 'support', cur_sup, '->', sup(best[0]))
            res[q] = win
res = vote.tf_one_ref(res, new_runs + old_runs)
s = rs.scores(rs.load(gold_path), res) if gold_path else {}
if s:
    print('score', round(sum(v[0] for v in s.values()) / len(s), 4), 'wrong', sum(not v[1]['val'] for v in s.values()))
print('figure-read questions', len(fig), '; differ from all-run vote:',
      sorted(q for q in fig if q in a and vote.key(a[q]['answer_value']) != vote.key(b[q]['answer_value'])))
runs = new_runs + old_runs
for q in res:  # keep ref_url aligned with the voted ref_id set
    if res[q]['answer_value'] != 'is_blank':
        urlmap = {}
        for r in runs:
            if q in r:
                try:
                    urlmap.update(zip(json.loads(r[q]['ref_id']), json.loads(r[q]['ref_url'])))
                except Exception:
                    pass
        res[q]['ref_url'] = json.dumps([urlmap[x] for x in json.loads(res[q]['ref_id']) if x in urlmap])
if out != '-':
    cols = ["id", "question", "answer", "answer_value", "answer_unit", "ref_id", "ref_url", "supporting_materials", "explanation"]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(res[q] for q in sorted(res))
