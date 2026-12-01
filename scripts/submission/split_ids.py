"""Write the ids whose runs disagree (top answer share below --share) to OUT.
usage: split_ids.py OUT --share 0.75 RUN [RUN ...]"""
import collections
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import post, rowscore as rs, vote  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith('--')]
share = float(sys.argv[sys.argv.index('--share') + 1]) if '--share' in sys.argv else 0.75
args = [a for a in args if a != str(share)]
out, names = args[0], args[1:]
runs = [rs.load(n if '/' in n else 'documents/runs/' + n) for n in names]
ids = []
for q in sorted(set().union(*runs)):
    rows = [post.clean_row(r[q]) for r in runs if q in r]
    c = collections.Counter(vote.key(x['answer_value'], x.get('answer_unit', '')) for x in rows)
    if c.most_common(1)[0][1] / len(rows) < share or len(rows) < len(runs):
        ids.append(q)
open(out, 'w').write('\n'.join(ids))
print(len(ids), 'split ids ->', out)
