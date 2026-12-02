"""Per-question WattBot scores for one or more prediction CSVs against train_QA.csv.

Usage: python scripts/submission/rowscore.py pred1.csv [pred2.csv ...] [--show]
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "WattBot2026"))
import Score  # noqa: E402


def load(path):
    if Path(path).is_dir():
        import glob, json
        rows = [json.load(open(f))["row"] for f in glob.glob(f"{path}/answers/*.json")]
        return {r["id"]: r for r in rows}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def ref_f1(gold, sub):
    return Score.ref_prf(gold, sub)[2]


def row_score(sol, sub):
    bits = Score.row_bits(sol, sub)
    return 0.75 * bits["val"] + 0.20 * ref_f1(sol["ref_id"], sub["ref_id"]) + 0.05 * bits["na"], bits


def scores(gold, pred):
    out = {}
    for qid, sol in gold.items():
        sub = pred.get(qid)
        if sub is None:
            continue
        out[qid] = row_score(sol, sub)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gold = load(Path(__file__).resolve().parents[2] / "WattBot2026/train_QA.csv")
    preds = [load(a) for a in args]
    common = set.intersection(*[set(p) for p in preds]) & set(gold)
    if "--all" not in sys.argv:
        preds = [{k: v for k, v in p.items() if k in common} for p in preds]
    for a, p in zip(args, preds):
        s = scores(gold, p)
        print(f"{a}: n={len(s)} score={sum(v[0] for v in s.values()) / len(s):.4f} "
              f"wrong={sum(not v[1]['val'] for v in s.values())}")
    if "--show" in sys.argv:
        s = scores(gold, preds[0])
        for qid, (sc, bits) in sorted(s.items(), key=lambda kv: kv[1][0]):
            if sc > 0.999:
                continue
            g, p = gold[qid], preds[0][qid]
            print(f"{qid} {sc:.2f} val={'ok' if bits['val'] else 'X'} | gold={g['answer_value']!r} "
                  f"{g['ref_id']} | got={p['answer_value']!r} {p['ref_id']}")


if __name__ == "__main__":
    main()
