#!/usr/bin/env python3
"""Resolve split votes: show the model each distinct candidate answer with its evidence and ask
which one the passages support (universal self-consistency). Unanimous or near-unanimous
questions keep the majority answer.

usage: judge.py OUT_DIR --min-share 0.75 RUN_DIR [RUN_DIR ...]
Writes OUT_DIR/answers/<id>.json records ({"row": ...}) for every question.
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "documents/exp"))
from wattbot import generation  # noqa: E402
from wattbot.embeddings import create_embedding_client  # noqa: E402
import post  # noqa: E402
import vote  # noqa: E402

PROMPT = """Several drafts answered the same question from research passages and disagree.
You get the question, its expected unit, the passages the drafts used and each distinct
candidate with its explanation and quoted evidence. Decide which candidate is best supported
by the passages and answers exactly what was asked (entity, year, scope, metric, unit and
precision). Prefer a candidate whose value is stated in or computed correctly from the
passages. Choose is_blank only if no candidate is supported. Return one JSON object
{"choice": <candidate number>, "reason": "..."} without Markdown."""


def load(run):
    out = {}
    for f in glob.glob(f"{run}/answers/*.json"):
        rec = json.load(open(f))
        out[rec["question"]["id"]] = rec
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--min-share", type=float, default=0.75)
    p.add_argument("--max-passages", type=int, default=30)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    client = create_embedding_client().with_options(max_retries=0)
    out = args.out_dir / "answers"
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(set().union(*runs))

    def work(qid):
        recs = [r[qid] for r in runs if qid in r]
        rows = [post.clean_row(rec["row"]) for rec in recs]
        keys = [vote.key(r["answer_value"], r.get("answer_unit", "")) for r in rows]
        count = collections.Counter(keys)
        top_key, top_n = count.most_common(1)[0]
        majority = vote.vote([{qid: r} for r in rows])[qid]
        result = {"row": majority, "votes": len(rows), "share": top_n / len(rows)}
        if top_n / len(rows) < args.min_share and len(count) > 1:
            order = [k for k, _ in count.most_common()]
            cands = []
            for k in order:
                i = keys.index(k)
                expl = json.loads(recs[i]["raw_response"]).get("explanation", "")
                cands.append({"candidate": len(cands) + 1, "answer_value": rows[i]["answer_value"],
                              "votes": count[k], "explanation": expl,
                              "evidence": rows[i].get("supporting_materials", "")})
            seen, passages = set(), []
            for rec in recs:
                for ps in rec.get("passages", []):
                    if ps["chunk_id"] not in seen and len(passages) < args.max_passages:
                        seen.add(ps["chunk_id"])
                        passages.append(ps)
            q = recs[0]["question"]
            msg = {"question": q["question"], "answer_unit": q["answer_unit"], "passages": passages,
                   "candidates": cands}
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": json.dumps(msg, ensure_ascii=False)}]
            try:
                raw = generation._complete(client, "qwen3.8-27b", messages, 8192, 2, [])
                choice = int(json.loads(raw)["choice"])
                chosen_key = order[choice - 1]
                agree = [r for r, k in zip(rows, keys) if k == chosen_key]
                result["row"] = vote.vote([{qid: r} for r in agree])[qid]
                result["judge"] = {"choice": choice, "candidates": [c["answer_value"] for c in cands],
                                   "reason": json.loads(raw).get("reason", "")[:300]}
                print(f"{qid}: {[c['answer_value'] for c in cands]} -> {cands[choice - 1]['answer_value']}", flush=True)
            except Exception as error:  # noqa: BLE001
                result["judge_error"] = str(error)[:200]
        (out / f"{qid}.json").write_text(json.dumps(result, ensure_ascii=False))

    with cf.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, ids))
    print("done", len(ids))


if __name__ == "__main__":
    main()
