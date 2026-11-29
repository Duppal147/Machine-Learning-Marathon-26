#!/usr/bin/env python3
"""Second pass that rewrites free-text answer values into the answer key's terse style.

Reads a run dir (answers/*.json), rewrites only text answers (not numbers, lists of numbers,
True/False or is_blank), and writes <out>/answers/*.json with the same records and a
"canonical" field. The question text and draft answer are the only inputs; no gold data.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wattbot import generation  # noqa: E402
from wattbot.embeddings import create_embedding_client  # noqa: E402

PROMPT = """You edit the answer_value of a question-answering system so it matches the style of
a terse answer key. Keep the meaning; change only the wording. Style rules:
- Give the shortest canonical term or noun phrase that answers the question.
- Drop words that only repeat what the question already names. Question "Which kind of tax
  does the report propose?" draft "carbon tax policy" -> "carbon". Question "Which kind of
  pledge...?" draft "carbon neutral pledges" -> "carbon neutral".
- Drop trailing explanations and qualifiers: "reduced battery life due to heat" -> "reduced
  battery life"; "the potential for public trust" -> "public trust".
- Use the base adjective or noun, not an adverb or hyphenated compound: "exponentially" ->
  "exponential"; "rack-level measurement" -> "rack level"; "node-level" -> "node level".
- When the question asks for two or more terms, join them with "and" in one string:
  "(training, inference)" -> "training and inference". Keep the passage's own wording.
- Write standard spellings with spaces: "datacenter" -> "data center", "e-waste" stays.
- Keep proper names, model names, acronyms, product names and titles exactly as given.
- If the draft is already terse and canonical, return it unchanged.
Return one JSON object {"answer_value": "..."} without Markdown."""


def is_text(value: str) -> bool:
    v = value.strip()
    if v in ("is_blank", "0", "1") or not v:
        return False
    try:
        float(v)
        return False
    except ValueError:
        pass
    if v.startswith(("(", "[")):
        inner = [t.strip() for t in v[1:-1].split(",")]
        try:
            [float(t) for t in inner]
            return False  # numeric list or range
        except ValueError:
            return True
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    client = create_embedding_client().with_options(max_retries=0)
    out = args.out_dir / "answers"
    out.mkdir(parents=True, exist_ok=True)
    records = [(f, json.load(open(f))) for f in sorted(glob.glob(f"{args.run_dir}/answers/*.json"))]

    def work(item):
        f, rec = item
        row = rec["row"]
        if is_text(row["answer_value"]):
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": json.dumps({"question": row["question"],
                                                                "draft_answer_value": row["answer_value"]},
                                                               ensure_ascii=False)}]
            try:
                raw = generation._complete(client, args.model, messages, 4096, 1, [])
                value = json.loads(raw).get("answer_value")
                if isinstance(value, str) and value.strip():
                    rec["canonical"] = {"from": row["answer_value"], "to": value.strip()}
                    rec["row"] = dict(row, answer_value=value.strip())
            except Exception as error:  # noqa: BLE001
                rec["canonical_error"] = str(error)[:200]
        (out / Path(f).name).write_text(json.dumps(rec, ensure_ascii=False))
        c = rec.get("canonical")
        if c and c["from"] != c["to"]:
            print(f"{row['id']}: {c['from']!r} -> {c['to']!r}", flush=True)

    with cf.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, records))
    print("done", len(records))


if __name__ == "__main__":
    main()
