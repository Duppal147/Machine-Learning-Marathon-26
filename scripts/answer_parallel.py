#!/usr/bin/env python3
"""Parallel experimental answer runner (same checkpoints and validation as generate_answers.py).

Retrieval runs under one lock (local reranker, shared caches); chat calls run in a thread pool.
Adds experiment switches: --workers, --prompt-file, --multi-query.

Example (credentials injected with op run):
    uv run --with sentence-transformers python scripts/answer_parallel.py \
        --questions WattBot2026/train_QA.csv --run-dir documents/runs/exp-x --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import dataclasses
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import generate_answers as ga  # noqa: E402
from wattbot import config  # noqa: E402
from wattbot import figures, generation  # noqa: E402
from wattbot.figure_qa import read_with_retry  # noqa: E402
from wattbot.chunking import ChunkStore  # noqa: E402
from wattbot.embeddings import create_embedding_client  # noqa: E402
from wattbot.generation import (COLUMNS, GenerationValidationError, generate_answer,  # noqa: E402
                                load_input_questions, passage_context, referenced_tables,
                                validate_answer, validate_predictions)

QUERY_PROMPT = """You plan searches over a library of research papers and reports about the
energy use, carbon emissions and water use of AI and data centers. Given a question, write
short standalone search queries for the specific facts needed to answer it: one query per
fact, naming the entity, metric, year and source when the question gives them. For a
calculation, write one query per input value. Do not answer the question or invent values.
Return one JSON object: {"queries": ["..."]}, without Markdown."""


VERIFY_PROMPT = """You check a draft answer to a question about research papers. You get the
question, its expected unit, the passages and the draft JSON answer. Check that the draft:
answers exactly what was asked (entity, year, scope, metric); uses the right input values
from the passages for any calculation and computes it correctly; converts to the expected
unit; and follows the format rules below. If it is correct, return it unchanged. Otherwise
return the corrected JSON object. Rules for the returned object:
""" + "\n"


class LockedRetriever:
    def __init__(self, retriever):
        self.retriever, self.lock = retriever, threading.Lock()

    def fit(self, chunks):
        with self.lock:
            self.retriever.fit(chunks)

    def search(self, queries, k):
        with self.lock:
            return self.retriever.search(queries, k)


def plan_queries(question, *, client, model, limit, max_tokens, length_retries):
    messages = [{"role": "system", "content": QUERY_PROMPT},
                {"role": "user", "content": json.dumps({"question": question["question"]}, ensure_ascii=False)}]
    try:
        payload = json.loads(generation._complete(client, model, messages, max_tokens, length_retries, []))
    except (GenerationValidationError, TypeError, ValueError):
        return []
    queries = payload.get("queries") if isinstance(payload, dict) else None
    if not isinstance(queries, list):
        return []
    cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    return [q for q in dict.fromkeys(cleaned) if q != question["question"]][:limit]


figures.ANSWER_PROMPTS["relaxed"] = """Answer the question using only the figure image.

Caption and text extracted from the figure: {context}

Question: {question}

If the figure plainly concerns a different subject, reply exactly "not in figure". Names may be
shortened or vary slightly between the question and the figure (for example a model family name
without its prefix); match on what is plotted. Otherwise read the requested value carefully: give
the number(s) on the first line with units, and on the second line say which panel, series and bar
or point you read."""
READ_NOTES = {
    "question": "\nDirect reading of the original figure image for this question (more exact than an estimate): ",
    # does not assert the figure fits the question, so scope checks (U.S. vs global, year) stay with the answerer
    "neutral": "\nA reader looked at the original figure image (more exact than an estimate); check that the "
               "figure's scope (region, year, system) matches the question before using it. Reading: ",
}


def figure_header(text):
    """Axis, legend and caption lines of a figure chunk, without its eyeballed data table or summary."""
    out = []
    for line in text.splitlines():
        if line.startswith(("Data:", "Summary:")):
            break
        out.append(line)
    return "\n".join(out)[:1500]


def without_data(text):
    """A figure chunk with its eyeballed data table removed (the targeted reading replaces it)."""
    lines, skip = [], False
    for line in text.splitlines():
        if line.startswith("Data:"):
            skip = True
            continue
        if skip and line.startswith("|"):
            continue
        skip = False
        lines.append(line)
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--ids", help="comma-separated ids or @file to restrict the questions")
    p.add_argument("--chat-model", default="qwen3.8-27b")
    p.add_argument("--strategy", default="hybrid_fig")
    p.add_argument("--retriever", choices=("bm25", "chroma", "hybrid"), default="hybrid")
    p.add_argument("--reranker", default="BAAI/bge-reranker-large")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--no-query-instruction", action="store_true")
    p.add_argument("--candidates", type=int, default=20)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-output-tokens", type=int, default=8192)
    p.add_argument("--length-retries", type=int, default=2)
    p.add_argument("--validation-retries", type=int, default=1)
    p.add_argument("--followup-queries", type=int, default=2)
    p.add_argument("--followup-k", type=int, default=5)
    p.add_argument("--expand-tables", type=int, default=3)
    p.add_argument("--multi-query", type=int, default=0, help="planned search queries per question")
    p.add_argument("--multi-k", type=int, default=3, help="passages each planned query adds at most")
    p.add_argument("--neighbors", type=int, default=0, help="add this many adjacent chunks on each side")
    p.add_argument("--neighbor-top", type=int, default=5, help="expand only the top N passages")
    p.add_argument("--full-docs", type=int, default=0, help="include the whole text of the top N documents")
    p.add_argument("--doc-cap", type=int, default=120000, help="max characters per included document")
    p.add_argument("--prompt-file", type=Path, help="replace the system prompt")
    p.add_argument("--verify", action="store_true", help="second pass that checks and corrects the draft")
    p.add_argument("--figure-read", type=int, default=0, help="re-read up to N figure images for the question")
    p.add_argument("--figure-top", type=int, default=8, help="only figures among the top M passages")
    p.add_argument("--figure-prompt", default="scope")
    p.add_argument("--figure-dir", default=None,
                   help="read figure images from this directory instead of documents/figures (e.g. higher-resolution crops)")
    p.add_argument("--read-note", choices=sorted(READ_NOTES), default="question")
    p.add_argument("--temperature", type=float, default=0.0, help="answer sampling temperature (0 = greedy)")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--sample-top-k", type=int, default=None, help="vLLM top_k for sampling")
    p.add_argument("--figure-rescue", type=int, default=0,
                   help="if the answer is is_blank, re-read up to N unread figures with a relaxed prompt")
    p.add_argument("--context-order", choices=("rank", "reverse", "shuffle"), default="rank",
                   help="order of passages shown to the answerer (shuffle is seeded per question)")
    p.add_argument("--order-seed", type=int, default=0, help="seed for --context-order shuffle")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-code-change", action="store_true",
                   help="resume even if this script changed since the run started (other settings must match)")
    args = p.parse_args(argv)

    if args.prompt_file:
        generation.SYSTEM_PROMPT = args.prompt_file.read_text()
    questions = load_input_questions(args.questions)
    if args.ids:
        raw = Path(args.ids[1:]).read_text() if args.ids.startswith("@") else args.ids
        keep = {x.strip() for x in raw.replace("\n", ",").split(",") if x.strip()}
        questions = [q for q in questions if q["id"] in keep]
    chunks_path = Path("documents/chunks") / f"{args.strategy}.jsonl"
    chunks = list(ChunkStore.load(chunks_path))
    corpus_hash = ga.checksum(chunks_path)
    settings = {k: v for k, v in vars(args).items()
                if k not in ("resume", "workers", "run_dir", "questions", "allow_code_change")
                and not (k == "figure_dir" and v is None)
                and not (k == "context_order" and v == "rank") and not (k == "order_seed" and v == 0)}
    if args.temperature:
        generation.SAMPLING = {"temperature": args.temperature,
                               **({"top_p": args.top_p} if args.top_p else {}),
                               **({"extra_body": {"top_k": args.sample_top_k}} if args.sample_top_k else {})}
    settings.update(questions=questions, corpus_sha256=corpus_hash,
                    prompt_sha256=ga.fingerprint(generation.SYSTEM_PROMPT),
                    query_prompt_sha256=ga.fingerprint(QUERY_PROMPT),
                    generator_sha256=ga.checksum(Path(generation.__file__)),
                    runner_sha256=ga.checksum(__file__), prompt_file=str(args.prompt_file or ""))
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "run.json"
    signature = ga.fingerprint(settings)
    if manifest.exists():
        if not args.resume:
            raise SystemExit("run exists; use --resume")
        saved = json.loads(manifest.read_text())
        # runs started before --read-note existed used the "question" note
        loose = lambda st: ga.fingerprint({"read_note": "question", **{k: v for k, v in st.items() if k != "runner_sha256"}})
        if saved["fingerprint"] != signature and not (
                args.allow_code_change and "settings" in saved and loose(saved["settings"]) == loose(settings)):
            raise SystemExit("settings changed; choose a new --run-dir")
    else:
        ga.save_json(manifest, {"fingerprint": signature, "settings": settings,
                                "git_sha": __import__("subprocess").run(["git", "rev-parse", "HEAD"],
                                                                         capture_output=True, text=True).stdout.strip()})
    answers = run_dir / "answers"
    answers.mkdir(exist_ok=True)

    by_id = {c.chunk_id: c for c in chunks}
    position = {c.chunk_id: i for i, c in enumerate(chunks)}

    doc_chunks = {}
    for c in chunks:
        doc_chunks.setdefault(c.doc_id, []).append(c)

    def with_full_docs(context):
        if not args.full_docs:
            return context
        weight = {}
        for rank, c in enumerate(context):
            weight[c.doc_id] = weight.get(c.doc_id, 0) + 1 / (rank + 1)
        top = sorted(weight, key=lambda d: -weight[d])[:args.full_docs]
        out, seen = [], set()
        for doc in top:
            members = doc_chunks[doc]
            if sum(len(c.text) for c in members) > args.doc_cap:
                hits = [position[c.chunk_id] for c in context if c.doc_id == doc]
                members = [c for c in members if any(abs(position[c.chunk_id] - h) <= 3 for h in hits)]
            for c in members:
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    out.append(c)
        return out + [c for c in context if c.chunk_id not in seen]

    def with_neighbors(context):
        if not args.neighbors:
            return context
        out, seen = [], set()
        for rank, c in enumerate(context):
            group = [c]
            if rank < args.neighbor_top:
                i = position[c.chunk_id]
                group = [chunks[j] for j in range(i - args.neighbors, i + args.neighbors + 1)
                         if 0 <= j < len(chunks) and chunks[j].doc_id == c.doc_id]
            for g in group:
                if g.chunk_id not in seen:
                    seen.add(g.chunk_id)
                    out.append(g)
        return out
    retriever = LockedRetriever(ga.build_retriever(args, chunks, corpus_hash))
    client = create_embedding_client().with_options(max_retries=2)
    model = args.chat_model
    stop = threading.Event()
    print_lock = threading.Lock()
    rows, errors = {}, {}
    todo = []

    def apply_reads(context, reads):
        """Append each targeted figure reading to its chunk text (a copy), so it can be quoted."""
        if not reads:
            return context
        return [dataclasses.replace(c, text=without_data(c.text) + READ_NOTES[args.read_note] + reads[c.chunk_id])
                if c.chunk_id in reads else c for c in context]

    for q in questions:
        cp = answers / f"{ga.fingerprint(q['id'])}.json"
        if cp.exists():
            rec = json.loads(cp.read_text())
            ctx = apply_reads([by_id[k] for k in rec["passage_ids"]], rec.get("figure_reads"))
            rows[q["id"]] = validate_answer(q, rec["raw_response"], ctx)
        else:
            todo.append(q)
    if todo:
        retriever.fit(chunks)

    def figure_reads(question, context, limit=None, prompt=None, skip=()):
        reads = {}
        cands = [c for c in context[:args.figure_top] if c.kind == "figure" and c.chunk_id not in skip]
        for c in cands[:limit or args.figure_read]:
            image = figures.figure_image_path(c.doc_id, c.metadata.get("figure_index", -1),
                                              **({"root": Path(args.figure_dir)} if args.figure_dir else {}))
            if not image.exists():
                continue
            reply = read_with_retry(client, model, question["question"], image, figure_header(c.text), figures.MAX_TOKENS,
                                    None, prompt=prompt or args.figure_prompt).strip()
            if reply and "not in figure" not in reply.lower()[:40]:
                reads[c.chunk_id] = " ".join(reply.split())[:600]
        return reads

    def ordered(question, passages):
        if args.context_order == "reverse":
            return passages[::-1]
        if args.context_order == "shuffle":
            out = list(passages)
            __import__("random").Random(f"{args.order_seed}:{question['id']}").shuffle(out)
            return out
        return passages

    def gen(question, passages, trace):
        trace.clear()
        passages = ordered(question, passages)
        return generate_answer(question, passages, model=model, client=client, max_tokens=args.max_output_tokens,
                               length_retries=args.length_retries, validation_retries=args.validation_retries,
                               trace=trace)

    def verify(question, passages, draft, trace):
        input_data = {key: question[key] for key in ("question", "answer_unit")}
        input_data["passages"] = passage_context(passages)
        input_data["draft_answer"] = json.loads(draft)
        messages = [{"role": "system", "content": VERIFY_PROMPT + generation.SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(input_data, ensure_ascii=False)}]
        attempts = trace.setdefault("verify_attempts", [])
        raw = generation._complete(client, model, messages, args.max_output_tokens, args.length_retries, attempts)
        return validate_answer(question, raw, passages), raw

    def work(question):
        if stop.is_set():
            return
        started, trace, context, record = time.monotonic(), {}, [], {}
        try:
            context = with_full_docs(with_neighbors(
                [chunks[i] for i in retriever.search([question["question"]], args.top_k)[0]]))
            if args.multi_query:
                planned = plan_queries(question, client=client, model=model, limit=args.multi_query,
                                       max_tokens=args.max_output_tokens, length_retries=args.length_retries)
                record["planned_queries"] = planned
                seen = {c.chunk_id for c in context}
                for ranked in (retriever.search(planned, args.multi_k) if planned else []):
                    for i in ranked:
                        if chunks[i].chunk_id not in seen:
                            seen.add(chunks[i].chunk_id)
                            context.append(chunks[i])
            if args.expand_tables:
                context = context + referenced_tables(context, chunks, args.expand_tables)
            if args.figure_read:
                record["figure_reads"] = figure_reads(question, context)
                context = apply_reads(context, record["figure_reads"])
            row, raw = gen(question, context, trace)
            if args.followup_queries and row["answer_value"] == "is_blank":
                def follow(q, explanation):
                    return generation.followup_queries(q, explanation, model=model, client=client,
                                                       limit=args.followup_queries,
                                                       max_tokens=args.max_output_tokens,
                                                       length_retries=args.length_retries)
                row, raw, context, record["followup"] = ga.search_again(
                    question, row, raw, context, chunks, retriever,
                    lambda q, ps: gen(q, ps, trace), follow, args.followup_k)
            if args.figure_rescue and row["answer_value"] == "is_blank":
                done = set(record.get("figure_reads") or {})
                rescue = figure_reads(question, context, limit=args.figure_rescue, prompt="relaxed", skip=done)
                record["figure_rescue"] = sorted(rescue)
                if rescue:
                    record["figure_reads"] = {**(record.get("figure_reads") or {}), **rescue}
                    context = apply_reads([by_id[c.chunk_id] for c in context], record["figure_reads"])
                    row, raw = gen(question, context, trace)
            if args.verify and row["answer_value"] != "is_blank":
                record["draft_response"] = raw
                try:
                    row, raw = verify(question, context, raw, trace)
                except GenerationValidationError as error:
                    record["verify_rejected"] = str(error)
                    row = validate_answer(question, record["draft_response"], context)
                    raw = record["draft_response"]
            if row != validate_answer(question, raw, context):
                raise ValueError("row differs from validated response")
            ga.save_json(answers / f"{ga.fingerprint(question['id'])}.json",
                         {"question": question, "row": row, "raw_response": raw,
                          "passage_ids": [c.chunk_id for c in context], "passages": passage_context(context),
                          "generation": dict(trace), **record, "seconds": round(time.monotonic() - started, 3)})
            rows[question["id"]] = row
            with print_lock:
                print(f"[{len(rows)}/{len(questions)}] {question['id']}: {row['answer_value'][:40]!r} "
                      f"({time.monotonic() - started:.0f}s)", flush=True)
        except Exception as error:  # noqa: BLE001
            message = str(error).replace(config.API_KEY, "[REDACTED]") if config.API_KEY else str(error)
            errors[question["id"]] = {"type": type(error).__name__, "message": message}
            with print_lock:
                print(f"{question['id']}: FAILED {type(error).__name__}: {message[:200]}", flush=True)
            if not isinstance(error, GenerationValidationError):
                stop.set()

    with cf.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    ga.save_json(run_dir / "errors.json", errors)
    if errors or len(rows) != len(questions):
        print(f"Saved {len(rows)}/{len(questions)}; {len(errors)} failed. Resume with --resume.")
        return 1
    ordered = [rows[q["id"]] for q in questions]
    validate_predictions(questions, ordered)

    def write_csv(stream):
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)
    ga.atomic_write(run_dir / "predictions.csv", write_csv)
    print(f"Complete: {len(ordered)} -> {run_dir / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
