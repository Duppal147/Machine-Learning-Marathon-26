"""Validate a submission CSV against the test questions. usage: check_sub.py SUB.csv [QUESTIONS.csv]"""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from wattbot.generation import load_input_questions, validate_predictions  # noqa: E402

qs = load_input_questions(sys.argv[2] if len(sys.argv) > 2 else ROOT / "WattBot2026/test_Q.csv")
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", newline="")))
validate_predictions(qs, rows)
print("valid", len(rows), "blank", sum(r["answer_value"] == "is_blank" for r in rows))
