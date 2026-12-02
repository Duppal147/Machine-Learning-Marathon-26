"""Answer-value cleanup applied at export: strip hedges/units around a single number."""
import re
_Q = r"(?:more than|greater than|less than|fewer than|over|under|about|approximately|approx\.?|around|roughly|nearly|almost|up to|at least|at most|just over|just under|close to|an estimated|estimated|some|~|≈|>|<|>=|<=)"
_NUM = r"-?\d+(?:\.\d+)?"
PAT = re.compile(rf"^\s*(?:{_Q}\s*)+({_NUM})\s*(?:%|percent)?\s*$", re.I)
PCT = re.compile(rf"^\s*({_NUM})\s*(?:%|percent)\s*$", re.I)

def clean_value(v):
    m = PAT.match(v) or PCT.match(v)
    return m.group(1) if m else v

def clean_row(row):
    row = clean_text(row)
    v = row["answer_value"]
    nv = clean_value(v)
    if nv != v:
        row = dict(row); row["answer_value"] = nv
    return row

_NUMS = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![\w.]*\d)")

def snap_to_quote(row, tol=0.02):
    """If a numeric value is not printed in its quotes but a quoted number is within tol, use it."""
    v = row["answer_value"]
    try:
        x = float(v)
    except ValueError:
        return row
    quotes = row.get("supporting_materials", "")
    nums = []
    for m in _NUMS.finditer(quotes):
        try: nums.append(float(m.group(0).replace(",", "")))
        except ValueError: pass
    if not nums or any(abs(n - x) <= 1e-9 * max(1, abs(x)) for n in nums) or x == 0:
        return row
    close = [n for n in nums if abs(n - x) / abs(x) <= tol]
    if len(set(close)) == 1:
        row = dict(row)
        n = close[0]
        row["answer_value"] = str(int(n)) if n == int(n) else str(n)
    return row


def clean_text(row):
    """Conservative text-answer style fixes (answer key writes two plain terms as 'X and Y')."""
    v = row["answer_value"].strip()
    nv = v
    if v.startswith("(") and v.endswith(")"):
        items = [t.strip() for t in v[1:-1].split(",") if t.strip()]
        plain = all(re.fullmatch(r"[a-z][a-z \-]*", t) for t in items)
        if len(items) == 2 and plain:
            nv = f"{items[0]} and {items[1]}"
    nv = re.sub(r"\bdatacenters?\b", lambda m: "data center" + ("s" if m.group(0).endswith("s") else ""), nv, flags=re.I)
    nv = re.sub(r"^(\w+)-level measurements?$", r"\1 level", nv, flags=re.I)
    # "Compute Time Calibration Function (CTCF)" -> drop an acronym that only abbreviates the words before it
    m = re.fullmatch(r"(.+?)\s*\(([A-Za-z]{2,10})\)", nv)
    if m and "".join(w[0] for w in re.findall(r"[A-Za-z][\w']*", m.group(1))).lower().endswith(m.group(2).lower()):
        nv = m.group(1)
    # a one-word manner answer is keyed as its adjective: "sublinearly" -> "sublinear"
    nv = re.sub(r"^((?:sub|super)?(?:linear|quadratic|exponential|logarithmic|polynomial|cubic))(?:al)?ly$", r"\1",
                nv, flags=re.I)
    if nv != v:
        row = dict(row); row["answer_value"] = nv
    return row
