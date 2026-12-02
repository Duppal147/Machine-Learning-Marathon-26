# Building the final submission (v14 / v12)

`scripts/answer_parallel.py` answers the questions once per run and saves every answer under
`documents/runs/<name>/`. The scripts here vote across runs and write the Kaggle CSV.
Public scores: v12 0.952, v13 0.956, v14 0.956. All three rebuild byte-identically from the saved runs.

The submission path never reads `train_QA.csv`. `hybrid_vote.py` and `vote.py` only score against an
answer key when `--gold` is passed, which is for train-set development only. `tscore.py` and `rowscore.py`
are train-set scoring tools and are not part of building a submission.

## 1. Runs

All runs use temperature 0 and `qwen3.8-27b` (needs the UW VPN and `OPENAI_API_KEY`).

```bash
NEUTRAL="--top-k 20 --candidates 40 --figure-read 2 --figure-rescue 3 --read-note neutral --prompt-file scripts/submission/figtext_prompt.txt"
uv run --with sentence-transformers python scripts/answer_parallel.py --questions WattBot2026/test_Q.csv \
  --run-dir documents/runs/test-neu --workers 9 $NEUTRAL
```

| Runs | Questions | Settings |
|---|---|---|
| `test-neu` … `test-neuh` (8) | all 317 | `$NEUTRAL` |
| `test-neusplita` … `d` (4) | `--ids @scripts/submission/ids/test_split_neu_ids.txt` | `$NEUTRAL` |
| `test-conta` … `h` (8) | `--ids @scripts/submission/ids/test_contested_ids.txt` | `$NEUTRAL` |
| `test-frft`, `b`, `c` (3) | all 317 | `$NEUTRAL` without `--figure-rescue 3 --read-note neutral` |
| `test-frfth`, `i` (2) | all 317 | `$NEUTRAL` without `--read-note neutral` |
| `test-frft-splitd` … `g` (4) | `--ids @scripts/submission/ids/test_split_fig_ids.txt` | `$NEUTRAL` without `--figure-rescue 3 --read-note neutral` |
| `test-rescue` (1) | `--ids @scripts/submission/ids/test_blank_ids.txt` | `$NEUTRAL` without `--read-note neutral` |

The id files come from our own runs' answers, never from an answer key. Split and contested ids are
questions where earlier runs disagree (`split_ids.py`; contested used `--share 0.8`). Blank ids are questions
the runs left `is_blank`.

## 2. Vote and export

```bash
NEW="test-neu test-neub test-neuc test-neud test-neue test-neuf test-neug test-neuh test-neusplita test-neusplitb test-neusplitc test-neusplitd"
CONT="test-conta test-contb test-contc test-contd test-conte test-contf test-contg test-conth"
OLD="test-frft test-frftb test-frftc test-frfth test-frfti test-frft-splitd test-frft-splite test-frft-splitf test-frft-splitg"

# v14
uv run python scripts/submission/hybrid_vote.py sub-v14.csv --readvote --numtol --new $NEW $CONT --rescue test-rescue --old $OLD
# v12: the first 6 full neutral runs + the 4 split runs, no contested runs, no --numtol
uv run python scripts/submission/hybrid_vote.py sub-v12.csv --readvote \
  --new test-neu test-neub test-neuc test-neud test-neue test-neuf test-neusplita test-neusplitb test-neusplitc test-neusplitd \
  --rescue test-rescue --old $OLD

uv run python scripts/submission/check_sub.py sub-v14.csv
```

The vote, in order:

1. Each answer goes through `post.clean_row`, which strips hedges and units around a single number and
   applies a few text-style fixes.
2. Each question takes a majority over the neutral runs plus the older runs. Figure questions use the
   neutral runs alone when they agree.
3. `--readvote`: a figure question is voted over only the runs that actually read the image.
4. A blank answer is replaced by the majority of the relaxed figure re-reads.
5. `--numtol`: numbers within the scorer's 0.1% tolerance count as one answer.
6. True/False answers keep a single citation, and the other answers keep the citations most agreeing runs share.

## 3. Train-set check

Run the same configs on `WattBot2026/train_QA.csv` and vote with `--gold WattBot2026/train_QA.csv`.
The v14 analogue scores 0.9555 on train (11 of 245 values wrong).

## Reproducibility

Temperature is 0, but the gateway is not bit-deterministic. Two runs with the same settings differ on a
few questions, so a fresh re-run will differ on the closest votes. The saved runs are in `documents/runs/`
(gitignored), and they rebuild the submitted CSVs exactly.
