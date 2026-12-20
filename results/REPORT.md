# Evaluation report

Generated 2026-12-20 15:43 UTC - every number below was produced by `python evaluate.py` on this machine.

## What was measured, and what it means

| Data | Real handwriting? | Measured here? |
|---|---|---|
| Digits 0-9 | **Yes** - MNIST, written by people. Train and test come from different writers. | Yes |
| Operators `+ - * / ( ) = .` | **No** - drawn by code. There is no handwriting and no writer split for these. | Yes, but synthetic |
| Whole expressions | **Mixed** - real digits, drawn operators, laid out by code. | Yes |
| Expressions written by people | - | **No. Nothing in this report is a real-handwriting expression score.** |

- `mnist`: ok
- `hasy`: unavailable - Hosted on Zenodo. If Zenodo is unreachable, download HASYv2.tar.bz2 by hand, extract it into data/hasy/ and re-run train.py.
- `emnist`: unavailable - NIST hosts this behind a slow link and some networks block it. Optional: MNIST already covers the same classes.
- `crohme`: unavailable - Registration is required, so this cannot be fetched automatically. Drop the .inkml files into data/crohme/ and run `python scripts/download_data.py --render-crohme`.

## Headline: silent wrong answers

A *silent wrong answer* is a wrong answer shown as `ok`, with no warning. It is the number that decides whether the tool can be trusted.

- Synthetic expressions: **1.8%** (95% CI 1.0-3.2, n=600)
- Stress suite: **1.8%** (95% CI 0.8-4.1, n=283)

## Symbols (SYNTHETIC test set: real MNIST test digits + fresh operator draws)

- Overall symbol accuracy: 95.8% (95% CI 95.3-96.3, n=6000)
- Maths symbols only (excluding the junk class): 96.9%
- Junk correctly called junk: 86.0%

| Class | n | Accuracy | 95% CI |
|---|---|---|---|
| `0` | 300 | 97.3% | 94.8-98.6 |
| `1` | 300 | 95.0% | 91.9-97.0 |
| `2` | 300 | 98.0% | 95.7-99.1 |
| `3` | 300 | 97.0% | 94.4-98.4 |
| `4` | 300 | 94.7% | 91.5-96.7 |
| `5` | 300 | 96.3% | 93.5-97.9 |
| `6` | 300 | 94.7% | 91.5-96.7 |
| `7` | 300 | 96.3% | 93.5-97.9 |
| `8` | 300 | 96.3% | 93.5-97.9 |
| `9` | 300 | 94.3% | 91.1-96.4 |
| `+` | 300 | 98.7% | 96.6-99.5 |
| `-` | 300 | 98.3% | 96.2-99.3 |
| `*` | 300 | 97.0% | 94.4-98.4 |
| `/` | 300 | 96.7% | 94.0-98.2 |
| `(` | 300 | 98.3% | 96.2-99.3 |
| `)` | 300 | 98.7% | 96.6-99.5 |
| `=` | 300 | 96.3% | 93.5-97.9 |
| `.` | 300 | 100.0% | 98.7-100.0 |
| `?` | 600 | 86.0% | 83.0-88.5 |

![confusion matrix](confusion_matrix.png)

## Whole expressions (SYNTHETIC)

| Measure | Result |
|---|---|
| Expression read exactly right | 88.5% (CI 85.7-90.8) |
| Correct answer | 88.5% (CI 85.7-90.8) |
| Expression right *without* grammar decoding | 73.2% |
| Correct answer *without* grammar decoding | 73.2% |
| Wrong but flagged (warning or refusal) | 9.7% |
| **Wrong and silent** | **1.8%** |
| Wrong number of symbols found | 6.8% |
| Symbol accuracy when the count was right | 97.2% |

Status given to the user: `uncertain` 37%, `ok` 63%, `rejected` 0%

![sample predictions](sample_predictions.png)

## Junk input (SYNTHETIC)

Blank pages, noise, scribbles, words and smudges: refused 77.3% of the time (CI 70.0-83.3, n=150). Answered confidently anyway: 0.

| Kind | Refused | Answered with a warning | Answered as ok |
|---|---|---|---|
| blank | 33 | 0 | 0 |
| noise | 32 | 0 | 0 |
| scribble | 15 | 7 | 0 |
| smudges | 22 | 8 | 0 |
| words | 14 | 19 | 0 |

## Stress suite (SYNTHETIC)

Every case must be correct *or* carry a warning. The last column is the only real failure.

| Case | n | Correct | Wrong but flagged | Wrong and silent |
|---|---|---|---|---|
| touching | 25 | 20% | 19 | 1 |
| overlapping | 25 | 4% | 24 | 0 |
| rotation | 25 | 88% | 2 | 1 |
| thick pen | 25 | 92% | 2 | 0 |
| thin pen | 25 | 44% | 12 | 2 |
| uneven lighting | 25 | 92% | 2 | 0 |
| shadow | 25 | 92% | 2 | 0 |
| noise | 25 | 92% | 2 | 0 |
| blank | 8 | 100% | 0 | 0 |
| decimals | 25 | 88% | 3 | 0 |
| unusual fonts | 25 | 72% | 6 | 1 |
| not maths | 25 | 72% | 7 | 0 |

Overall: correct 69.6%, silent wrong 1.8%.

## REAL handwriting

**Not measured.** No real handwriting has been tested, so no number in this report may be described as a real-handwriting result.

To produce one: collect expressions from people who did not contribute training data, put the images and a `labels.csv` in a folder, and run

```bash
python evaluate.py --real data/mine
```

