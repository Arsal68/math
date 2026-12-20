# Handwritten math solver

Reads a handwritten sum (`0-9 + - * / ( ) = .`) from a drawing canvas or a photo,
shows what it thinks each symbol is and how sure it is, and works out the answer.

```
image -> flatten lighting -> threshold (auto) -> deskew -> connected components
      -> split touching marks (classifier-verified) -> normalise each symbol
      -> CNN (image + geometry) -> calibrated probabilities
      -> grammar-constrained beam search -> safe recursive-descent parser -> answer + status
```

The design rule is **never a confident wrong answer**. Every result carries a
status: `ok`, `uncertain` (an answer plus the reason to doubt it) or `rejected`
(not handwritten maths at all). The rate of wrong answers shown as `ok` is the
headline metric and is reported on every evaluation run.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py        # datasets, with checksums and fallback mirrors
python train.py                        # train + calibrate (~13 min on 2 CPU cores)
python evaluate.py                     # metrics + results/REPORT.md
python app.py                          # demo at http://127.0.0.1:5000
python app.py --serve                  # production server (waitress) on :8000
```

Or `make help`. In Docker:

```bash
docker build -t math-solver . && docker run --rm -p 8000:8000 math-solver
```

> The Dockerfile is written and reviewed but **has not been built**: the machine
> this was assembled on has the Docker client without a running daemon. Everything
> else in this README was executed and measured here.

## Results

Measured by `python evaluate.py` on this machine; the full breakdown with
confidence intervals, a confusion matrix and per-category stress results is in
[`results/REPORT.md`](results/REPORT.md).

| Measure | Original | **Upgraded** |
|---|---|---|
| Expression answers, no decimals *(like-for-like)* | 85.8% | **89.7%** (95% CI 87.0-91.9, n=600) |
| Expression answers, 25% of terms with decimals | not supported | **88.5%** (n=600) |
| Same, without grammar decoding | 75.2% | **79.2%** |
| **Wrong answers shown with no warning** | not measured | **1.7-1.8%** |
| Junk (blank, noise, scribbles, words) answered confidently | noise returned `2` | **0 of 150** |
| Digit `1` accuracy | 81.4% | **95.0%** (n=10,000) |
| Decimal point `.` accuracy | n/a | **99.4%** |
| Symbol accuracy, held-out set | 98.1% *(17 classes)* | 95.8% *(19 classes, harder set)* |
| HOG+SVM baseline | 98.0% | 90.2% |
| Calibration error (ECE) | not measured | **0.0031** |
| Marks found != symbols written | 2.8% | 5.7% *(and warned about)* |

Reproduce the like-for-like row with `python evaluate.py --n 600 --decimals 0`.

**Read these caveats before quoting any number.**

- **No real handwritten expression has ever been tested.** The digits are real
  human handwriting (MNIST), but the operators are drawn by code, and the
  expressions are laid out by code. Nothing here is a real-handwriting score.
  `python evaluate.py --real data/mine` produces one; see below.
- Symbol accuracy went *down* because the test got *harder*, not because the
  model got worse: 19 classes instead of 17 (a decimal point and a junk class),
  elastic distortion, shear, a wider range of sizes. The numbers to compare
  across versions are the expression rows, which are measured the same way in
  both.
- The HOG+SVM baseline was within 0.1 points of the CNN on the original's easier
  task and is now 5.6 points behind. On the harder, more realistic task the
  CNN's advantage is real.
- More marks are mis-counted than before (5.7% vs 2.8%) because touching marks
  are now cut apart, which sometimes cuts one symbol in two. That triples
  accuracy on genuinely touching input (12% -> 36%) and does not increase silent
  wrong answers, because every split raises a warning.
- Heavily overlapping strokes are still read correctly only 4% of the time. They
  are almost always flagged rather than answered, which is the point.

## What changed, and why

| # | Weakness | What was done |
|---|---|---|
| W1 | Never tested on real handwriting | `scripts/download_data.py` fetches MNIST (real digits) from several mirrors with SHA-256 checks, and documents HASYv2, EMNIST and CROHME with licences and drop-in paths. `data/MANIFEST.json` records what was actually obtained. A collect-your-own mode saves corrected symbols to `data/collected/`. **Operators are still synthetic: the real-symbol sources were unreachable from the build machine, and the report says so.** |
| W2 | Touching symbols silently merged | Wide marks are cut at vertical-projection valleys; a cut is kept only when the classifier is more confident about the pieces than the whole, and only when it is not already confident about the whole. Anything still suspicious produces a warning. |
| W3 | Digit `1` at 81% | The classifier gained a second image channel in which the glyph is *stretched* to fill the frame, so slant and curvature survive, plus nine geometric side-inputs (aspect ratio, height and width against the line, position against the baseline, ink density, pen width). `1` 81.4% -> 95.0%. |
| W4 | Noise returned an answer | A `?` (junk) class trained on noise, scribbles, fragments, smudges and letters; ink-coverage checks for blank and saturated images; and a floor on overall confidence below which no answer is offered. |
| W5 | Wrong answers looked confident | Probabilities are temperature-calibrated (ECE 0.0031), and the status policy turns weak symbols, close rivals, dropped marks and doubtful segmentation into visible warnings. |
| W6 | No decimal point | `.` is a real class; small round marks near the baseline survive speck removal and are not glued to the digit above; the parser handles decimals exactly with `Fraction`. |
| W7 | 2-swap decoder | Grammar-constrained beam search over the top-k per symbol, returning up to three ranked interpretations. Corrects any number of symbols and can drop a mark it believes is junk. |
| W8 | Photos needed a checkbox | The background is divided out by a heavily blurred copy, Otsu vs adaptive is chosen from the measured lighting spread, and tilt is corrected automatically. The checkbox became an optional override. Six lighting and pen cases now segment correctly where the old path needed a manual choice. |
| W9 | Engineering gaps | Pinned requirements, dev requirements, 103 tests, a stress suite, Dockerfile with healthcheck and a non-root user, waitress/gunicorn, upload and pixel caps, per-IP rate limit, `GET /health`, Makefile, ruff, GitHub Actions. |
| W10 | Synthetic-only evaluation, no intervals | Every proportion carries a 95% Wilson interval; junk rejection, per-category stress results and a silent-wrong headline are reported; `results/REPORT.md` is written automatically and keeps SYNTHETIC and REAL apart. |

## HTTP API

`POST /solve` keeps every field the original returned (`symbols`, `expression`,
`answer`, `error`, `corrected`) and adds `status`, `warnings`, `confidence`,
`candidates` and a per-symbol `top` (top-3 with probabilities).

```jsonc
{
  "expression": "12+34", "answer": "46", "corrected": false, "error": null,
  "status": "uncertain",
  "confidence": 0.802,
  "warnings": ["Not sure about 1 symbol(s): '1'. Tap one to correct it."],
  "candidates": [{"expression": "12+34", "answer": "46", "score": 0.52, "confidence": 0.8}],
  "symbols": [{"box": [38,69,61,81], "label": "1", "conf": 0.35, "alt": "/",
               "top": [["1",0.35],["/",0.21],["(",0.08]], "p_reject": 0.02,
               "kind": "glyph", "split": false}]
}
```

| Endpoint | Purpose |
|---|---|
| `POST /solve` | `{image, method?, grammar?}` -> the reading above. `method` is `auto` (default), `otsu` or `adaptive`. |
| `POST /resolve` | `{symbols, corrections}` -> re-read after the user fixes a symbol. No vision runs, so it returns instantly. |
| `POST /feedback` | `{image, label}` -> save a corrected crop to `data/collected/` for retraining. Opt-in; the page sends it only when the box is ticked. |
| `GET /health` | Liveness plus whether the model actually loaded, and the calibration temperature. |

Limits: 6 MB upload, 4 MP image, 48 symbols, 40 requests/minute per IP. Put a
real rate limiter in the reverse proxy for anything public.

## Test it on real handwriting

This is the number worth putting on a CV, and this project does not have it.

1. Ask 10+ people (not you) for 20 expressions each, on paper or a tablet.
2. Put the images in a folder with `labels.csv`: a header `filename,expression`,
   then rows like `img001.png,12+(3x4)`. `x`, `X`, `times` and `,` are mapped for you.
3. `python evaluate.py --real data/mine`
4. Keep it as a **test set only**, and quote it with the number of writers and
   whether any of them contributed training data.
5. To improve the model, collect a *separate* set from *other* writers into
   `data/collected/<class>/` (the web page does this when corrections are
   shared), then retrain. `train.py` mixes them in and prints how many it found.

## Files

| Path | Role |
|---|---|
| `mathsolver/config.py` | Every threshold, overridable with `MATHSOLVER_*` environment variables |
| `mathsolver/symbols.py` | Classes, the two-channel normalisation, geometric features, the procedural pen |
| `mathsolver/segment.py` | Lighting, deskew, components, touching-symbol splitting, decimal dots |
| `mathsolver/classify.py` | Model definition, temperature calibration, calibrated prediction |
| `mathsolver/grammar.py` | Incremental validity check that prunes the beam |
| `mathsolver/decode.py` | Grammar-constrained beam search |
| `mathsolver/parser.py` | Safe evaluator: precedence, brackets, unary minus, implicit multiplication, exact decimals. No `eval()` |
| `mathsolver/pipeline.py` | Status policy: `ok` / `uncertain` / `rejected`, warnings, confidence |
| `mathsolver/dataset.py` | Training data, including crops taken from rendered lines |
| `mathsolver/synth.py`, `mathsolver/stress.py` | Expression rendering and the stress cases |
| `mathsolver/report.py` | Wilson intervals, confusion matrix plot |
| `scripts/download_data.py` | Dataset fetcher with mirrors, checksums and licences |
| `train.py`, `evaluate.py` | Training with a HOG+SVM baseline; evaluation and `REPORT.md` |
| `app.py`, `static/index.html` | Server and the drawing page with tap-to-correct |
| `tests/`, `tests/stress/` | 103 unit tests and the stress suite |

## Known limits

- No real-handwriting score (see above). Operators have never been seen as human strokes.
- One line only: no stacked fractions, exponents, roots or multi-line working.
- Heavily overlapping strokes are usually refused rather than read.
- A printed `1` with no flag or serif often reads as junk, because the model is
  trained on handwriting; it is flagged, not answered wrongly.
- The rate limit is per process and in memory. It is a speed bump, not a defence.
