# A plain-language guide to the handwritten math solver

This guide assumes no machine-learning background. It explains what the program
does, how to run it, how it works inside, what its scores actually mean, and what
it still cannot do.

---

## 1. What it does

You write a sum by hand — on the web page with a mouse, finger or stylus, or on
paper that you photograph — and the program tells you three things:

1. **what it thinks you wrote**, symbol by symbol,
2. **how sure it is** about each symbol and about the whole reading,
3. **the answer**, worked out exactly.

It understands the digits `0` to `9`, the operators `+ - * /`, brackets `( )`,
an equals sign, and a decimal point.

The thing that makes this version different from the usual demo is the second
item. A program that is wrong 10% of the time but *tells you which 10%* is far
more useful than one that is wrong 5% of the time and never says so. So the
central promise here is:

> **It should never give you a wrong answer while looking confident.**

Every reading comes back with one of three labels:

| Label | What it means | What you see |
|---|---|---|
| **ok** | Everything was read clearly and there is one obvious reading. | Green. Just the answer. |
| **uncertain** | Here is an answer, but something is off — a symbol it is unsure about, a rival reading with a different answer, marks that may be touching, or a gap where a symbol might be missing. | Amber, with the specific reason written out. |
| **rejected** | This does not look like handwritten maths: a blank page, noise, a scribble, or marks it cannot read at all. | Red, and **no answer at all**. |

On the last measured run, wrong answers that slipped through wearing the green
`ok` label happened **1.8% of the time**. Everything else that was wrong was
either flagged or refused.

---

## 2. Getting it running

You need Python 3.11 or newer. Four commands:

```bash
pip install -r requirements.txt     # install the libraries (a few minutes)
python scripts/download_data.py     # fetch the handwriting data
python train.py                     # teach the model (about 13 minutes)
python app.py                       # open http://127.0.0.1:5000
```

If you would rather not install anything, Docker does all of it:

```bash
docker build -t math-solver .
docker run --rm -p 8000:8000 math-solver     # then open http://127.0.0.1:8000
```

`make help` lists shortcuts for everything above, plus `make test`,
`make evaluate` and `make serve`.

### Using the page

- Write a sum, press **Solve**.
- Each symbol gets a small box showing what it was read as and a percentage.
- **If a symbol is wrong, tap it** and pick the right one. The answer updates
  immediately — it does not re-examine the picture, it just re-does the sum with
  your correction, so it is instant.
- Tick **Share my corrections** and your corrections are saved into
  `data/collected/` so the model can be retrained on them later. It is off by
  default and nothing is sent anywhere outside your own machine.
- The lighting drop-down normally says *automatic* and you can ignore it. The
  older version of this project made you tick a box when a photo was unevenly
  lit; now it works that out itself.

---

## 3. How it works, step by step

It is not one big model that looks at a picture and produces a number. It is a
chain of eight steps, each of which can be inspected and tested on its own.

**Step 1 — Even out the lighting.** A phone photo is often brighter on one side,
or has a shadow across it. The program makes a heavily blurred copy of the image
— which captures the lighting but not the writing — and divides the original by
it. Shadows cancel out and the paper comes back an even white.

**Step 2 — Separate ink from paper.** Every pixel is sorted into "ink" or
"paper". Two methods are available: one picks a single brightness cut-off for the
whole image, the other picks a different cut-off for each small region. The
program measures how uneven the lighting still is and chooses. Measured on six
lighting and pen conditions, this picks correctly every time, which is why the
checkbox is gone.

**Step 3 — Straighten it.** If you photographed the page at an angle, the symbols
sit on a slope. The program fits a straight line through the centres of the
symbols, works out the slope, and rotates the image back. Beyond about 12 degrees
it refuses to straighten and warns you instead, because at that point other
assumptions start to break.

**Step 4 — Find the separate symbols.** Blobs of connected ink become candidate
symbols. Three things make this harder than it sounds:

- *Specks.* Dust and pen dots must be thrown away — but a decimal point is also
  a tiny dot. So small round marks near the bottom of the line are kept and
  marked as possible decimal points, and only truly tiny flecks are discarded.
  The old version deleted them, which is why it read "1.5+2" as "125+2".
- *Symbols drawn in several strokes.* An `=` is two separate bars and a `+` is
  two separate lines, so blobs that sit directly above one another get joined
  back together — while being careful not to glue a decimal point onto the digit
  above it.
- *Symbols that touch.* If your `1` and `2` touch, they arrive as one blob. See
  the next step.

**Step 5 — Cut apart marks that are stuck together.** For a blob that is much
wider than the others, the program counts how much ink there is in each vertical
column and looks for the thinnest places — the natural joins. It then *asks the
classifier*: are you more confident about these pieces than you were about the
whole thing? Only then is the cut kept. And if the classifier was already
confident that the wide blob is a single symbol — a long minus sign, say — no cut
is attempted at all. This tripled accuracy on genuinely touching writing (from
12% to 36%). When a blob still looks wrong, you get a warning rather than a
guess.

**Step 6 — Recognise each symbol.** Each symbol is handed to a small neural
network in three forms at once:

- the symbol shrunk into a 28×28 square the way the standard handwriting dataset
  does it;
- the same symbol *stretched* to fill the square. This sounds odd but it is the
  fix for the single worst bug in the old version. A `1`, a `/`, a `(` and a `)`
  are all tall and thin, so when squashed into a small square they became two or
  three pixels wide and looked identical. Stretched to fill the frame, a `1` is a
  bold upright bar, a `/` is a bold diagonal and a `(` is a bold curve — obviously
  different. The digit `1` went from 81% correct to **95%**;
- nine measurements that the pictures throw away: how tall and wide the symbol is
  compared with its neighbours, where it sits relative to the line (a decimal
  point sits low, an equals sign sits in the middle), how dense the ink is, and
  how thick the pen was.

The network also has a "none of the above" class, trained on noise, scribbles,
half-drawn strokes, smudges and letters. This is what lets it say *this is not
maths* instead of answering anyway. The old version, given pure random noise,
confidently replied `2`.

**Step 7 — Make the confidence figures honest.** Neural networks are
characteristically over-sure of themselves: a raw score of 0.95 might only be
right 80% of the time. After training, the program finds a single number that
divides all the scores to bring them into line, checked on data the model never
trained on. After this adjustment, the gap between claimed confidence and actual
accuracy is **0.003** — so "90% sure" really does mean right about nine times in
ten. Without this, every warning threshold in the program would be meaningless.

**Step 8 — Choose the reading, then do the sum.** The classifier offers several
possibilities per symbol. The program searches combinations of them for the most
*probable* reading that is also a *valid* sum, abandoning dead ends as soon as
they become impossible (nothing can follow `=`, `)` needs a matching `(`, a
number cannot have two decimal points). It returns up to three ranked readings.
If the best two give different answers and are nearly equally likely, you are
told so.

Finally the sum is worked out by a hand-written calculator that handles
precedence, brackets, negative numbers and implicit multiplication like `2(3+4)`.
It never uses Python's `eval`, which would run whatever it was given — there is
an automated test that inspects the code to make sure no one reintroduces it.
Arithmetic uses exact fractions, so `0.1+0.2` is `0.3` and not
`0.30000000000000004`.

---

## 4. What the numbers mean, and what you may honestly claim

Run `python evaluate.py` and you get `results/REPORT.md`. The important thing to
understand is **what the test data is**:

| | Is it real handwriting? |
|---|---|
| The digits `0`-`9` | **Yes.** Real digits written by real people (the MNIST collection). The people who wrote the training digits and those who wrote the test digits are different groups, so the digit scores are not inflated by seeing the same hand twice. |
| The operators `+ - * / ( ) = .` | **No. Drawn by code.** A small program draws them with wobble, varying thickness, slant and rotation. It is a decent imitation, but nobody's hand ever wrote them. |
| Whole expressions | **Mixed.** Real digits and drawn operators, arranged by code. |

So the honest sentence about this project is:

> *"On synthetic expressions made of real handwritten digits and code-drawn
> operators, it reads 89.7% of expressions correctly (95% confidence interval
> 87.0–91.9, 600 expressions), and shows a wrong answer without warning 1.7% of
> the time. It has never been tested on handwriting written by a person end to
> end."*

What you may **not** say is "89.7% accurate on handwriting". The report file says
this in its own words, in its own section, so the caveat travels with the number.

Three other things worth understanding:

- **The confidence intervals.** 89.7% out of 600 tests does not mean exactly
  89.7%. The interval 87.0–91.9 says the true rate is very probably in that
  band. If someone reports an accuracy with no interval and no sample size, you
  cannot tell a real improvement from luck.
- **Symbol accuracy went down, and that is fine.** The old version scored 98.1%
  on single symbols; this one scores 95.8%. The test changed: there are now 19
  categories instead of 17 (a decimal point and a junk class were added), and the
  symbols are distorted far more aggressively. Harder exam, lower mark. The
  comparison that is fair is the whole-expression one, measured the same way in
  both versions, and that went **up** (85.8% → 89.7%).
- **The simple baseline matters.** A much older, simpler technique (counting edge
  directions and drawing a straight dividing line) was used as a control. In the
  original project it scored 98.0% against the network's 98.1% — in other words,
  the neural network was earning almost nothing. On this harder, more realistic
  task the gap is 90.2% against 95.8%. Keeping a dumb baseline around is the only
  way to know whether the clever thing is doing any work.

---

## 5. What it still cannot do

- **It has never read a human-written operator.** This is the biggest gap. The
  datasets that contain real handwritten `+` and `=` signs (HASYv2, CROHME) could
  not be downloaded from the machine this was built on — they are blocked or need
  registration. The downloader knows about them, records that they were missing,
  and will mix them in automatically if you drop them into `data/`.
- **One line only.** No stacked fractions, powers, square roots, or working
  spread over several lines.
- **Badly overlapping strokes.** When symbols are written on top of one another
  it gets them right about 4% of the time — but it says so, which is why that
  case produces a warning rather than a wrong answer.
- **Printed text is out of its world.** It learned handwriting. A printed `1`
  with no flag at the top is often read as "not a symbol". It is flagged, not
  answered wrongly, but it is still a miss.
- **The rate limiter is a speed bump,** not a defence. It counts requests inside
  one process and in memory. Anything public needs a real one in front.

---

## 6. How to make it genuinely better

In order of value:

1. **Get real handwriting.** Ask 10 or more people for 20 expressions each,
   photograph them, and put them in a folder with a `labels.csv` listing each
   filename and what it says. Then:
   ```bash
   python evaluate.py --real data/mine
   ```
   Keep that set for testing *only* and never train on it. This single step turns
   the project from "promising" into "measured".
2. **Collect real symbols from different people** into `data/collected/`, which
   happens automatically when users share corrections on the web page. Retraining
   picks them up and prints how many it found. Use different writers from the
   test set.
3. **Fetch HASYv2 or CROHME** on a machine that can reach them, extract into
   `data/`, and retrain. That removes the drawn-operator caveat entirely.
4. **Tighten the segmentation.** Mis-counting the marks accounts for most
   remaining failures. Cutting touching symbols apart is the weakest link.

---

## 7. If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `No trained model at model/math_cnn.keras` | Run `python train.py`. |
| `MNIST is not downloaded yet` | Run `python scripts/download_data.py --only mnist`. |
| Downloads fail | Every mirror is tried in turn and checked against a known fingerprint. If all fail, download the four MNIST files by hand into `data/mnist/` and run it again — it will verify them and carry on. |
| Everything comes back `uncertain` | Usually the writing is small or faint relative to the image. Write larger, or crop closer. The reasons listed under the amber banner say which check tripped. |
| The answer is wrong but the symbols look right | Tap the wrong symbol and correct it; if the symbols really are all right, that is a parser bug and `tests/test_parser.py` is where to add the failing case. |
| It is slow | About 60 ms per image on two CPU cores. If it is much slower, the model is probably being reloaded from disk on every request — make sure the server process stays alive rather than starting per request. |
| A threshold feels wrong | They all live in `mathsolver/config.py` and can be changed without touching code, e.g. `MATHSOLVER_LOW_CONF=0.5 python app.py`. |
