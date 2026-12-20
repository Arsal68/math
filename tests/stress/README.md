# Stress suite

Awkward inputs the solver must not get *confidently* wrong: touching and
overlapping symbols, tilt, thick and thin pens, uneven light and shadows, noise,
blank pages, decimals, printed fonts, and things that are not maths at all.

The cases are generated in `mathsolver/stress.py` so that `evaluate.py` and
pytest run exactly the same suite. Every case must end up either **correct** or
**flagged** (a warning, or a refusal). A wrong answer presented as `ok` is the
only real failure, and it is reported as its own headline number.

```bash
pytest tests/stress -q                        # quick: 6 cases per category
STRESS_PER_CATEGORY=25 pytest tests/stress    # the full sweep
STRESS_MAX_SILENT_WRONG=0.05 pytest tests/stress   # tighten the bar
```

A real-handwriting set cannot be generated, so it is not here. Collect one and
use `python evaluate.py --real data/mine`.
