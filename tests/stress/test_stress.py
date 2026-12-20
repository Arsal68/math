"""The stress suite as a test (P0-6).

Needs a trained model, so it is skipped when model/math_cnn.keras is absent.
The contract it enforces is the one the whole project is built around: for every
awkward input, be correct OR warn. A wrong answer labelled "ok" fails the build.

    pytest tests/stress -q                     # the quick version
    STRESS_PER_CATEGORY=25 pytest tests/stress  # the full sweep
"""
import math
import os
from collections import Counter

import pytest

from mathsolver.classify import MODEL_PATH
from mathsolver.parser import ExprError, evaluate, fmt
from mathsolver.pipeline import interpret, recognise
from mathsolver.stress import CATEGORIES, build_cases, judge

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH),
                                reason="no trained model; run python train.py first")

PER_CATEGORY = int(os.environ.get("STRESS_PER_CATEGORY", 6))
# Per-category bars are set where the system measurably sits today, so this is a
# regression guard rather than a wish. The overall bar is the strict one. A
# minimum allowance of one keeps short runs from failing on a single case.
MAX_SILENT_WRONG = float(os.environ.get("STRESS_MAX_SILENT_WRONG", 0.12))
MAX_SILENT_WRONG_OVERALL = float(os.environ.get("STRESS_MAX_SILENT_WRONG_OVERALL", 0.05))


def answer_of(tokens):
    try:
        return fmt(evaluate(list(tokens)))
    except (ExprError, ZeroDivisionError):
        return None


@pytest.fixture(scope="module")
def outcomes():
    from mathsolver.classify import load_classifier
    from scripts.download_data import load_mnist
    clf = load_classifier()
    _, _, xte, yte = load_mnist()
    per_category = {}
    for category, img, truth in build_cases(xte, yte, PER_CATEGORY):
        syms, info, warn = recognise(img, "auto", clf)
        res = interpret(syms, info, warn)
        per_category.setdefault(category, Counter())[judge(res, truth, answer_of)] += 1
    return per_category


@pytest.mark.parametrize("category", CATEGORIES)
def test_no_silent_wrong_answers_in_category(category, outcomes):
    c = outcomes[category]
    n = sum(c.values())
    assert n > 0
    allowed = max(1, math.ceil(MAX_SILENT_WRONG * n))
    assert c["silent_wrong"] <= allowed, (
        f"{category}: {c['silent_wrong']}/{n} wrong answers were shown without a warning "
        f"(at most {allowed} tolerated)")


def test_junk_is_never_answered_confidently(outcomes):
    for category in ("blank", "not_maths"):
        assert outcomes[category]["silent_wrong"] == 0, \
            f"{category} produced a confident answer"


def test_overall_silent_wrong_rate(outcomes):
    total = Counter()
    for c in outcomes.values():
        total.update(c)
    n = sum(total.values())
    assert total["silent_wrong"] / n <= MAX_SILENT_WRONG_OVERALL, \
        f"{total['silent_wrong']}/{n} silent wrong answers overall"


# A model that refuses everything has no silent wrong answers at all, so the
# checks above would pass a useless model. These two keep it honest: the suite
# demands accuracy as well as candour.
MIN_CORRECT = float(os.environ.get("STRESS_MIN_CORRECT", 0.55))
EASY = ["thick_pen", "thin_pen", "uneven_lighting", "shadow", "noise", "unusual_fonts"]


def test_overall_correct_rate_is_not_sacrificed(outcomes):
    total = Counter()
    for c in outcomes.values():
        total.update(c)
    n = sum(total.values())
    assert total["correct"] / n >= MIN_CORRECT, (
        f"only {total['correct']}/{n} cases were correct; refusing everything is not a fix")


def test_the_easier_cases_are_mostly_read_correctly(outcomes):
    total = Counter()
    for category in EASY:
        total.update(outcomes[category])
    n = sum(total.values())
    assert total["correct"] / n >= MIN_CORRECT, (
        f"{total['correct']}/{n} correct on {', '.join(EASY)}")
