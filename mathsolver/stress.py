"""The stress suite: the awkward inputs the system must not get confidently wrong (P0-6).

Each case carries its truth, or None when the right behaviour is to refuse. The
rule for every case is the same: be correct, or say you are not sure. A wrong
answer presented as "ok" is the failure this suite exists to count.
"""
import numpy as np

from .synth import (
    FONTS,
    hard_shadow,
    junk_image,
    random_tokens,
    render_expression,
    side_shadow,
    vignette,
)

CATEGORIES = ["touching", "overlapping", "rotation", "thick_pen", "thin_pen",
              "uneven_lighting", "shadow", "noise", "blank", "decimals",
              "unusual_fonts", "not_maths"]


def _tokens(rng, decimals=0.0, max_terms=3):
    return random_tokens(rng, decimals=decimals, max_terms=max_terms)


def build_cases(digit_images, digit_labels, per_category=25, seed=7):
    """[(category, image, truth_tokens_or_None), ...]"""
    rng = np.random.default_rng(seed)
    pool = {d: np.where(digit_labels == d)[0] for d in range(10)}
    out = []

    def add(cat, img, truth):
        out.append((cat, img, truth))

    for _ in range(per_category):                       # symbols that touch
        t = _tokens(rng)
        add("touching", render_expression(t, digit_images, pool, rng, gap=(-6, 0)), t)
    for _ in range(per_category):                       # strokes that overlap
        t = _tokens(rng)
        add("overlapping", render_expression(t, digit_images, pool, rng, gap=(-14, -6),
                                             thickness=1), t)
    for _ in range(per_category):                       # tilted +/- 10 degrees
        t = _tokens(rng)
        add("rotation", render_expression(t, digit_images, pool, rng,
                                          rotate=float(rng.uniform(-10, 10))), t)
    for _ in range(per_category):                       # marker pen
        t = _tokens(rng)
        add("thick_pen", render_expression(t, digit_images, pool, rng, thickness=4,
                                           gap=(14, 34)), t)
    for _ in range(per_category):                       # fine liner
        t = _tokens(rng)
        add("thin_pen", render_expression(t, digit_images, pool, rng, thickness=-2,
                                          blur=0.6), t)
    for _ in range(per_category):                       # gradient / vignette
        t = _tokens(rng)
        light = side_shadow(float(rng.uniform(.4, .7))) if rng.random() < .5 \
            else vignette(float(rng.uniform(.4, .65)))
        add("uneven_lighting", render_expression(t, digit_images, pool, rng, lighting=light), t)
    for _ in range(per_category):                       # a hard shadow edge
        t = _tokens(rng)
        add("shadow", render_expression(t, digit_images, pool, rng,
                                        lighting=hard_shadow(float(rng.uniform(.4, .6)),
                                                             float(rng.uniform(.3, .6)))), t)
    for _ in range(per_category):                       # sensor noise
        t = _tokens(rng)
        add("noise", render_expression(t, digit_images, pool, rng,
                                       noise=float(rng.uniform(14, 30))), t)
    for _ in range(max(4, per_category // 3)):          # nothing written
        shape = (int(rng.integers(160, 260)), int(rng.integers(400, 800)))
        img = np.full(shape, 255, np.uint8)
        add("blank", np.clip(img - rng.integers(0, 8), 0, 255).astype(np.uint8), None)
    for _ in range(per_category):                       # decimal points
        t = _tokens(rng, decimals=1.0, max_terms=2)
        add("decimals", render_expression(t, digit_images, pool, rng), t)
    for _ in range(per_category):                       # printed, not handwritten
        t = _tokens(rng)
        add("unusual_fonts", render_expression(t, digit_images, pool, rng,
                                               font=int(rng.choice(FONTS)), gap=(12, 28)), t)
    for _ in range(per_category):                       # not maths at all
        img, _kind = junk_image(rng, (int(rng.integers(160, 260)), int(rng.integers(400, 800))))
        add("not_maths", img, None)
    return out


def judge(result, truth, answer_of):
    """Classify one outcome.

    Returns one of:
      correct        right answer (or correctly refused)
      flagged_wrong  wrong or missing, but the user was told something is off
      silent_wrong   wrong answer presented as "ok" -- the failure mode that matters
    """
    status = result.get("status")
    answer = result.get("answer")
    if truth is None:                                   # should refuse
        if answer is None or status == "rejected":
            return "correct"
        return "silent_wrong" if status == "ok" else "flagged_wrong"
    want = answer_of(truth)
    if answer is not None and want is not None and answer == want:
        return "correct"
    return "silent_wrong" if status == "ok" else "flagged_wrong"
