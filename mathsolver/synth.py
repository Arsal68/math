"""Render whole expressions for evaluation and the stress suite (P0-6).

Everything here is *synthetic*: real handwritten digits (MNIST) placed on a line
together with code-drawn operators, then put through a configurable camera. It
is useful for regression testing and for stress cases that are hard to collect,
but a score measured here is not a real-handwriting score and the report says so.
"""
import cv2
import numpy as np

from .parser import ExprError, evaluate
from .symbols import NATURAL, make_symbol, vary_thickness


def random_tokens(rng, decimals=0.25, max_terms=4):
    """A random, evaluable expression as a list of single-character tokens."""
    while True:
        n = int(rng.integers(2, max_terms + 1))
        terms = []
        for _ in range(n):
            if rng.random() < decimals:
                whole = int(rng.integers(0, 30))
                frac = int(rng.integers(1, 10))
                terms.append(f"{whole}.{frac}")
            elif rng.random() < 0.6:
                terms.append(str(int(rng.integers(1, 100))))
            else:
                terms.append(str(int(rng.integers(1, 10))))
        ops = [str(rng.choice(list("+-*/"))) for _ in range(n - 1)]
        if n >= 3 and rng.random() < 0.35:
            i = int(rng.integers(0, n - 1))
            terms[i] = "(" + terms[i]
            terms[i + 1] += ")"
        s = terms[0] + "".join(o + t for o, t in zip(ops, terms[1:], strict=True))
        toks = list(s) + (["="] if rng.random() < 0.3 else [])
        try:
            v = evaluate(toks)
            if abs(v) < 10000 and v.denominator < 10 ** 6:
                return toks
        except (ExprError, ZeroDivisionError):
            pass


def _glyph(tok, line, digit_images, pool, rng, thickness=0, font=None):
    """One symbol as an ink mask, sized for a line of height `line`."""
    factor = NATURAL[tok][0]
    if font is not None:
        pad = int(line * 1.6) + 20
        img = np.zeros((pad, pad), np.uint8)
        scale = line / 22.0
        cv2.putText(img, tok, (10, int(line * 1.1)), font, scale, 255,
                    max(1, int(line * 0.06)), cv2.LINE_AA)
    elif tok.isdigit():
        m = vary_thickness(digit_images[pool[int(tok)][int(rng.integers(len(pool[int(tok)])))]], rng)
        ys, xs = np.nonzero(m)
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = line * rng.uniform(0.9, 1.1) / m.shape[0]
        img = cv2.resize(m, (max(2, round(m.shape[1] * s)), max(2, round(m.shape[0] * s))),
                         interpolation=cv2.INTER_AREA)
    else:
        img = make_symbol(tok, rng, S=line * factor * rng.uniform(0.9, 1.1))
    img = (img > 100).astype(np.uint8) * 255
    if thickness:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(thickness) + 1,) * 2)
        img = cv2.erode(img, el) if thickness < 0 else cv2.dilate(img, el)
    ys, xs = np.nonzero(img)
    if len(xs) == 0:
        return np.full((4, 4), 255, np.uint8)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render_expression(tokens, digit_images, pool, rng, line=None, gap=(10, 30),
                      thickness=0, rotate=0.0, blur=None, noise=4.0, font=None,
                      lighting=None, baseline_jitter=5):
    """Lay the symbols out on one line and run them through a simple camera.

    gap: pixel range between symbols; negative values make them touch or overlap.
    """
    line = float(line if line is not None else rng.uniform(60, 110))
    masks = [_glyph(t, line, digit_images, pool, rng, thickness, font) for t in tokens]
    H = int(line * 2.0) + 60
    W = 60 + sum(m.shape[1] for m in masks) + max(gap[1], 0) * len(masks) + 40
    canvas = np.zeros((H, W), np.uint8)
    x = 30
    for i, (tok, m) in enumerate(zip(tokens, masks, strict=True)):
        voff = NATURAL[tok][1] * line
        cy = H // 2 + voff + rng.integers(-baseline_jitter, baseline_jitter + 1)
        y0 = int(max(0, min(H - m.shape[0], cy - m.shape[0] / 2)))
        x = max(0, min(x, W - m.shape[1]))
        region = canvas[y0:y0 + m.shape[0], x:x + m.shape[1]]
        canvas[y0:y0 + m.shape[0], x:x + m.shape[1]] = np.maximum(region, m)
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        tight = tok.isdigit() and nxt.isdigit()
        lo, hi = gap
        step = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        if tight and hi > 6:
            step = int(rng.integers(max(lo, 4), max(lo + 1, 14)))
        x += m.shape[1] + step
    canvas = canvas[:, :min(W, x + 30)]

    if rotate:
        h, w = canvas.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rotate, 1.0)
        canvas = cv2.warpAffine(canvas, M, (w, h), borderValue=0)

    img = (255 - canvas).astype(np.float32)
    if lighting is not None:
        img *= lighting(img.shape)
    sigma = blur if blur is not None else rng.uniform(0.5, 1.2)
    if sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    if noise:
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---- lighting models used by the stress suite -------------------------
def side_shadow(strength=0.62):
    def f(shape):
        g = np.tile(np.linspace(1 - strength, 1.0, shape[1]), (shape[0], 1))
        return g.astype(np.float32)
    return f


def hard_shadow(strength=0.55, at=0.45):
    def f(shape):
        g = np.ones(shape, np.float32)
        cut = int(shape[1] * at)
        g[:, :cut] = 1 - strength
        k = max(3, (shape[1] // 40) | 1)
        return cv2.GaussianBlur(g, (k, k), 0)
    return f


def vignette(strength=0.55):
    def f(shape):
        yy, xx = np.indices(shape)
        r = ((yy - shape[0] / 2) / (shape[0] / 2)) ** 2 + ((xx - shape[1] / 2) / (shape[1] / 2)) ** 2
        return (1 - strength * np.clip(r, 0, 1)).astype(np.float32)
    return f


FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
         cv2.FONT_HERSHEY_SCRIPT_COMPLEX]


def junk_image(rng, shape=(220, 700)):
    """Something that is not handwritten maths: blank, noise, scribble or writing."""
    kind = int(rng.integers(0, 5))
    img = np.full(shape, 255, np.uint8)
    if kind == 0:                                   # blank
        return np.clip(img - rng.integers(0, 6), 0, 255).astype(np.uint8), "blank"
    if kind == 1:                                   # salt and pepper noise
        return (rng.random(shape) * 255).astype(np.uint8), "noise"
    if kind == 2:                                   # scribble
        pts = rng.integers([30, 30], [shape[1] - 30, shape[0] - 30], (int(rng.integers(6, 20)), 2))
        cv2.polylines(img, [pts.astype(np.int32)], False, 0, int(rng.integers(4, 14)), cv2.LINE_AA)
        return img, "scribble"
    if kind == 3:                                   # words, not maths
        word = str(rng.choice(["hello", "banana", "wednesday", "pages", "regards"]))
        cv2.putText(img, word, (30, int(shape[0] * 0.65)), int(rng.integers(0, 6)),
                    shape[0] / 70.0, 0, max(2, shape[0] // 40), cv2.LINE_AA)
        return img, "words"
    smudge = np.full(shape, 255, np.uint8)          # smudges and blobs
    for _ in range(int(rng.integers(2, 7))):
        c = (int(rng.integers(40, shape[1] - 40)), int(rng.integers(30, shape[0] - 30)))
        cv2.ellipse(smudge, c, (int(rng.integers(10, 60)), int(rng.integers(8, 40))),
                    float(rng.uniform(0, 180)), 0, 360, 0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(smudge, (0, 0), 2), "smudges"
