"""Build training data: real handwritten digits + synthetic operators + junk (P0-1, P0-2).

Every sample is generated *as if it sat on a line of writing*: a line height is
drawn first, the glyph is sized and placed the way that class naturally appears
on a line, and the geometric side-inputs are measured from the result with the
very same function the live pipeline uses. Train-time and serve-time features
therefore come from identical code.

What is real and what is not:
  digits 0-9   real human handwriting (MNIST), writer-disjoint train/test split
  + - * / ( ) = .   procedurally drawn strokes -- NOT real handwriting
  ?            junk: noise, scribbles, fragments, smudges, non-maths glyphs
Any real symbol images found in data/ (HASYv2, rendered CROHME, or samples you
collected yourself) are mixed in automatically and reported by train.py.
"""
import glob
import os

import cv2
import numpy as np

from .config import IMG, N_GEOM
from .symbols import (
    C2I,
    CLASSES,
    DIGITS,
    NATURAL,
    REJECT,
    elastic,
    geom_features,
    make_reject,
    make_symbol,
    render,
    shear_rotate,
    stroke_width,
    thicken,
    vary_thickness,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")

# file-system safe folder name per class, used by data/collected/ and CROHME rendering
SAFE = {"+": "plus", "-": "minus", "*": "times", "/": "div", "(": "lpar", ")": "rpar",
        "=": "eq", ".": "dot", REJECT: "junk"}
SAFE.update({d: d for d in DIGITS})
UNSAFE = {v: k for k, v in SAFE.items()}


def camera(mask, rng):
    """Blur, noise and re-threshold at the mask's current size: the canvas/photo path."""
    if not mask.any():
        return mask
    img = 255 - cv2.copyMakeBorder(mask, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    sigma = rng.uniform(0.4, 0.035 * max(mask.shape) + 0.6)
    img = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
    img = np.clip(img + rng.normal(0, rng.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw if bw.any() else mask


def _fit_height(mask, px, rng):
    """Scale a mask so its height is about `px` pixels."""
    h, w = mask.shape
    s = px / max(h, 1)
    out = cv2.resize(mask, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)
    return (out > 100).astype(np.uint8) * 255


def make_sample(cls, rng, digit_pool=None, real_pool=None):
    """One training example: ((28,28,2) image, (N_GEOM,) geometry, class index)."""
    line = float(rng.uniform(28, 140))              # height of a digit on this line
    factor, voff, vjit = NATURAL[cls]

    if real_pool is not None and cls in real_pool and len(real_pool[cls]) and rng.random() < 0.5:
        mask = real_pool[cls][int(rng.integers(len(real_pool[cls])))].copy()
        mask = _fit_height(mask, line * factor * rng.uniform(.85, 1.15), rng)
    elif cls in DIGITS:
        idx = digit_pool[int(cls)][int(rng.integers(len(digit_pool[int(cls)])))]
        mask = vary_thickness(idx, rng)
        mask = _fit_height(mask, line * rng.uniform(.85, 1.15), rng)
    elif cls == REJECT:
        mask = make_reject(rng, S=line * rng.uniform(.3, 1.3))
    else:
        mask = make_symbol(cls, rng, S=line * factor * rng.uniform(.85, 1.15))

    if rng.random() < 0.55:
        mask = elastic(mask, rng)
    if rng.random() < 0.55:
        mask = shear_rotate(mask, rng)
    mask = thicken(mask, rng)
    mask = camera(mask, rng)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return make_sample(cls, rng, digit_pool, real_pool)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = mask.shape
    cy = (voff + rng.normal(0, vjit)) * line         # line centre is the origin
    g = geom_features(w, h, cy, int((mask > 0).sum()), stroke_width(mask), line, 0.0)
    return render(mask), g, C2I[cls]


def load_real_symbols(verbose=True):
    """Any real handwritten symbol images sitting in data/ (P0-1).

    Looks in data/collected/<class>/, data/crohme/symbols/ and data/hasy/.
    Returns {class: [mask, ...]} with ink = 255. Silently empty when there are none.
    """
    pool, counts = {}, {}
    roots = [os.path.join(DATA, "collected"), os.path.join(DATA, "crohme", "symbols"),
             os.path.join(DATA, "hasy", "symbols")]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for path in glob.glob(os.path.join(root, "**", "*.png"), recursive=True):
            stem = os.path.basename(os.path.dirname(path))
            if stem not in UNSAFE:
                stem = os.path.basename(path).split("_")[0]
            cls = UNSAFE.get(stem)
            if cls is None:
                continue
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                continue
            if img.mean() > 127:                      # dark ink on light paper
                img = 255 - img
            m = (img > 60).astype(np.uint8) * 255
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            pool.setdefault(cls, []).append(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
            counts[cls] = counts.get(cls, 0) + 1
    if verbose and counts:
        print("  real symbol images found:", ", ".join(f"{k}:{v}" for k, v in sorted(counts.items())))
    return pool, counts


def build(digit_images, digit_labels, n_per_class, seed, real_pool=None, reject_mult=2.0):
    """Balanced dataset: n_per_class of every class (REJECT gets reject_mult x more)."""
    rng = np.random.default_rng(seed)
    pool = {d: np.where(digit_labels == d)[0] for d in range(10)}
    pool = {d: digit_images[idx] for d, idx in pool.items()}
    X, G, y = [], [], []
    for cls in CLASSES:
        n = int(n_per_class * (reject_mult if cls == REJECT else 1))
        for _ in range(n):
            im, g, lab = make_sample(cls, rng, pool, real_pool)
            X.append(im)
            G.append(g)
            y.append(lab)
    X = np.asarray(X, np.float32)
    G = np.asarray(G, np.float32)
    y = np.asarray(y, np.int64)
    p = rng.permutation(len(y))
    return X[p], G[p], y[p]


def build_from_expressions(digit_images, digit_labels, target_per_class, seed=0,
                           max_expressions=6000, verbose=True):
    """Training crops taken from *rendered lines*, segmented by the real pipeline.

    Generating symbols one at a time is convenient but subtly wrong: at serve
    time a symbol is cropped out of a whole line that was thresholded as a whole,
    so its stroke weight and its measured context come from the line, not from
    the glyph alone. Training on isolated glyphs alone leaves a gap between the
    two. These samples close it: an expression is rendered, run through the real
    binarisation and segmentation, and kept only when the number of marks found
    matches the number of symbols written -- so every crop is correctly labelled.
    """
    from .segment import segment_image
    from .symbols import features_for
    from .synth import random_tokens, render_expression

    rng = np.random.default_rng(seed)
    pool = {d: np.where(digit_labels == d)[0] for d in range(10)}
    want = {c: target_per_class for c in CLASSES if c != REJECT}
    X, G, y = [], [], []
    tried = kept = 0
    for _ in range(max_expressions):
        if not any(v > 0 for v in want.values()):
            break
        tried += 1
        toks = random_tokens(rng, decimals=0.35, max_terms=4)
        img = render_expression(toks, digit_images, pool, rng,
                                gap=(int(rng.integers(4, 16)), int(rng.integers(18, 34))),
                                thickness=int(rng.integers(-1, 3)),
                                rotate=float(rng.normal(0, 3)),
                                noise=float(rng.uniform(2, 14)))
        parts, _info, _warn = segment_image(img, "auto", classifier=None)
        if len(parts) != len(toks):
            continue                       # ambiguous alignment: throw it away
        feats = features_for(parts)
        for part, g, tok in zip(parts, feats, toks, strict=True):
            if want.get(tok, 0) <= 0:
                continue
            X.append(render(part["mask"]))
            G.append(g)
            y.append(C2I[tok])
            want[tok] -= 1
            kept += 1
    if verbose:
        short = {c: v for c, v in want.items() if v > 0}
        print(f"  line-rendered crops: {kept} from {tried} expressions"
              + (f"; short of target for {short}" if short else ""))
    if not X:
        return (np.zeros((0, IMG, IMG, 2), np.float32), np.zeros((0, N_GEOM), np.float32),
                np.zeros((0,), np.int64))
    return np.asarray(X, np.float32), np.asarray(G, np.float32), np.asarray(y, np.int64)
