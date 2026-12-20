"""Symbol classes, the two-channel normalisation, geometric side-inputs,
and the procedural "pen" used to draw operators and junk for training.

The original project normalised every symbol MNIST-style: tight crop, longest
side scaled to 20 px, centred by centre of mass. That keeps aspect ratio, but a
thin glyph ends up only two or three pixels wide, which is why '1', '/', '(' and
')' collapsed onto each other (W3). Two things are added here:

  * a second image channel in which the glyph is *stretched* to fill the frame,
    so slant and curvature survive (a '1' becomes a bar, a '/' a bold diagonal,
    a '(' a bold curve);
  * a nine-number geometric vector carrying what both views throw away -- size
    and position relative to the rest of the line, aspect ratio, ink density and
    stroke width.
"""
import cv2
import numpy as np

from .config import BOX, IMG, N_GEOM, STRETCH

DIGITS = list("0123456789")
OPS = ["+", "-", "*", "/", "(", ")", "=", "."]
REJECT = "?"                     # the "none of the above" class (W4)
CLASSES = DIGITS + OPS + [REJECT]
C2I = {c: i for i, c in enumerate(CLASSES)}
REJECT_IDX = C2I[REJECT]
MATH_CLASSES = DIGITS + OPS      # everything that may appear in an expression

# Natural geometry of each class relative to the height of a digit on the same
# line: (size factor passed to the pen, vertical offset of the centre, jitter).
NATURAL = {
    "+": (0.60, 0.00, 0.10), "-": (0.50, 0.00, 0.10), "*": (0.55, -0.05, 0.12),
    "/": (1.00, 0.00, 0.10), "(": (1.15, 0.00, 0.10), ")": (1.15, 0.00, 0.10),
    "=": (0.60, 0.00, 0.10), ".": (0.17, 0.42, 0.07),
}
for _d in DIGITS:
    NATURAL[_d] = (1.00, 0.00, 0.08)
NATURAL[REJECT] = (0.70, 0.00, 0.45)


# ----------------------------------------------------------------------
# normalisation: mask -> network input
# ----------------------------------------------------------------------
def _mnist_view(crop):
    """Original behaviour: longest side to BOX px, centred by centre of mass."""
    h, w = crop.shape
    s = BOX / max(h, w)
    r = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((IMG, IMG), np.uint8)
    y0, x0 = (IMG - r.shape[0]) // 2, (IMG - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    m = cv2.moments(out)
    if m["m00"] > 0:
        dx = IMG / 2 - 0.5 - m["m10"] / m["m00"]
        dy = IMG / 2 - 0.5 - m["m01"] / m["m00"]
        out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (IMG, IMG))
    return out


def _stretch_view(crop):
    """Aspect-destroying view: the glyph fills a STRETCH x STRETCH box.

    This is what lets the network see that a '/' is slanted and a '(' is curved
    even when the original glyph was only a few pixels wide.
    """
    r = cv2.resize(crop, (STRETCH, STRETCH), interpolation=cv2.INTER_AREA)
    out = np.zeros((IMG, IMG), np.uint8)
    p = (IMG - STRETCH) // 2
    out[p:p + STRETCH, p:p + STRETCH] = r
    return out


def render(mask):
    """Binary ink mask -> (IMG, IMG, 2) float32 in [0, 1]."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return np.zeros((IMG, IMG, 2), np.float32)
    crop = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    return np.stack([_mnist_view(crop), _stretch_view(crop)], -1).astype(np.float32) / 255.0


# Kept under the old name so existing notebooks and the --real flow still work.
def normalize_symbol(mask, box=BOX, size=IMG):
    """Backwards-compatible single-channel MNIST-style normalisation."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    crop = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    return _mnist_view(crop).astype(np.float32) / 255.0


# ----------------------------------------------------------------------
# geometric side-inputs
# ----------------------------------------------------------------------
def stroke_width(mask):
    """Rough pen width in pixels, from the distance transform of the ink."""
    if mask.size == 0 or not mask.any():
        return 1.0
    # pad with background: without it a fully-inked crop has no zero pixel and
    # the distance transform returns infinity.
    m = cv2.copyMakeBorder((mask > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    v = dt[dt > 0]
    return float(2.0 * np.percentile(v, 85)) if v.size else 1.0


def geom_features(w, h, cy, ink, stroke, line_scale, line_cy):
    """Nine numbers describing a symbol in the context of its line.

    Deliberately scale-free: everything is divided by `line_scale`, the typical
    glyph height on the line, so the same vector comes out of a phone photo and a
    canvas drawing. The same function is used in training and at inference.
    """
    ls = max(1.0, float(line_scale))
    h = max(1.0, float(h))
    w = max(1.0, float(w))
    top, bot = cy - h / 2.0, cy + h / 2.0
    f = [
        np.clip(np.log(w / h), -2.5, 2.5) / 2.5,          # aspect ratio
        np.clip(h / ls, 0, 2.0) - 1.0,                    # height vs the line
        np.clip(w / ls, 0, 2.0) - 1.0,                    # width vs the line
        np.clip((cy - line_cy) / ls, -1.5, 1.5),          # centre vs the baseline
        np.clip((top - line_cy) / ls, -1.5, 1.5),         # top edge
        np.clip((bot - line_cy) / ls, -1.5, 1.5),         # bottom edge
        np.clip(ink / (w * h), 0, 1.0) * 2.0 - 1.0,       # ink density
        np.clip(stroke / ls, 0, 0.6) / 0.3 - 1.0,         # relative pen width
        np.clip(np.sqrt(max(ink, 1.0)) / ls, 0, 1.5) - 0.5,
    ]
    assert len(f) == N_GEOM
    return np.array(f, np.float32)


def line_context(boxes):
    """(line_scale, line_cy) for a set of (x, y, w, h) boxes: the median glyph
    height and the median centre, both robust to a stray dot or a long minus."""
    if not boxes:
        return 1.0, 0.0
    hs = np.array([b[3] for b in boxes], float)
    cys = np.array([b[1] + b[3] / 2.0 for b in boxes], float)
    tall = hs[hs >= 0.5 * hs.max()] if hs.max() > 0 else hs   # ignore dots and dashes
    return float(np.median(tall)), float(np.median(cys))


def features_for(parts, line_scale=None, line_cy=None):
    """Geometric vectors for a list of segmented parts (dicts with box + mask).

    `line_scale`/`line_cy` can be supplied when the parts are only a slice of the
    line -- e.g. while testing whether one wide blob splits into three symbols --
    so the context stays that of the whole line.
    """
    boxes = [p["box"] for p in parts]
    ls, lcy = line_context(boxes)
    if line_scale is not None:
        ls = line_scale
    if line_cy is not None:
        lcy = line_cy
    out = []
    for p in parts:
        x, y, w, h = p["box"]
        m = p["mask"]
        out.append(geom_features(w, h, y + h / 2.0, int((m > 0).sum()),
                                 stroke_width(m), ls, lcy))
    return np.array(out, np.float32) if out else np.zeros((0, N_GEOM), np.float32)


# ----------------------------------------------------------------------
# the procedural pen
# ----------------------------------------------------------------------
def _curve(p0, p1, rng, n=14, bend=0.05):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    t = np.linspace(0, 1, n)[:, None]
    pts = p0 + (p1 - p0) * t
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
    pts += nrm * np.sin(np.pi * t) * rng.normal(0, bend) * np.linalg.norm(d)
    return pts + rng.normal(0, 0.6, pts.shape)


def make_symbol(cls, rng, S=None):
    """Draw operator `cls` as a binary mask (ink=255), nominal size S px."""
    if cls not in NATURAL or cls in DIGITS or cls == REJECT:
        raise ValueError(f"make_symbol draws operators only, not {cls!r}; "
                         "digits come from the real MNIST data")
    S = float(S if S is not None else rng.uniform(40, 100))
    N = int(S * 2) + 40
    cx, cy, h = N / 2 + rng.normal(0, 2), N / 2 + rng.normal(0, 2), S / 2
    img = np.zeros((N, N), np.uint8)
    th = int(max(2, rng.uniform(0.06, 0.16) * S))
    strokes = []

    def u(a, b):
        return rng.uniform(a, b)

    if cls == "+":
        a, b = u(.65, 1) * h, u(.65, 1) * h
        strokes = [_curve((cx - a, cy + u(-4, 4)), (cx + a, cy + u(-4, 4)), rng),
                   _curve((cx + u(-5, 5), cy - b), (cx + u(-5, 5), cy + b), rng)]
    elif cls == "-":
        a = u(.5, 1.1) * h
        strokes = [_curve((cx - a, cy + u(-5, 5)), (cx + a, cy + u(-5, 5)), rng, bend=0.08)]
    elif cls == "*":
        a, b = u(.55, 1) * h, u(.55, 1) * h
        strokes = [_curve((cx - a, cy - a * u(.8, 1.2)), (cx + a, cy + a * u(.8, 1.2)), rng),
                   _curve((cx + b, cy - b * u(.8, 1.2)), (cx - b, cy + b * u(.8, 1.2)), rng)]
    elif cls == "/":
        s, hh = u(.45, 1.0), u(.8, 1.05) * h
        strokes = [_curve((cx - s * hh, cy + hh), (cx + s * hh, cy - hh), rng, bend=0.06)]
    elif cls in "()":
        rx, ry = u(.28, .6) * h, u(.85, 1.1) * h
        ang = np.linspace(np.pi * u(.58, .68), np.pi * u(1.32, 1.42), 20)
        x = rx * np.cos(ang)          # negative over these angles: bulges left, i.e. "("
        if cls == ")":
            x = -x
        strokes = [np.stack([cx + x, cy + ry * np.sin(ang)], 1) + rng.normal(0, .6, (20, 2))]
    elif cls == "=":
        gap, a1, a2 = u(.18, .42) * S, u(.6, 1) * h, u(.6, 1) * h
        strokes = [_curve((cx - a1, cy - gap / 2 + u(-3, 3)), (cx + a1, cy - gap / 2 + u(-3, 3)), rng),
                   _curve((cx - a2, cy + gap / 2 + u(-3, 3)), (cx + a2, cy + gap / 2 + u(-3, 3)), rng)]
    elif cls == ".":
        r = max(2, int(u(.60, 1.20) * h))
        cv2.ellipse(img, (int(cx), int(cy)),
                    (r, max(2, int(r * u(.75, 1.25)))),
                    float(u(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
    for s in strokes:
        cv2.polylines(img, [np.round(s).astype(np.int32)], False, 255, th, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((N / 2, N / 2), rng.normal(0, 5), 1.0)
    M[0, 1] += rng.normal(0, 0.06)                          # shear
    img = cv2.warpAffine(img, M, (N, N))
    img = (img > 100).astype(np.uint8) * 255
    ys, xs = np.nonzero(img)
    if len(xs) == 0:
        return np.full((4, 4), 255, np.uint8)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


_JUNK_GLYPHS = "abcdeghkmnrstuvwyzABDEFGHJKLMNPQRSTUVWY?#@&%$"


def make_reject(rng, S=None):
    """Draw something that is *not* a math symbol, for the REJECT class (W4).

    Five flavours: speckle, scribble, a fragment of a real symbol, an irregular
    smudge, and a non-math glyph. Clean small dots are deliberately excluded --
    those are decimal points.
    """
    S = float(S if S is not None else rng.uniform(30, 100))
    N = int(S * 2) + 40
    img = np.zeros((N, N), np.uint8)
    kind = rng.integers(0, 5)
    if kind == 0:                                           # speckle / noise
        n = int(rng.integers(30, 400))
        pts = rng.integers(int(N * .25), int(N * .75), (n, 2))
        for p in pts:
            cv2.circle(img, tuple(int(v) for v in p),
                       int(rng.integers(1, max(2, int(S * .09)))), 255, -1)
    elif kind == 1:                                         # scribble
        n = int(rng.integers(4, 12))
        pts = rng.integers(int(N * .22), int(N * .78), (n, 2))
        cv2.polylines(img, [pts.astype(np.int32)], bool(rng.integers(0, 2)), 255,
                      int(max(2, rng.uniform(.05, .15) * S)), cv2.LINE_AA)
    elif kind == 2:                                         # fragment of a real symbol
        src = make_symbol(str(rng.choice(list(OPS))), rng, S=S)
        h, w = src.shape
        if rng.integers(0, 2):
            src = src[:max(2, int(h * rng.uniform(.25, .6))), :]
        else:
            src = src[:, :max(2, int(w * rng.uniform(.25, .6)))]
        ys, xs = np.nonzero(src)
        if len(xs) == 0:
            return make_reject(rng, S)
        return src[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    elif kind == 3:                                         # irregular smudge
        c = (int(N / 2), int(N / 2))
        for _ in range(int(rng.integers(2, 6))):
            cv2.ellipse(img, (c[0] + int(rng.normal(0, S * .18)), c[1] + int(rng.normal(0, S * .18))),
                        (int(rng.uniform(.08, .35) * S), int(rng.uniform(.08, .35) * S)),
                        float(rng.uniform(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
    else:                                                   # a letter or sign
        ch = str(rng.choice(list(_JUNK_GLYPHS)))
        cv2.putText(img, ch, (int(N * .3), int(N * .68)), int(rng.integers(0, 8)),
                    S / 28.0, 255, int(max(1, S * .05)), cv2.LINE_AA)
    img = (img > 100).astype(np.uint8) * 255
    ys, xs = np.nonzero(img)
    if len(xs) == 0:
        return np.full((4, 4), 255, np.uint8)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# ----------------------------------------------------------------------
# augmentation
# ----------------------------------------------------------------------
def elastic(mask, rng, alpha=None, sigma=None):
    """Elastic distortion: a smoothed random displacement field (P0-2)."""
    h, w = mask.shape
    if min(h, w) < 6:
        return mask
    sigma = float(sigma if sigma is not None else rng.uniform(.08, .16) * max(h, w))
    alpha = float(alpha if alpha is not None else rng.uniform(.05, .22) * max(h, w))
    dx = cv2.GaussianBlur(rng.standard_normal((h, w), dtype=np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.standard_normal((h, w), dtype=np.float32), (0, 0), sigma) * alpha
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(mask, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out if out.any() else mask


def shear_rotate(mask, rng, max_deg=8.0, max_shear=0.22):
    """Random shear and small rotation, on a padded canvas so nothing is cut off."""
    h, w = mask.shape
    p = int(max(4, 0.35 * max(h, w)))
    m = cv2.copyMakeBorder(mask, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    H, W = m.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.normal(0, max_deg / 2)), 1.0)
    M[0, 1] += float(rng.normal(0, max_shear / 2))
    m = cv2.warpAffine(m, M, (W, H))
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else mask


def vary_thickness(mask28, rng):
    """Re-draw a glyph with a random stroke width (thin pens ... thick markers)."""
    up = (cv2.resize(mask28, (112, 112), interpolation=cv2.INTER_CUBIC) > 90).astype(np.uint8) * 255
    k = int(rng.choice([-2, -1, 0, 0, 0, 1, 2, 4, 6, 8]))
    if k:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1,) * 2)
        up = cv2.erode(up, el) if k < 0 else cv2.dilate(up, el)
    return up


def thicken(mask, rng):
    """Random pen width for an already full-size mask."""
    k = int(rng.choice([-2, -1, 0, 0, 0, 1, 2, 3]))
    if k:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1,) * 2)
        mask = cv2.erode(mask, el) if k < 0 else cv2.dilate(mask, el)
    return mask if mask.any() else np.full((4, 4), 255, np.uint8)


def degrade(mask, rng, target=None):
    """Mimic the camera/canvas path: rescale, blur, noise, Otsu threshold."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = (target if target is not None else rng.uniform(35, 130)) / max(mask.shape)
    m = cv2.resize(mask, (max(2, round(mask.shape[1] * s)), max(2, round(mask.shape[0] * s))),
                   interpolation=cv2.INTER_AREA)
    img = 255 - cv2.copyMakeBorder(m, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.4, 1.4)).astype(np.float32)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw if bw.any() else m
