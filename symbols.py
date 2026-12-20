"""Symbol data: MNIST digits + procedurally drawn operators, and shared normalisation."""
import gzip
import os
import urllib.request

import cv2
import numpy as np

CLASSES = list("0123456789") + ["+", "-", "*", "/", "(", ")", "="]
C2I = {c: i for i, c in enumerate(CLASSES)}
OPS = CLASSES[10:]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MIRROR = "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def load_mnist():
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        p = os.path.join(DATA, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(MIRROR + f, p)
    def img(f):
        with gzip.open(os.path.join(DATA, f)) as g:
            return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    def lab(f):
        with gzip.open(os.path.join(DATA, f)) as g:
            return np.frombuffer(g.read(), np.uint8, offset=8)
    return img(FILES[0]), lab(FILES[1]), img(FILES[2]), lab(FILES[3])


def normalize_symbol(mask, box=20, size=28):
    """Binary ink mask (ink>0) -> 28x28 float image, MNIST style: tight crop,
    longest side scaled to 20 px, centred by centre of mass. Used for EVERY class
    in training and in the live pipeline, so both see identical preprocessing."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    crop = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    h, w = crop.shape
    s = box / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    m = cv2.moments(out)
    if m["m00"] > 0:
        dx, dy = size / 2 - 0.5 - m["m10"] / m["m00"], size / 2 - 0.5 - m["m01"] / m["m00"]
        out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (size, size))
    return out.astype(np.float32) / 255.0


def vary_thickness(mask28, rng):
    """Re-draw an MNIST digit with a random stroke width (thin pens ... thick markers)."""
    up = (cv2.resize(mask28, (112, 112), interpolation=cv2.INTER_CUBIC) > 90).astype(np.uint8) * 255
    k = int(rng.choice([-2, -1, 0, 0, 0, 1, 2, 4, 6, 8]))
    if k:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1,) * 2)
        up = cv2.erode(up, el) if k < 0 else cv2.dilate(up, el)
    return up


# ---------- procedural "pen" operators ----------
def _curve(p0, p1, rng, n=14, bend=0.05):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    t = np.linspace(0, 1, n)[:, None]
    pts = p0 + (p1 - p0) * t
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
    pts += nrm * np.sin(np.pi * t) * rng.normal(0, bend) * np.linalg.norm(d)
    return pts + rng.normal(0, 0.6, pts.shape)


def make_symbol(cls, rng, S=None):
    """Draw operator `cls` as a binary mask (ink=255), nominal size S px, tight-cropped."""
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
        s, hh = u(.6, 1.15), u(.8, 1.05) * h
        strokes = [_curve((cx - s * hh, cy + hh), (cx + s * hh, cy - hh), rng, bend=0.06)]
    elif cls in "()":
        rx, ry = u(.28, .6) * h, u(.85, 1.1) * h
        ang = np.linspace(np.pi * u(.58, .68), np.pi * u(1.32, 1.42), 20)
        x = rx * np.cos(ang)  # negative for these angles: bulges left, i.e. "("
        if cls == ")":
            x = -x
        strokes = [np.stack([cx + x, cy + ry * np.sin(ang)], 1) + rng.normal(0, .6, (20, 2))]
    elif cls == "=":
        gap, a1, a2 = u(.18, .42) * S, u(.6, 1) * h, u(.6, 1) * h
        strokes = [_curve((cx - a1, cy - gap / 2 + u(-3, 3)), (cx + a1, cy - gap / 2 + u(-3, 3)), rng),
                   _curve((cx - a2, cy + gap / 2 + u(-3, 3)), (cx + a2, cy + gap / 2 + u(-3, 3)), rng)]
    for s in strokes:
        cv2.polylines(img, [np.round(s).astype(np.int32)], False, 255, th, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((N / 2, N / 2), rng.normal(0, 5), 1.0)
    M[0, 1] += rng.normal(0, 0.06)  # shear
    img = cv2.warpAffine(img, M, (N, N))
    img = (img > 100).astype(np.uint8) * 255
    ys, xs = np.nonzero(img)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def degrade(mask, rng):
    """Mimic the live pipeline on a clean mask: random rescale, blur, noise, Otsu threshold."""
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = rng.uniform(35, 130) / max(mask.shape)
    m = cv2.resize(
        mask,
        (max(2, round(mask.shape[1] * s)), max(2, round(mask.shape[0] * s))),
        interpolation=cv2.INTER_AREA,
    )
    img = 255 - cv2.copyMakeBorder(m, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.4, 1.4)).astype(np.float32)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw if bw.any() else m


def build_dataset(xs, ys, n_digits, n_per_op, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xs), n_digits, replace=False)
    X, y = [], []
    for i in idx:
        X.append(normalize_symbol(degrade(vary_thickness(xs[i], rng), rng)))
        y.append(int(ys[i]))
    for c in OPS:
        for _ in range(n_per_op):
            X.append(normalize_symbol(degrade(make_symbol(c, rng), rng)))
            y.append(C2I[c])
    X = np.array(X, np.float32)[..., None]
    y = np.array(y)
    p = rng.permutation(len(y))
    return X[p], y[p]
