"""Full pipeline: image -> segmentation -> CNN -> expression -> answer."""
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from parser import ExprError, evaluate, fmt
from segment import binarize, segment
from symbols import CLASSES, HERE, normalize_symbol

MODEL_PATH = os.path.join(HERE, "model", "math_cnn.keras")
_model = None


def get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def recognise(img, method="otsu", model=None):
    """Returns list of dicts: box, label, conf, top2 (label, conf)."""
    parts = segment(binarize(img, method))
    if not parts:
        return []
    X = np.stack([normalize_symbol(p["mask"]) for p in parts])[..., None]
    P = (model or get_model()).predict(X, verbose=0)
    res = []
    for p, pr in zip(parts, P, strict=True):
        o = np.argsort(pr)[::-1]
        res.append(dict(box=p["box"], label=CLASSES[o[0]], conf=float(pr[o[0]]),
                        alt=CLASSES[o[1]], alt_conf=float(pr[o[1]]),
                        top=[(CLASSES[k], float(pr[k])) for k in o[:3]]))
    return res


def decode(syms):
    """Grammar-constrained decoding. If the most likely symbols do not form a valid expression,
    search alternatives (top-3 per symbol, up to 2 swaps) for the most probable sequence that parses."""
    base = [s["label"] for s in syms]
    try:
        return base, evaluate(base), False
    except (ExprError, ZeroDivisionError):
        pass
    n = len(syms)
    def cost(i, k):
        return -np.log(syms[i]["top"][k][1] + 1e-9) + np.log(syms[i]["top"][0][1] + 1e-9)
    singles = [(cost(i, k), ((i, k),)) for i in range(n) for k in (1, 2)]
    pairs = [(cost(i, k) + cost(j, m), ((i, k), (j, m))) for i in range(n) for j in range(i + 1, n)
             for k in (1, 2) for m in (1, 2)]
    for _, ch in sorted(singles + pairs, key=lambda c: c[0]):
        seq = list(base)
        for i, k in ch:
            seq[i] = syms[i]["top"][k][0]
        try:
            return seq, evaluate(seq), True
        except (ExprError, ZeroDivisionError):
            continue
    return base, None, False


def finalize(syms, grammar=True):
    labels = [s["label"] for s in syms]
    out = dict(symbols=syms, expression="".join(labels), answer=None, error=None, corrected=False)
    if not syms:
        out["error"] = "No symbols found"
        return out
    try:
        if grammar:
            seq, v, corr = decode(syms)
            if v is not None:
                out.update(expression="".join(seq), answer=fmt(v), corrected=corr)
                return out
        out["answer"] = fmt(evaluate(labels))
    except (ExprError, ZeroDivisionError) as e:
        out["error"] = str(e)
    return out


def solve_image(img, method="otsu", model=None, grammar=True):
    return finalize(recognise(img, method, model), grammar)
