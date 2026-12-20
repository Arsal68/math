"""The symbol classifier: two-channel image + geometry, with calibrated
probabilities (P0-2).

The network has two inputs. The image tower sees the 28x28 glyph in two views
(MNIST-style and stretched); the geometry tower sees the nine numbers that
describe how big the symbol is and where it sits on the line. Together they
separate the classes the original model confused -- a '1' and a '/' look alike
once squashed, but their slant (image) and their height and width relative to the
line (geometry) do not.

Raw softmax scores from a small CNN are over-confident, so a single temperature
is fitted on a validation split and applied here. After that a reported 0.9
really does mean roughly nine times out of ten, which is what the status policy
in pipeline.py relies on.
"""
import contextlib
import json
import os

import numpy as np

from .config import IMG, N_GEOM, TOP_K
from .symbols import CLASSES, MATH_CLASSES, REJECT_IDX, features_for, render

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(HERE, "model", "math_cnn.keras")
CALIB_PATH = os.path.join(HERE, "model", "calibration.json")
MATH_IDX = np.array([CLASSES.index(c) for c in MATH_CLASSES])


def build_model(n_classes=len(CLASSES), n_geom=N_GEOM, seed=0):
    """Keras functional model returning LOGITS (softmax is applied after scaling)."""
    import tensorflow as tf
    L = tf.keras.layers
    tf.keras.utils.set_random_seed(seed)
    img = L.Input((IMG, IMG, 2), name="image")
    geo = L.Input((n_geom,), name="geometry")

    x = L.Conv2D(32, 3, padding="same", activation="relu")(img)
    x = L.BatchNormalization()(x)
    x = L.MaxPool2D()(x)
    x = L.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.MaxPool2D()(x)
    x = L.Conv2D(96, 3, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.GlobalAveragePooling2D()(x)

    g = L.Dense(48, activation="relu")(geo)
    g = L.Dense(48, activation="relu")(g)

    h = L.Concatenate()([x, g])
    h = L.Dropout(0.35)(h)
    h = L.Dense(192, activation="relu")(h)
    h = L.Dropout(0.25)(h)
    out = L.Dense(n_classes, name="logits")(h)       # no activation on purpose
    return tf.keras.Model([img, geo], out, name="math_cnn")


def fit_temperature(logits, labels, lo=0.25, hi=8.0, steps=60):
    """One-parameter calibration: the T that minimises validation cross-entropy."""
    best_t, best_nll = 1.0, np.inf
    for t in np.exp(np.linspace(np.log(lo), np.log(hi), steps)):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = float(-np.mean(z[np.arange(len(labels)), labels] - np.log(np.exp(z).sum(1))))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t, best_nll


def softmax(z, t=1.0):
    z = np.asarray(z, np.float64) / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def expected_calibration_error(probs, labels, bins=15):
    """ECE: average gap between stated confidence and measured accuracy."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges, edges[1:], strict=False):
        m = (conf > a) & (conf <= b)
        if m.sum():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


class Classifier:
    """Loads the trained model and turns segmented parts into calibrated probabilities."""

    def __init__(self, model=None, temperature=1.0, model_path=MODEL_PATH, calib_path=CALIB_PATH):
        self._model = model
        self.temperature = float(temperature)
        self.model_path = model_path
        self.calib_path = calib_path
        if model is None and os.path.exists(calib_path):
            with contextlib.suppress(json.JSONDecodeError, OSError), open(calib_path) as f:
                self.temperature = float(json.load(f).get("temperature", 1.0))

    @property
    def model(self):
        if self._model is None:
            import tensorflow as tf
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"No trained model at {self.model_path}. Run:  python train.py")
            self._model = tf.keras.models.load_model(self.model_path, compile=False)
        return self._model

    # ---- low level -----------------------------------------------------
    def logits(self, images, geometry):
        if len(images) == 0:
            return np.zeros((0, len(CLASSES)), np.float32)
        return np.asarray(self.model.predict(
            {"image": np.asarray(images, np.float32), "geometry": np.asarray(geometry, np.float32)},
            verbose=0), np.float32)

    def probs(self, images, geometry):
        """Calibrated class probabilities."""
        return softmax(self.logits(images, geometry), self.temperature)

    def probs_for_parts(self, parts, line_scale=None, line_cy=None):
        if not parts:
            return np.zeros((0, len(CLASSES)), np.float32)
        imgs = np.stack([render(p["mask"]) for p in parts])
        geo = features_for(parts, line_scale, line_cy)
        return self.probs(imgs, geo)

    # ---- used by segmentation to judge a candidate split ----------------
    def make_scorer(self, line_scale, line_cy):
        """fn(parts) -> confidence that each part is a real maths symbol."""
        def scorer(parts):
            p = self.probs_for_parts(parts, line_scale, line_cy)
            return p[:, MATH_IDX].max(1) if len(p) else np.zeros(0, np.float32)
        return scorer

    # ---- used by the pipeline -------------------------------------------
    def read(self, parts, line_scale=None, line_cy=None, top_k=TOP_K):
        """Per-symbol readings: label, calibrated confidence, alternatives, p(junk)."""
        P = self.probs_for_parts(parts, line_scale, line_cy)
        out = []
        for part, pr in zip(parts, P, strict=True):
            order = np.argsort(pr)[::-1]
            top = [(CLASSES[k], float(pr[k])) for k in order[:top_k]]
            math_only = [(c, v) for c, v in top if c in MATH_CLASSES]
            if not math_only:
                k = int(MATH_IDX[np.argmax(pr[MATH_IDX])])
                math_only = [(CLASSES[k], float(pr[k]))]
            out.append(dict(box=part["box"], label=top[0][0], conf=top[0][1],
                            alt=top[1][0] if len(top) > 1 else top[0][0],
                            alt_conf=top[1][1] if len(top) > 1 else 0.0,
                            top=top, math_top=math_only,
                            p_reject=float(pr[REJECT_IDX]),
                            kind=part.get("kind", "glyph"), split=bool(part.get("split")),
                            probs=pr))
        return out


def load_classifier(model_path=MODEL_PATH, calib_path=CALIB_PATH):
    return Classifier(model_path=model_path, calib_path=calib_path)
