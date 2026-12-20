"""Shared fixtures. The API and pipeline tests use a stub classifier so they run
without TensorFlow and without a trained model."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mathsolver.symbols import C2I, CLASSES  # noqa: E402


class StubClassifier:
    """Returns a fixed label sequence, so tests exercise logic, not the model."""

    def __init__(self, labels=("1", "2", "+", "3"), conf=0.95, p_reject=0.0):
        self.labels = list(labels)
        self.conf = conf
        self.p_reject = p_reject
        self.temperature = 1.0
        self.model = object()

    def _probs(self, label):
        p = np.full(len(CLASSES), (1.0 - self.conf - self.p_reject) / (len(CLASSES) - 2), np.float32)
        p[C2I[label]] = self.conf
        p[C2I["?"]] = self.p_reject
        return p / p.sum()

    def read(self, parts, line_scale=None, line_cy=None, top_k=4):
        out = []
        for i, part in enumerate(parts):
            label = self.labels[i % len(self.labels)]
            pr = self._probs(label)
            order = np.argsort(pr)[::-1]
            top = [(CLASSES[k], float(pr[k])) for k in order[:top_k]]
            out.append(dict(box=part["box"], label=top[0][0], conf=top[0][1],
                            alt=top[1][0], alt_conf=top[1][1], top=top,
                            math_top=[t for t in top if t[0] != "?"],
                            p_reject=float(pr[C2I["?"]]), kind=part.get("kind", "glyph"),
                            split=False, probs=pr))
        return out

    def make_scorer(self, line_scale, line_cy):
        return lambda parts: np.full(len(parts), self.conf, np.float32)

    def probs_for_parts(self, parts, line_scale=None, line_cy=None):
        return np.stack([self._probs(self.labels[i % len(self.labels)])
                         for i in range(len(parts))]) if parts else np.zeros((0, len(CLASSES)))


@pytest.fixture
def stub(monkeypatch):
    from mathsolver import pipeline
    clf = StubClassifier()
    monkeypatch.setattr(pipeline, "_classifier", clf)
    return clf


@pytest.fixture
def client(stub):
    import app as app_module
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


@pytest.fixture
def canvas_image():
    """A clean canvas-style image of '12+34'."""
    import cv2
    img = np.full((220, 760), 255, np.uint8)
    cv2.putText(img, "12+34", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, 8)
    return img
