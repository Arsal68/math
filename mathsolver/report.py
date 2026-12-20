"""Statistics and plots shared by train.py and evaluate.py (P0-6)."""
import math
import os

import numpy as np


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a proportion.

    Preferred to the textbook normal interval because accuracies here sit close
    to 1 and samples are a few hundred, where the normal interval runs past 1.
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, centre - half), min(1.0, centre + half)


def ci_text(successes, n):
    p, lo, hi = wilson(successes, n)
    return f"{p * 100:.1f}% (95% CI {lo * 100:.1f}-{hi * 100:.1f}, n={n})"


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), int)
    for a, b in zip(y_true, y_pred, strict=True):
        cm[int(a), int(b)] += 1
    return cm


def save_confusion_png(cm, classes, path, title="Symbol confusion matrix"):
    """Row-normalised confusion matrix as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=130)
    im = ax.imshow(norm, cmap="magma_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] and (i != j or norm[i, j] < 0.999):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of true class")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def per_class_table(cm, classes):
    out = {}
    for i, c in enumerate(classes):
        n = int(cm[i].sum())
        p, lo, hi = wilson(int(cm[i, i]), n)
        out[c] = {"n": n, "accuracy": round(p, 4),
                  "ci95": [round(lo, 4), round(hi, 4)]}
    return out
