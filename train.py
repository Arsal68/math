"""Train the symbol classifier, calibrate it, and compare it with a HOG+SVM baseline.

    python train.py                       # default: ~60k training symbols
    python train.py --per-class 1200 --epochs 8      # quicker
    python train.py --list-data           # what data is on disk and what it covers

What goes in, and how honest it is:
  digits 0-9      real human handwriting (MNIST). The MNIST train and test sets
                  were written by disjoint groups of writers, so the digit part
                  of the test score is writer-independent.
  operators       drawn by code. There are no writers, so NOTHING about the
                  operator score is writer-independent. This is stated in the
                  report rather than hidden.
  real extras     any images under data/collected, data/crohme/symbols or
                  data/hasy/symbols are mixed in and counted below.
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

from mathsolver.classify import (
    CALIB_PATH,
    MODEL_PATH,
    build_model,
    expected_calibration_error,
    fit_temperature,
    softmax,
)
from mathsolver.dataset import build, build_from_expressions, load_real_symbols
from mathsolver.report import confusion_matrix, per_class_table, save_confusion_png
from mathsolver.symbols import CLASSES, REJECT
from scripts.download_data import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=3000, help="training samples per class")
    ap.add_argument("--test-per-class", type=int, default=500)
    ap.add_argument("--line-per-class", type=int, default=1000,
                    help="extra samples cropped out of rendered lines, which match the "
                         "way symbols reach the classifier at serve time (0 to disable)")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--no-svm", action="store_true", help="skip the HOG+SVM baseline")
    ap.add_argument("--list-data", action="store_true")
    a = ap.parse_args()

    import tensorflow as tf
    os.makedirs(RESULTS, exist_ok=True)
    manifest_path = os.path.join(HERE, "data", "MANIFEST.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    else:
        manifest = {"datasets": {}}

    print("== data")
    real_pool, real_counts = load_real_symbols()
    if a.list_data:
        for k, v in manifest.get("datasets", {}).items():
            print(f"  {k:8s} {v.get('status','?'):12s} covers {v.get('covers','')}")
        print("  extra real symbol images:", real_counts or "none")
        return 0

    try:
        xtr, ytr, xte, yte = load_mnist()
    except FileNotFoundError as e:
        print(f"\n{e}\n")
        return 1
    print(f"  MNIST: {len(xtr)} train digits, {len(xte)} test digits (writer-disjoint split)")
    print(f"  extra real symbol images: {real_counts or 'none'}")

    t0 = time.time()
    X, G, y = build(xtr, ytr, a.per_class, seed=0, real_pool=real_pool)
    if a.line_per_class > 0:
        Xl, Gl, yl = build_from_expressions(xtr, ytr, a.line_per_class, seed=5)
        if len(yl):
            X = np.concatenate([X, Xl])
            G = np.concatenate([G, Gl])
            y = np.concatenate([y, yl])
            shuffle = np.random.default_rng(1).permutation(len(y))
            X, G, y = X[shuffle], G[shuffle], y[shuffle]
    # test digits come from the MNIST *test* writers; operator draws use a fresh seed
    Xt, Gt, yt = build(xte, yte, a.test_per_class, seed=999, real_pool=None)
    print(f"  built train {X.shape} / test {Xt.shape} in {time.time() - t0:.0f}s")

    n_val = max(1, int(0.12 * len(y)))
    Xv, Gv, yv = X[:n_val], G[:n_val], y[:n_val]
    Xf, Gf, yf = X[n_val:], G[n_val:], y[n_val:]

    counts = np.bincount(yf, minlength=len(CLASSES)).astype(np.float64)
    class_weight = {i: float(len(yf) / (len(CLASSES) * max(c, 1))) for i, c in enumerate(counts)}

    print("== train")
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    model.fit({"image": Xf, "geometry": Gf}, yf,
              validation_data=({"image": Xv, "geometry": Gv}, yv),
              epochs=a.epochs, batch_size=a.batch, class_weight=class_weight, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True,
                                                          monitor="val_loss"),
                         tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.4, min_lr=1e-5)])
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)

    print("== calibrate")
    val_logits = model.predict({"image": Xv, "geometry": Gv}, verbose=0)
    temperature, _ = fit_temperature(np.asarray(val_logits, np.float64), yv)
    ece_before = expected_calibration_error(softmax(val_logits), yv)
    ece_after = expected_calibration_error(softmax(val_logits, temperature), yv)
    with open(CALIB_PATH, "w") as f:
        json.dump({"temperature": round(float(temperature), 4),
                   "ece_before": round(ece_before, 4), "ece_after": round(ece_after, 4),
                   "fitted_on": "validation split (12% of training data)"}, f, indent=2)
    print(f"  temperature {temperature:.3f}; expected calibration error "
          f"{ece_before:.4f} -> {ece_after:.4f}")

    print("== test")
    test_logits = np.asarray(model.predict({"image": Xt, "geometry": Gt}, verbose=0), np.float64)
    probs = softmax(test_logits, temperature)
    pred = probs.argmax(1)
    cnn_acc = float((pred == yt).mean())
    math_mask = yt != CLASSES.index(REJECT)
    cnn_math_acc = float((pred[math_mask] == yt[math_mask]).mean())
    rej_recall = float((pred[~math_mask] == CLASSES.index(REJECT)).mean())
    ece_test = expected_calibration_error(probs, yt)

    svm_acc = None
    if not a.no_svm:
        hog = cv2.HOGDescriptor((28, 28), (14, 14), (7, 7), (7, 7), 9)
        def feats(A, Gx):
            h = np.array([hog.compute((im[..., 0] * 255).astype(np.uint8)).ravel() for im in A])
            return np.hstack([h, Gx])                      # same side-inputs as the CNN
        from sklearn.svm import LinearSVC
        n = min(len(Xf), 20000)
        svm = LinearSVC(C=0.5, max_iter=3000).fit(feats(Xf[:n], Gf[:n]), yf[:n])
        svm_acc = float((svm.predict(feats(Xt, Gt)) == yt).mean())

    cm = confusion_matrix(yt, pred, len(CLASSES))
    png = save_confusion_png(cm, CLASSES, os.path.join(RESULTS, "confusion_matrix.png"),
                             "Symbol confusion matrix (held-out test symbols)")
    top_conf = sorted([(int(cm[i, j]), CLASSES[i], CLASSES[j])
                       for i in range(len(CLASSES)) for j in range(len(CLASSES))
                       if i != j and cm[i, j]], reverse=True)[:12]

    res = {
        "model": {"params": int(model.count_params()), "inputs": "28x28x2 image + 9 geometry",
                  "classes": CLASSES},
        "data": {"digits": "MNIST, real handwriting, writer-disjoint train/test",
                 "operators": "procedurally drawn -- NOT real handwriting",
                 "line_rendered_crops_per_class": a.line_per_class,
                 "extra_real_symbols": real_counts,
                 "datasets": {k: v.get("status") for k, v in manifest.get("datasets", {}).items()}},
        "test_samples": int(len(yt)),
        "cnn_symbol_accuracy": round(cnn_acc, 4),
        "cnn_symbol_accuracy_math_only": round(cnn_math_acc, 4),
        "reject_class_recall": round(rej_recall, 4),
        "hog_svm_symbol_accuracy": None if svm_acc is None else round(svm_acc, 4),
        "calibration": {"temperature": round(float(temperature), 4),
                        "ece_validation_before": round(ece_before, 4),
                        "ece_validation_after": round(ece_after, 4),
                        "ece_test_after": round(ece_test, 4)},
        "per_class": per_class_table(cm, CLASSES),
        "top_confusions": [{"n": n_, "true": t, "pred": p} for n_, t, p in top_conf],
        "confusion_matrix_png": os.path.relpath(png, HERE),
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(RESULTS, "symbol_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ("test_samples", "cnn_symbol_accuracy",
                                          "cnn_symbol_accuracy_math_only",
                                          "reject_class_recall", "hog_svm_symbol_accuracy",
                                          "calibration")}, indent=2))
    print(f"  total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
