"""Evaluation you can trust (P0-6).

    python evaluate.py                     # synthetic expressions + junk + stress suite
    python evaluate.py --real data/mine    # YOUR handwriting: images + labels.csv
    python evaluate.py --quick             # smaller run for a smoke test

Writes results/expression_metrics.json, results/REPORT.md, a confusion matrix and
a sheet of annotated predictions. The report keeps SYNTHETIC and REAL results in
separate sections and states which of them were actually measured, because the
operators in the synthetic set are drawn by code and are not handwriting.

Headline metric: the silent wrong answer rate -- how often a wrong answer is
presented as "ok", with no warning. That is the number that matters for trust.
"""
import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

from mathsolver.classify import load_classifier
from mathsolver.dataset import build
from mathsolver.parser import ExprError, fmt
from mathsolver.parser import evaluate as eval_expr
from mathsolver.pipeline import interpret, recognise
from mathsolver.report import confusion_matrix, per_class_table, save_confusion_png, wilson
from mathsolver.stress import CATEGORIES, build_cases, judge
from mathsolver.symbols import CLASSES, REJECT
from mathsolver.synth import random_tokens, render_expression
from scripts.download_data import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def answer_of(tokens):
    try:
        return fmt(eval_expr(list(tokens)))
    except (ExprError, ZeroDivisionError):
        return None


def annotate(img, res):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    colour = {"ok": (0, 140, 0), "uncertain": (0, 140, 220), "rejected": (30, 30, 190)}
    base = colour.get(res["status"], (120, 120, 120))
    for s in res["symbols"]:
        x, y, w, h = s["box"]
        c = base if s["conf"] > 0.6 else (0, 140, 220)
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        cv2.putText(out, s["label"], (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .6, c, 2)
    shown = res["expression"].rstrip("=")        # avoid printing "2+3= = 5"
    txt = (f"[{res['status']}] {shown} = {res['answer']}" if res["answer"]
           else f"[{res['status']}] {res['expression']} ({res['error']})")
    cv2.putText(out, txt[:70], (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .6, base, 2)
    return out


# ----------------------------------------------------------------------
def symbol_metrics(clf, xte, yte, per_class):
    """Per-class symbol accuracy with confidence intervals, plus a confusion matrix."""
    Xt, Gt, yt = build(xte, yte, per_class, seed=4242)
    probs = clf.probs(Xt, Gt)
    pred = probs.argmax(1)
    cm = confusion_matrix(yt, pred, len(CLASSES))
    png = save_confusion_png(cm, CLASSES, os.path.join(RESULTS, "confusion_matrix.png"),
                             "Symbol confusion matrix (held-out symbols)")
    math_mask = yt != CLASSES.index(REJECT)
    acc, lo, hi = wilson(int((pred == yt).sum()), len(yt))
    return {
        "n": int(len(yt)),
        "symbol_accuracy": round(acc, 4), "symbol_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "symbol_accuracy_math_only": round(float((pred[math_mask] == yt[math_mask]).mean()), 4),
        "reject_recall": round(float((pred[~math_mask] == CLASSES.index(REJECT)).mean()), 4),
        "per_class": per_class_table(cm, CLASSES),
        "confusion_matrix_png": os.path.relpath(png, HERE),
    }


def expression_metrics(clf, xte, yte, n, method, want_samples=6, decimals=0.25):
    """Whole-expression accuracy, with and without grammar decoding.

    `decimals` is the share of terms that carry a decimal point. Set it to 0 to
    reproduce the distribution the original project was measured on, which had
    no decimals at all, and so to compare like with like.
    """
    rng = np.random.default_rng(2026)
    pool = {d: np.where(yte == d)[0] for d in range(10)}
    tally = Counter()
    statuses = Counter()
    seg_err = 0
    sym_ok = sym_n = 0
    fails, samples = [], []
    for i in range(n):
        toks = random_tokens(rng, decimals=decimals)
        img = render_expression(toks, xte, pool, rng)
        syms, info, warn = recognise(img, method, clf)
        res = interpret(syms, info, warn, grammar=True)
        res0 = interpret(syms, info, warn, grammar=False)
        want = answer_of(toks)

        statuses[res["status"]] += 1
        tally["exact"] += res["expression"] == "".join(toks)
        tally["answer"] += res["answer"] == want and want is not None
        tally["exact_nogrammar"] += res0["expression"] == "".join(toks)
        tally["answer_nogrammar"] += res0["answer"] == want and want is not None
        tally[judge(res, toks, answer_of)] += 1
        if len(res["symbols"]) != len(toks):
            seg_err += 1
        else:
            sym_ok += sum(s["label"] == t for s, t in zip(res["symbols"], toks, strict=True))
            sym_n += len(toks)
        if res["answer"] != want and len(fails) < 20:
            fails.append({"truth": "".join(toks), "pred": res["expression"],
                          "status": res["status"], "answer": res["answer"], "want": want,
                          "warning": (res["warnings"] or [""])[0][:80]})
        if len(samples) < want_samples and i % max(1, n // (want_samples * 3)) == 0:
            samples.append(annotate(img, res))

    if samples:
        w = max(s.shape[1] for s in samples)
        sheet = np.vstack([cv2.copyMakeBorder(s, 0, 6, 0, w - s.shape[1],
                                              cv2.BORDER_CONSTANT, value=(255, 255, 255))
                           for s in samples])
        cv2.imwrite(os.path.join(RESULTS, "sample_predictions.png"), sheet)

    def pack(k):
        p, lo, hi = wilson(tally[k], n)
        return {"accuracy": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    return {
        "n": n,
        "decimal_share": decimals,
        "expression_accuracy": pack("exact"),
        "answer_accuracy": pack("answer"),
        "expression_accuracy_without_grammar": pack("exact_nogrammar"),
        "answer_accuracy_without_grammar": pack("answer_nogrammar"),
        "silent_wrong_rate": pack("silent_wrong"),
        "flagged_wrong_rate": pack("flagged_wrong"),
        "status_distribution": {k: round(v / n, 4) for k, v in statuses.items()},
        "segmentation_count_errors": round(seg_err / n, 4),
        "symbol_accuracy_when_segmented": round(sym_ok / max(1, sym_n), 4),
        "example_failures": fails,
    }


def junk_metrics(clf, n, method):
    """How often obvious junk is refused rather than answered."""
    from mathsolver.synth import junk_image
    rng = np.random.default_rng(99)
    kinds = defaultdict(lambda: [0, 0, 0])      # refused, answered_with_warning, answered_ok
    for _ in range(n):
        img, kind = junk_image(rng, (int(rng.integers(160, 260)), int(rng.integers(400, 800))))
        syms, info, warn = recognise(img, method, clf)
        res = interpret(syms, info, warn)
        row = kinds[kind]
        if res["answer"] is None or res["status"] == "rejected":
            row[0] += 1
        elif res["status"] == "ok":
            row[2] += 1
        else:
            row[1] += 1
    total = sum(sum(v) for v in kinds.values())
    refused = sum(v[0] for v in kinds.values())
    answered_ok = sum(v[2] for v in kinds.values())
    p, lo, hi = wilson(refused, total)
    return {"n": total, "rejection_rate": round(p, 4), "rejection_ci95": [round(lo, 4), round(hi, 4)],
            "answered_confidently": answered_ok,
            "by_kind": {k: {"refused": v[0], "answered_with_warning": v[1], "answered_ok": v[2]}
                        for k, v in sorted(kinds.items())}}


def stress_metrics(clf, xte, yte, per_category, method):
    cases = build_cases(xte, yte, per_category)
    per_cat = defaultdict(Counter)
    worst = []
    for cat, img, truth in cases:
        syms, info, warn = recognise(img, method, clf)
        res = interpret(syms, info, warn)
        verdict = judge(res, truth, answer_of)
        per_cat[cat][verdict] += 1
        per_cat[cat]["n"] += 1
        if verdict == "silent_wrong" and len(worst) < 15:
            worst.append({"category": cat, "truth": "".join(truth) if truth else None,
                          "pred": res["expression"], "answer": res["answer"]})
    rows = {}
    tot = Counter()
    for cat in CATEGORIES:
        c = per_cat[cat]
        n = c["n"]
        tot.update(c)
        rows[cat] = {"n": n, "correct": c["correct"], "flagged": c["flagged_wrong"],
                     "silent_wrong": c["silent_wrong"],
                     "correct_rate": round(c["correct"] / max(1, n), 4),
                     "silent_wrong_rate": round(c["silent_wrong"] / max(1, n), 4)}
    n = tot["n"]
    p, lo, hi = wilson(tot["silent_wrong"], n)
    return {"n": n, "by_category": rows,
            "overall_correct_rate": round(tot["correct"] / max(1, n), 4),
            "silent_wrong_rate": round(p, 4), "silent_wrong_ci95": [round(lo, 4), round(hi, 4)],
            "examples": worst}


def real_metrics(clf, folder, method):
    """YOUR handwriting: a folder of images plus labels.csv (filename,expression)."""
    path = os.path.join(folder, "labels.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. See the README section 'Test it on real handwriting'.")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cmap = {"x": "*", "X": "*", "\u00d7": "*", "\u00f7": "/", ",": "."}
    tally = Counter()
    fails = []
    for r in rows:
        img = cv2.imread(os.path.join(folder, r["filename"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  ! could not read {r['filename']}, skipping")
            continue
        truth = [cmap.get(c, c) for c in r["expression"].strip() if not c.isspace()]
        syms, info, warn = recognise(img, method, clf)
        res = interpret(syms, info, warn, grammar=True)
        res0 = interpret(syms, info, warn, grammar=False)
        want = answer_of(truth)
        tally["n"] += 1
        tally["exact"] += res["expression"] == "".join(truth)
        tally["answer"] += res["answer"] == want and want is not None
        tally["exact_nogrammar"] += res0["expression"] == "".join(truth)
        tally[judge(res, truth, answer_of)] += 1
        tally[f"status_{res['status']}"] += 1
        if res["answer"] != want:
            fails.append({"file": r["filename"], "truth": "".join(truth),
                          "pred": res["expression"], "status": res["status"]})
    n = max(1, tally["n"])

    def pack(k):
        p, lo, hi = wilson(tally[k], n)
        return {"accuracy": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    return {"n": tally["n"], "folder": folder,
            "expression_accuracy": pack("exact"), "answer_accuracy": pack("answer"),
            "expression_accuracy_without_grammar": pack("exact_nogrammar"),
            "silent_wrong_rate": pack("silent_wrong"),
            "status_distribution": {k[7:]: v for k, v in tally.items() if k.startswith("status_")},
            "failures": fails[:30]}


# ----------------------------------------------------------------------
def write_report(out, path):
    """results/REPORT.md -- plain language, synthetic and real kept apart."""
    man_path = os.path.join(HERE, "data", "MANIFEST.json")
    if os.path.exists(man_path):
        with open(man_path) as f:
            man = json.load(f)
    else:
        man = {"datasets": {}}
    sym, exp = out.get("symbols", {}), out.get("synthetic_expressions", {})
    junk, stress = out.get("junk", {}), out.get("stress", {})
    real = out.get("real")

    L = ["# Evaluation report", "",
         f"Generated {out['generated']} - every number below was produced by "
         "`python evaluate.py` on this machine.", "",
         "## What was measured, and what it means", "",
         "| Data | Real handwriting? | Measured here? |", "|---|---|---|",
         "| Digits 0-9 | **Yes** - MNIST, written by people. Train and test come from "
         "different writers. | Yes |",
         "| Operators `+ - * / ( ) = .` | **No** - drawn by code. There is no handwriting "
         "and no writer split for these. | Yes, but synthetic |",
         "| Whole expressions | **Mixed** - real digits, drawn operators, laid out by code. | Yes |",
         "| Expressions written by people | - | "
         + ("**Yes**, see the REAL section below." if real else
            "**No. Nothing in this report is a real-handwriting expression score.**") + " |", ""]

    for k, v in man.get("datasets", {}).items():
        L.append(f"- `{k}`: {v.get('status', 'unknown')}"
                 + (f" - {v.get('note', '')}" if v.get("status") == "unavailable" else ""))
    L += ["", "## Headline: silent wrong answers", "",
          "A *silent wrong answer* is a wrong answer shown as `ok`, with no warning. "
          "It is the number that decides whether the tool can be trusted.", ""]
    if exp:
        sw = exp["silent_wrong_rate"]
        L.append(f"- Synthetic expressions: **{sw['accuracy'] * 100:.1f}%** "
                 f"(95% CI {sw['ci95'][0] * 100:.1f}-{sw['ci95'][1] * 100:.1f}, n={exp['n']})")
    if stress:
        L.append(f"- Stress suite: **{stress['silent_wrong_rate'] * 100:.1f}%** "
                 f"(95% CI {stress['silent_wrong_ci95'][0] * 100:.1f}-"
                 f"{stress['silent_wrong_ci95'][1] * 100:.1f}, n={stress['n']})")
    if real:
        sw = real["silent_wrong_rate"]
        L.append(f"- REAL handwriting: **{sw['accuracy'] * 100:.1f}%** "
                 f"(95% CI {sw['ci95'][0] * 100:.1f}-{sw['ci95'][1] * 100:.1f}, n={real['n']})")

    if sym:
        L += ["", "## Symbols (SYNTHETIC test set: real MNIST test digits + fresh operator draws)", "",
              f"- Overall symbol accuracy: {sym['symbol_accuracy'] * 100:.1f}% "
              f"(95% CI {sym['symbol_accuracy_ci95'][0] * 100:.1f}-"
              f"{sym['symbol_accuracy_ci95'][1] * 100:.1f}, n={sym['n']})",
              f"- Maths symbols only (excluding the junk class): "
              f"{sym['symbol_accuracy_math_only'] * 100:.1f}%",
              f"- Junk correctly called junk: {sym['reject_recall'] * 100:.1f}%", "",
              "| Class | n | Accuracy | 95% CI |", "|---|---|---|---|"]
        for c, v in sym["per_class"].items():
            L.append(f"| `{c}` | {v['n']} | {v['accuracy'] * 100:.1f}% | "
                     f"{v['ci95'][0] * 100:.1f}-{v['ci95'][1] * 100:.1f} |")
        L += ["", f"![confusion matrix]({os.path.basename(sym['confusion_matrix_png'])})", ""]

    if exp:
        L += ["## Whole expressions (SYNTHETIC)", "",
              "| Measure | Result |", "|---|---|",
              f"| Expression read exactly right | {exp['expression_accuracy']['accuracy'] * 100:.1f}% "
              f"(CI {exp['expression_accuracy']['ci95'][0] * 100:.1f}-"
              f"{exp['expression_accuracy']['ci95'][1] * 100:.1f}) |",
              f"| Correct answer | {exp['answer_accuracy']['accuracy'] * 100:.1f}% "
              f"(CI {exp['answer_accuracy']['ci95'][0] * 100:.1f}-"
              f"{exp['answer_accuracy']['ci95'][1] * 100:.1f}) |",
              f"| Expression right *without* grammar decoding | "
              f"{exp['expression_accuracy_without_grammar']['accuracy'] * 100:.1f}% |",
              f"| Correct answer *without* grammar decoding | "
              f"{exp['answer_accuracy_without_grammar']['accuracy'] * 100:.1f}% |",
              f"| Wrong but flagged (warning or refusal) | "
              f"{exp['flagged_wrong_rate']['accuracy'] * 100:.1f}% |",
              f"| **Wrong and silent** | **{exp['silent_wrong_rate']['accuracy'] * 100:.1f}%** |",
              f"| Wrong number of symbols found | {exp['segmentation_count_errors'] * 100:.1f}% |",
              f"| Symbol accuracy when the count was right | "
              f"{exp['symbol_accuracy_when_segmented'] * 100:.1f}% |", "",
              "Status given to the user: "
              + ", ".join(f"`{k}` {v * 100:.0f}%" for k, v in exp["status_distribution"].items()),
              "", "![sample predictions](sample_predictions.png)", ""]

    if junk:
        L += ["## Junk input (SYNTHETIC)", "",
              f"Blank pages, noise, scribbles, words and smudges: refused "
              f"{junk['rejection_rate'] * 100:.1f}% of the time "
              f"(CI {junk['rejection_ci95'][0] * 100:.1f}-{junk['rejection_ci95'][1] * 100:.1f}, "
              f"n={junk['n']}). Answered confidently anyway: {junk['answered_confidently']}.", "",
              "| Kind | Refused | Answered with a warning | Answered as ok |", "|---|---|---|---|"]
        for k, v in junk["by_kind"].items():
            L.append(f"| {k} | {v['refused']} | {v['answered_with_warning']} | {v['answered_ok']} |")
        L.append("")

    if stress:
        L += ["## Stress suite (SYNTHETIC)", "",
              "Every case must be correct *or* carry a warning. The last column is the "
              "only real failure.", "",
              "| Case | n | Correct | Wrong but flagged | Wrong and silent |", "|---|---|---|---|---|"]
        for cat, v in stress["by_category"].items():
            L.append(f"| {cat.replace('_', ' ')} | {v['n']} | {v['correct_rate'] * 100:.0f}% | "
                     f"{v['flagged']} | {v['silent_wrong']} |")
        L += ["", f"Overall: correct {stress['overall_correct_rate'] * 100:.1f}%, "
                  f"silent wrong {stress['silent_wrong_rate'] * 100:.1f}%.", ""]

    L += ["## REAL handwriting", ""]
    if real:
        L += [f"Folder `{real['folder']}`, {real['n']} expressions.", "",
              "| Measure | Result |", "|---|---|",
              f"| Expression read exactly right | {real['expression_accuracy']['accuracy'] * 100:.1f}% "
              f"(CI {real['expression_accuracy']['ci95'][0] * 100:.1f}-"
              f"{real['expression_accuracy']['ci95'][1] * 100:.1f}, n={real['n']}) |",
              f"| Correct answer | {real['answer_accuracy']['accuracy'] * 100:.1f}% |",
              f"| Without grammar decoding | "
              f"{real['expression_accuracy_without_grammar']['accuracy'] * 100:.1f}% |",
              f"| **Wrong and silent** | **{real['silent_wrong_rate']['accuracy'] * 100:.1f}%** |", "",
              "State the number of writers and whether any of them contributed training "
              "data when you quote this.", ""]
    else:
        L += ["**Not measured.** No real handwriting has been tested, so no number in this "
              "report may be described as a real-handwriting result.", "",
              "To produce one: collect expressions from people who did not contribute "
              "training data, put the images and a `labels.csv` in a folder, and run",
              "", "```bash", "python evaluate.py --real data/mine", "```", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400, help="synthetic expressions")
    ap.add_argument("--symbols-per-class", type=int, default=250)
    ap.add_argument("--junk", type=int, default=120)
    ap.add_argument("--stress-per", type=int, default=25)
    ap.add_argument("--real", help="folder with images + labels.csv")
    ap.add_argument("--method", default="auto", choices=["auto", "otsu", "adaptive"])
    ap.add_argument("--decimals", type=float, default=0.25,
                    help="share of terms with a decimal point (0 matches the original test set)")
    ap.add_argument("--quick", action="store_true", help="tiny run, for smoke tests")
    ap.add_argument("--skip", default="", help="comma separated: symbols,expressions,junk,stress")
    a = ap.parse_args()
    if a.quick:
        a.n, a.symbols_per_class, a.junk, a.stress_per = 40, 40, 20, 4

    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    os.makedirs(RESULTS, exist_ok=True)
    clf = load_classifier()
    try:
        _, _, xte, yte = load_mnist()
    except FileNotFoundError as e:
        print(f"\n{e}\n")
        return 1
    out = {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
           "calibration_temperature": clf.temperature}
    t0 = time.time()

    if "symbols" not in skip:
        print("== symbols")
        out["symbols"] = symbol_metrics(clf, xte, yte, a.symbols_per_class)
        print(f"   accuracy {out['symbols']['symbol_accuracy'] * 100:.2f}%")
    if "expressions" not in skip:
        print("== synthetic expressions")
        out["synthetic_expressions"] = expression_metrics(clf, xte, yte, a.n, a.method,
                                                          decimals=a.decimals)
        e = out["synthetic_expressions"]
        print(f"   answers {e['answer_accuracy']['accuracy'] * 100:.1f}%  "
              f"silent wrong {e['silent_wrong_rate']['accuracy'] * 100:.1f}%")
    if "junk" not in skip:
        print("== junk")
        out["junk"] = junk_metrics(clf, a.junk, a.method)
        print(f"   refused {out['junk']['rejection_rate'] * 100:.1f}%")
    if "stress" not in skip:
        print("== stress suite")
        out["stress"] = stress_metrics(clf, xte, yte, a.stress_per, a.method)
        print(f"   correct {out['stress']['overall_correct_rate'] * 100:.1f}%  "
              f"silent wrong {out['stress']['silent_wrong_rate'] * 100:.1f}%")
    if a.real:
        print("== REAL handwriting")
        out["real"] = real_metrics(clf, a.real, a.method)
        print(f"   expressions {out['real']['expression_accuracy']['accuracy'] * 100:.1f}%")

    out["seconds"] = round(time.time() - t0)
    with open(os.path.join(RESULTS, "expression_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    report = write_report(out, os.path.join(RESULTS, "REPORT.md"))
    print(f"\nwrote {os.path.relpath(report, HERE)} and results/expression_metrics.json "
          f"in {out['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
