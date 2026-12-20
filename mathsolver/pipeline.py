"""Image -> answer, with an explicit promise: never a confident wrong answer (P0-4).

Every result carries a status:

  ok         the reading is clean -- all symbols confident, one clear winner
  uncertain  an answer is given, but something is off: a weak symbol, a rival
             reading with a different answer, a split or tilted line, or a
             symbol the grammar had to overrule. The caller must show the warning.
  rejected   this does not look like handwritten maths at all: blank, noise, or
             mostly marks the classifier calls junk. No answer is given.

The old fields (symbols, expression, answer, error, corrected) keep their old
meanings so existing clients carry on working; status, warnings, confidence,
candidates and the per-symbol top-k are additions.
"""
import numpy as np

from .classify import load_classifier
from .config import (
    CLOSE_SCORE,
    LOW_CONF,
    MAX_INK_FRACTION,
    MAX_SYMBOLS,
    MIN_ANSWER_CONF,
    MIN_INK_FRACTION,
    MIN_OK_CONF,
    N_CANDIDATES,
    REJECT_CONF,
    REJECT_FRACTION,
    TOP_K,
)
from .decode import beam_search, greedy_reading, overall_confidence, per_symbol_confidence
from .parser import ExprError, evaluate, fmt
from .segment import segment_image
from .symbols import line_context

OK, UNCERTAIN, REJECTED = "ok", "uncertain", "rejected"
_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = load_classifier()
    return _classifier


# backwards-compatible alias: the original exposed get_model()
def get_model():
    return get_classifier().model


def _public_symbol(s):
    """Per-symbol payload: old keys plus the top-k the brief asks for."""
    return dict(box=list(s["box"]), label=s["label"], conf=round(float(s["conf"]), 4),
                alt=s["alt"], alt_conf=round(float(s["alt_conf"]), 4),
                top=[[c, round(float(p), 4)] for c, p in s["top"][:3]],
                p_reject=round(float(s["p_reject"]), 4),
                kind=s.get("kind", "glyph"), split=bool(s.get("split")))


def recognise(img, method="auto", classifier=None):
    """Segmentation + classification only. Returns (readings, info, warnings)."""
    clf = classifier or get_classifier()
    # One pass: segment_image measures the line scale, then asks the classifier
    # whether any suspiciously wide mark is really several touching symbols.
    parts, info, warnings = segment_image(img, method, classifier=clf)
    if not parts:
        return [], info, warnings
    if len(parts) > MAX_SYMBOLS:
        warnings.append(f"Found {len(parts)} marks; only the first {MAX_SYMBOLS} were read.")
        parts = parts[:MAX_SYMBOLS]
    ls, lcy = line_context([p["box"] for p in parts])
    return clf.read(parts, ls, lcy), info, warnings


def interpret(symbols, info=None, warnings=None, grammar=True):
    """Turn per-symbol readings into a final, status-carrying result."""
    info = dict(info or {})
    warnings = list(warnings or [])
    info.pop("binary", None)        # the raw bitmap never goes out over the wire
    out = {
        "symbols": [_public_symbol(s) for s in symbols],
        "expression": "".join(s["label"] for s in symbols),
        "answer": None, "error": None, "corrected": False,
        "status": REJECTED, "warnings": warnings, "confidence": 0.0,
        "candidates": [], "debug": info,
    }

    ink = info.get("ink_fraction", 0.0)
    if not symbols:
        out["error"] = "No symbols found"
        warnings.append("Nothing that looks like writing was found.")
        return out
    if ink < MIN_INK_FRACTION:
        out["error"] = "The image looks blank"
        warnings.append("The image looks blank.")
        return out
    if ink > MAX_INK_FRACTION:
        out["error"] = "The image is too dark or too busy to read"
        warnings.append("Most of the image is ink, so this does not look like writing.")
        return out

    junk = [i for i, s in enumerate(symbols) if s["p_reject"] > REJECT_CONF]
    if len(junk) >= max(1, int(np.ceil(REJECT_FRACTION * len(symbols)))):
        out["error"] = "This does not look like handwritten maths"
        warnings.append(f"{len(junk)} of {len(symbols)} marks do not look like maths symbols.")
        return out

    greedy = greedy_reading(symbols)
    candidates = beam_search(symbols, top_k=TOP_K, n_candidates=N_CANDIDATES) if grammar else []
    if not grammar:
        try:
            value = evaluate(greedy)
            candidates = [dict(labels=list(greedy), dropped=[], score=0.0,
                               value=value, answer=fmt(value))]
        except (ExprError, ZeroDivisionError) as e:
            out["status"] = UNCERTAIN
            out["error"] = str(e)
            return out

    if not candidates:
        out["status"] = UNCERTAIN
        out["error"] = "These symbols do not form a sum that can be worked out"
        warnings.append("No valid reading of these symbols could be found. "
                        "Try redrawing, or tap a symbol to correct it.")
        out["confidence"] = round(overall_confidence([s["conf"] for s in symbols]), 4)
        return out

    best = candidates[0]
    conf = per_symbol_confidence(symbols, best["labels"], best["dropped"])
    overall = overall_confidence(conf)
    if overall < MIN_ANSWER_CONF:
        # The only readings that parse were assembled from the model's 4th choices.
        # That is not a reading, so offer nothing rather than a number from noise.
        out["status"] = REJECTED
        out["error"] = "These marks could not be read as handwritten maths"
        out["confidence"] = round(float(overall), 4)
        out["warnings"] = warnings + [
            "No reading of these marks was anywhere near confident enough to use."]
        return out
    out["expression"] = "".join(best["labels"])
    out["answer"] = best["answer"]
    out["confidence"] = round(float(overall), 4)
    kept_labels = [s["label"] for i, s in enumerate(symbols) if i not in best["dropped"]]
    out["corrected"] = kept_labels != best["labels"]
    out["candidates"] = [
        {"expression": "".join(c["labels"]), "answer": c["answer"],
         "score": round(c["score"], 3),
         "confidence": round(overall_confidence(
             per_symbol_confidence(symbols, c["labels"], c["dropped"])), 4)}
        for c in candidates]

    # ---- reasons to doubt the answer -----------------------------------
    reasons = []
    weak = [i for i, c in enumerate(conf) if c < LOW_CONF]
    if weak:
        shown = ", ".join(f"'{out['symbols'][i]['label']}'" for i in weak[:4])
        reasons.append(f"Not sure about {len(weak)} symbol(s): {shown}. Tap one to correct it.")
    if overall < MIN_OK_CONF:
        reasons.append("Overall confidence in this reading is low.")
    if best["dropped"]:
        reasons.append(f"Ignored {len(best['dropped'])} mark(s) that did not look like maths symbols.")
    if out["corrected"]:
        reasons.append("The most likely symbols did not form a valid sum, so a "
                       "different reading was used. Check the symbols below.")
    if len(candidates) > 1:
        rival = candidates[1]
        if rival["answer"] != best["answer"] and rival["score"] - best["score"] < CLOSE_SCORE:
            reasons.append(f"Another reading is almost as likely: "
                           f"{''.join(rival['labels'])} = {rival['answer']}.")
    if any(w.startswith(("Split", "Symbols may be touching", "The writing looks tilted",
                         "Found ")) for w in warnings):
        reasons.append("The way the marks were separated is not certain.")
    if any(w.startswith("A symbol may be missing") for w in warnings):
        reasons.append("Check that nothing is missing: one gap is wider than the others.")

    out["warnings"] = warnings + reasons
    out["status"] = UNCERTAIN if reasons else OK
    return out


def solve_image(img, method="auto", classifier=None, grammar=True):
    """The whole pipeline: image in, status-carrying result out."""
    symbols, info, warnings = recognise(img, method, classifier)
    return interpret(symbols, info, warnings, grammar)


# backwards-compatible name from the original project
def finalize(symbols, grammar=True):
    return interpret(symbols, None, None, grammar)


def resolve(symbol_tops, overrides, grammar=True):
    """Re-read a line after the user corrects a symbol, without re-running vision (P0-4).

    symbol_tops: [[[label, prob], ...], ...] -- the per-symbol top-k from /solve
    overrides:   {index: label} -- what the user says those symbols really are
    """
    symbols = []
    for i, top in enumerate(symbol_tops):
        top = [(str(c), float(p)) for c, p in top]
        if i in overrides:
            top = [(overrides[i], 1.0)]
        math_top = [(c, p) for c, p in top if c != "?"] or [("0", 1e-6)]
        symbols.append(dict(box=(0, 0, 1, 1), label=top[0][0], conf=top[0][1],
                            alt=top[1][0] if len(top) > 1 else top[0][0],
                            alt_conf=top[1][1] if len(top) > 1 else 0.0,
                            top=top, math_top=math_top, p_reject=0.0,
                            kind="glyph", split=False))
    res = interpret(symbols, {"ink_fraction": 0.01}, [], grammar)
    res.pop("debug", None)
    return res
