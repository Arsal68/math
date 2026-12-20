"""Grammar-constrained beam search over the per-symbol alternatives (P0-4).

The original decoder tried the 2nd and 3rd guess for at most two symbols and
stopped at the first sequence that parsed (W7). That both misses corrections
needing three changes and, worse, accepts the first *valid* reading rather than
the most *probable* one -- which is how a confident wrong answer appeared.

This is a proper search. Readings are extended symbol by symbol, impossible
prefixes are dropped using the incremental grammar, and the surviving complete
readings are ranked by total negative log probability. Several interpretations
come back, so the caller can see when the best two disagree.
"""
import math

import numpy as np

from .config import BEAM_WIDTH, N_CANDIDATES, REJECT_CONF, TOP_K
from .grammar import GrammarState
from .parser import ExprError, evaluate, fmt

NEG_INF = float("-inf")


def _options(sym, top_k, allow_delete):
    """(label, cost) choices for one segmented mark; label None means 'drop it'."""
    opts = [(c, -math.log(max(p, 1e-9))) for c, p in sym["math_top"][:top_k]]
    if allow_delete and sym.get("p_reject", 0.0) > REJECT_CONF:
        # the model says this mark is not a maths symbol; dropping it is allowed,
        # priced by how sure it is. Any dropped mark is reported as a warning.
        opts.append((None, -math.log(max(sym["p_reject"], 1e-9))))
    return opts


def beam_search(symbols, width=BEAM_WIDTH, top_k=TOP_K, n_candidates=N_CANDIDATES,
                allow_delete=True):
    """Rank readings of the whole line.

    Returns a list of dicts: labels, dropped indices, score (nats, lower is
    better), value (Fraction) and answer (string), best first.
    """
    if not symbols:
        return []
    beams = [(0.0, GrammarState(), (), ())]          # score, state, labels, dropped
    for i, sym in enumerate(symbols):
        nxt = []
        for score, state, labels, dropped in beams:
            for label, cost in _options(sym, top_k, allow_delete):
                if label is None:
                    nxt.append((score + cost, state, labels, dropped + (i,)))
                    continue
                st = state.step(label)
                if st is None:
                    continue
                nxt.append((score + cost, st, labels + (label,), dropped))
        if not nxt:
            return []
        nxt.sort(key=lambda b: b[0])
        beams = nxt[:width]

    out, seen = [], set()
    for score, state, labels, dropped in sorted(beams, key=lambda b: b[0]):
        if not labels or not state.complete:
            continue
        expr = "".join(labels)
        if expr in seen:
            continue
        try:
            value = evaluate(list(labels))
        except (ExprError, ZeroDivisionError):
            continue
        seen.add(expr)
        out.append(dict(labels=list(labels), dropped=list(dropped), score=float(score),
                        value=value, answer=fmt(value)))
        if len(out) >= n_candidates:
            break
    return out


def per_symbol_confidence(symbols, labels, dropped):
    """Calibrated probability the winning reading assigns to each mark."""
    conf, k = [], 0
    for i, sym in enumerate(symbols):
        if i in dropped:
            conf.append(float(sym.get("p_reject", 0.0)))
            continue
        want = labels[k] if k < len(labels) else None
        k += 1
        p = dict(sym["top"]).get(want)
        if p is None:
            p = dict(sym["math_top"]).get(want, 0.0)
        conf.append(float(p))
    return conf


def overall_confidence(conf):
    """Geometric mean of the per-symbol probabilities: one number for the line."""
    if not conf:
        return 0.0
    return float(np.exp(np.mean(np.log(np.clip(conf, 1e-9, 1.0)))))


def greedy_reading(symbols):
    """What the model says with no grammar help at all, for the no-grammar baseline."""
    return [s["label"] for s in symbols]
