"""Image -> ordered list of symbol masks (P0-3).

Fixes three weaknesses of the original:

  W2  touching symbols were silently merged into one component. Wide components
      are now cut at vertical-projection valleys, and a cut is kept only if the
      classifier is more confident about the pieces than about the whole. If a
      component still looks wrong, the caller is warned instead of guessing.
  W8  phone photos needed a manual "uneven lighting" tick. The background is now
      flattened by dividing out a heavily blurred copy, Otsu and adaptive
      thresholding are chosen automatically from the measured illumination
      spread, and tilted photos are deskewed.
  W6  decimal points were deleted as specks. Small round components near the
      baseline are now kept and marked.
"""
import cv2
import numpy as np

from .config import (
    DESKEW_MAX_DEG,
    DOT_MAX_REL,
    GAP_WARN_MULT,
    GAP_WARN_REL,
    ILLUM_FLATTEN,
    ILLUM_VAR_THRESHOLD,
    MAX_SPLITS,
    SPECK_AREA,
    SPECK_REL,
    SPLIT_COUNT_PENALTY,
    SPLIT_MAX_WHOLE_CONF,
    SPLIT_MIN_GAIN,
    SPLIT_MIN_PART_REL,
    WIDE_REL,
)
from .symbols import line_context


# ----------------------------------------------------------------------
# binarisation
# ----------------------------------------------------------------------
def illumination_variance(gray):
    """How unevenly lit the page is: spread of the paper, 0 = evenly lit.

    The ink has to be removed first or the measurement just reports how much
    writing is on the page. A morphological closing fills dark strokes with the
    brightness of the paper around them, leaving the lighting behind.
    """
    small = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    paper = cv2.GaussianBlur(paper, (0, 0), 6).astype(np.float32)
    return float(paper.std() / max(paper.mean(), 1.0))


def flatten_background(gray):
    """Divide out a heavily blurred copy of the image: removes shadows and vignetting."""
    k = max(15, (min(gray.shape) // 6) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    flat = cv2.divide(gray, bg, scale=192)
    return np.clip(flat, 0, 255).astype(np.uint8)


def prepare(img, method="auto"):
    """Grey image -> (binary ink mask, info dict).

    method: "auto" (default), "otsu" or "adaptive". The last two stay available
    as a manual override, as the brief asks, but nobody has to use them.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    var = illumination_variance(gray)
    flattened = var > ILLUM_FLATTEN
    work = flatten_background(gray) if flattened else gray
    # Flattening usually removes the shadow outright, and a global Otsu on a flat
    # image is cleaner than adaptive thresholding, which invents speckle near
    # hard edges. Adaptive is kept for pages that are still uneven afterwards.
    residual = illumination_variance(work) if flattened else var
    chosen = method
    if method == "auto":
        chosen = "adaptive" if residual > ILLUM_VAR_THRESHOLD else "otsu"
    work = cv2.GaussianBlur(work, (5, 5), 0)
    if chosen == "adaptive":
        bs = max(31, (min(work.shape) // 8) | 1)
        bw = cv2.adaptiveThreshold(work, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, bs, 12)
    else:
        _, bw = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() > 127:                       # ink must be the minority colour
        bw = 255 - bw
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    info = {"method": chosen, "requested": method, "illumination_variance": round(var, 4),
            "illumination_after_flattening": round(residual, 4), "background_flattened": flattened,
            "ink_fraction": round(float((bw > 0).mean()), 5), "deskew_degrees": 0.0}
    return bw, info


def binarize(img, method="auto"):
    """Backwards-compatible wrapper returning only the binary image."""
    return prepare(img, method)[0]


# ----------------------------------------------------------------------
# deskew
# ----------------------------------------------------------------------
def estimate_skew(boxes):
    """Angle of the writing line in degrees, from the centres of the tall glyphs."""
    if len(boxes) < 3:
        return 0.0
    hs = np.array([b[3] for b in boxes], float)
    keep = [b for b, h in zip(boxes, hs, strict=True) if h >= 0.5 * hs.max()]
    if len(keep) < 3:
        return 0.0
    x = np.array([b[0] + b[2] / 2.0 for b in keep])
    y = np.array([b[1] + b[3] / 2.0 for b in keep])
    if np.ptp(x) < 1e-6:            # ndarray.ptp() was removed in NumPy 2
        return 0.0
    slope = np.polyfit(x, y, 1)[0]
    return float(np.degrees(np.arctan(slope)))


def rotate(bw, deg):
    h, w = bw.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(bw, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    return out


# ----------------------------------------------------------------------
# connected components
# ----------------------------------------------------------------------
def _is_dotlike(c, line_scale):
    tall = max(c["w"], c["h"])
    if tall > DOT_MAX_REL * line_scale:
        return False
    ratio = c["w"] / max(c["h"], 1)
    return 0.4 < ratio < 2.5 and c["a"] >= 0.35 * c["w"] * c["h"]


def raw_components(bw):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    return labels, [dict(ids=[i], x=int(stats[i, 0]), y=int(stats[i, 1]), w=int(stats[i, 2]),
                         h=int(stats[i, 3]), a=int(stats[i, 4])) for i in range(1, n)]


def find_parts(bw):
    """Connected components -> ordered parts, with specks dropped but dots kept."""
    labels, comps = raw_components(bw)
    if not comps:
        return [], ["No ink found in the image."]
    warnings = []
    hs = [c["h"] for c in comps]
    line_scale = float(np.median([h for h in hs if h >= 0.5 * max(hs)]) or max(hs))
    kept = []
    for c in comps:
        if c["a"] < SPECK_AREA:
            continue
        if max(c["w"], c["h"]) < SPECK_REL * line_scale and not _is_dotlike(c, line_scale):
            continue
        kept.append(c)
    if not kept:
        return [], ["Only specks were found -- nothing that looks like writing."]

    # merge multi-stroke symbols ('=', '+', 'x' drawn as separate strokes),
    # but never glue a decimal point onto the digit above it.
    merged = True
    while merged:
        merged = False
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                a, b = kept[i], kept[j]
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                gy = max(0, max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"]))
                dot_and_glyph = (_is_dotlike(a, line_scale) != _is_dotlike(b, line_scale))
                wide_ratio = max(a["w"], b["w"]) / max(1, min(a["w"], b["w"]))
                if (ox >= 0.5 * min(a["w"], b["w"]) and gy <= 0.8 * max(a["w"], b["w"])
                        and not (dot_and_glyph and wide_ratio > 1.8)):
                    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    x1 = max(a["x"] + a["w"], b["x"] + b["w"])
                    y1 = max(a["y"] + a["h"], b["y"] + b["h"])
                    kept[i] = dict(ids=a["ids"] + b["ids"], x=x0, y=y0,
                                   w=x1 - x0, h=y1 - y0, a=a["a"] + b["a"])
                    del kept[j]
                    merged = True
                    break
            if merged:
                break

    kept.sort(key=lambda c: c["x"])
    parts = []
    for c in kept:
        sub = labels[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
        parts.append(dict(box=(c["x"], c["y"], c["w"], c["h"]),
                          mask=np.isin(sub, c["ids"]).astype(np.uint8) * 255,
                          kind="dot" if _is_dotlike(c, line_scale) else "glyph",
                          split=False))
    return parts, warnings


# ----------------------------------------------------------------------
# touching symbols (W2)
# ----------------------------------------------------------------------
def valley_cuts(mask, line_scale, max_cuts=MAX_SPLITS):
    """Columns where a wide blob is thinnest -- candidate places to cut it."""
    prof = (mask > 0).sum(0).astype(np.float32)
    if prof.size < 8:
        return []
    k = max(3, int(round(0.08 * line_scale)) | 1)
    smooth = cv2.GaussianBlur(prof.reshape(1, -1), (k, 1), 0).ravel()
    w = len(smooth)
    edge = max(3, int(0.22 * line_scale))           # never cut right at the ends
    sep = max(4, int(0.42 * line_scale))            # cuts must be this far apart
    order = np.argsort(smooth)
    cuts = []
    for i in order:
        if i < edge or i > w - edge:
            continue
        if smooth[i] > 0.75 * smooth.mean() + 0.25 * smooth.max():
            break                                    # no real valley left
        if all(abs(i - c) >= sep for c in cuts):
            cuts.append(int(i))
        if len(cuts) >= max_cuts:
            break
    return sorted(cuts)


def _slice_part(part, x0, x1):
    x, y, w, h = part["box"]
    sub = part["mask"][:, x0:x1]
    ys, xs = np.nonzero(sub)
    if len(xs) == 0:
        return None
    sub = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return dict(box=(x + x0 + int(xs.min()), y + int(ys.min()), sub.shape[1], sub.shape[0]),
                mask=sub, kind="glyph", split=True)


def refine_touching(parts, scorer, line_scale):
    """Split suspiciously wide components, keeping a cut only when it helps.

    `scorer(parts) -> array of confidences` is the classifier's own opinion, so
    the decision is made by the model rather than by a width rule alone.
    """
    if scorer is None or not parts:
        return parts, []
    out, warnings = [], []
    for part in parts:
        x, y, w, h = part["box"]
        if part["kind"] == "dot" or w <= WIDE_REL * line_scale:
            out.append(part)
            continue
        whole_conf = float(scorer([part])[0])
        if whole_conf >= SPLIT_MAX_WHOLE_CONF:
            # The model reads this wide mark confidently as one symbol (a long
            # minus, a wide '=' ). Cutting it would invent symbols, so leave it.
            out.append(part)
            continue
        cuts = valley_cuts(part["mask"], line_scale)
        best, best_score = [part], whole_conf
        expect = int(np.clip(round(w / max(line_scale, 1e-6)), 2, MAX_SPLITS + 1))
        for k in range(2, min(len(cuts), MAX_SPLITS) + 1 + 1):
            if k - 1 > len(cuts):
                break
            chosen = sorted(cuts[:k - 1])
            bounds = [0] + chosen + [w]
            pieces = [p for a, b in zip(bounds, bounds[1:], strict=False)
                      if (p := _slice_part(part, a, b))]
            if len(pieces) < 2:
                continue
            if any(pc["box"][2] < SPLIT_MIN_PART_REL * line_scale
                   and pc["box"][3] > DOT_MAX_REL * line_scale for pc in pieces):
                continue                      # a tall, hair-thin sliver is not a symbol
            scores = scorer(pieces)
            # geometric mean, with a price on each extra piece beyond what the width implies
            score = float(np.exp(np.mean(np.log(np.clip(scores, 1e-6, 1.0)))))
            score -= SPLIT_COUNT_PENALTY * abs(len(pieces) - expect)
            if score > best_score + SPLIT_MIN_GAIN:
                best, best_score = pieces, score
        if len(best) > 1:
            warnings.append(f"Split one wide mark into {len(best)} symbols.")
        elif w > WIDE_REL * line_scale * 1.25:
            warnings.append("Symbols may be touching: one mark is much wider than the others.")
        out.extend(best)
    out.sort(key=lambda p: p["box"][0])
    return out, warnings


def gap_warnings(parts, line_scale):
    """Warn when the marks have a hole in them.

    A fine-liner stroke can be eroded away completely by thresholding, so a '*'
    or '+' vanishes and "81*7" is read as "817" -- all remaining symbols
    confident, nothing obviously wrong, a clean wrong answer. The give-away is
    the gap it leaves behind, so an unusually wide hole is reported.
    """
    if len(parts) < 2:
        return []
    boxes = [p["box"] for p in parts]
    gaps = [boxes[i + 1][0] - (boxes[i][0] + boxes[i][2]) for i in range(len(boxes) - 1)]
    positive = [g for g in gaps if g > 0]
    typical = float(np.median(positive)) if positive else 0.0
    limit = max(GAP_WARN_REL * line_scale, GAP_WARN_MULT * typical)
    wide = [i for i, g in enumerate(gaps) if g > limit]
    if not wide:
        return []
    return ["A symbol may be missing: there is a wide gap "
            + ("in a few places." if len(wide) > 1
               else f"after the {_ordinal(wide[0] + 1)} mark.")]


def _ordinal(n):
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(n, f"{n}th")


# ----------------------------------------------------------------------
# top level
# ----------------------------------------------------------------------
def segment_image(img, method="auto", scorer=None, deskew=True, classifier=None):
    """Full geometry stage: returns (parts, info, warnings).

    Pass `classifier` rather than `scorer` and the line scale is measured first,
    then handed to the classifier, so judging candidate splits needs only one
    segmentation pass.
    """
    bw, info = prepare(img, method)
    parts, warnings = find_parts(bw)
    if deskew and parts:
        deg = estimate_skew([p["box"] for p in parts])
        if 0.6 < abs(deg) <= DESKEW_MAX_DEG:
            bw = rotate(bw, deg)
            info["deskew_degrees"] = round(deg, 2)
            parts, warnings = find_parts(bw)
        elif abs(deg) > DESKEW_MAX_DEG:
            warnings.append(
                f"The writing looks tilted by about {abs(deg):.0f} degrees; "
                "straighten the photo for a better reading.")
    if not parts:
        return [], info, warnings
    line_scale, line_cy = line_context([p["box"] for p in parts])
    if scorer is None and classifier is not None:
        scorer = classifier.make_scorer(line_scale, line_cy)
    parts, w2 = refine_touching(parts, scorer, line_scale)
    info["line_scale"] = round(float(line_scale), 1)
    info["binary"] = bw
    return parts, info, warnings + w2 + gap_warnings(parts, line_scale)


# kept for compatibility with the original flat API
def segment(bw):
    return find_parts(bw)[0]
