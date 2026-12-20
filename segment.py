"""Image -> ordered list of symbol masks. Pure OpenCV, no learning."""
import cv2
import numpy as np


def binarize(img, method="otsu"):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "adaptive":  # photos with uneven lighting
        bs = max(31, (min(gray.shape) // 8) | 1)
        bw = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            bs,
            12,
        )
    else:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() > 127:  # ink must be the minority colour (handles dark-background canvases)
        bw = 255 - bw
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def segment(bw):
    """Connected components, drop specks, merge multi-stroke symbols (=, +, x written in
    separate strokes) by horizontal overlap, then sort left to right."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = [dict(ids=[i], x=int(stats[i, 0]), y=int(stats[i, 1]), w=int(stats[i, 2]),
                  h=int(stats[i, 3]), a=int(stats[i, 4])) for i in range(1, n)]
    if not comps:
        return []
    big = max(max(c["w"], c["h"]) for c in comps)
    comps = [c for c in comps if max(c["w"], c["h"]) >= 0.12 * big and c["a"] >= 15]
    merged = True
    while merged:
        merged = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                gy = max(0, max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"]))
                if ox >= 0.5 * min(a["w"], b["w"]) and gy <= max(a["w"], b["w"]):
                    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    x1 = max(a["x"] + a["w"], b["x"] + b["w"])
                    y1 = max(a["y"] + a["h"], b["y"] + b["h"])
                    comps[i] = dict(
                        ids=a["ids"] + b["ids"],
                        x=x0,
                        y=y0,
                        w=x1 - x0,
                        h=y1 - y0,
                        a=a["a"] + b["a"],
                    )
                    del comps[j]
                    merged = True
                    break
            if merged:
                break
    comps.sort(key=lambda c: c["x"])
    out = []
    for c in comps:
        sub = labels[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
        out.append(dict(box=(c["x"], c["y"], c["w"], c["h"]),
                        mask=np.isin(sub, c["ids"]).astype(np.uint8) * 255))
    return out
