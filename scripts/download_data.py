#!/usr/bin/env python3
"""Fetch the handwriting datasets, with fallback mirrors and checksums (P0-1).

The original project pulled MNIST from a single third-party mirror with no
integrity check (W9). This script:

  * tries several mirrors per file and verifies SHA-256 before accepting one;
  * records what it actually obtained in data/MANIFEST.json, so the evaluation
    report can state which data is real handwriting and which is synthetic;
  * documents the licence of every source and never downloads anything silently.

    python scripts/download_data.py              # everything it can reach
    python scripts/download_data.py --only mnist
    python scripts/download_data.py --list       # sources and licences, no download

Datasets that are not downloadable from a restricted network can be dropped in
by hand: the paths printed by --list are the ones train.py looks for.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
MANIFEST = os.path.join(DATA, "MANIFEST.json")
UA = {"User-Agent": "math-solver/2.0 (dataset fetcher)"}

# --------------------------------------------------------------------------
# MNIST: real human handwritten digits. Several mirrors, one checksum each.
# The digests below are the published MNIST files; every mirror is checked
# against them, so a tampered or truncated mirror is rejected rather than used.
# --------------------------------------------------------------------------
MNIST_MIRRORS = [
    "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data",
    "https://raw.githubusercontent.com/fgnt/mnist/master",
    "https://ossci-datasets.s3.amazonaws.com/mnist",
    "https://storage.googleapis.com/cvdf-datasets/mnist",
]
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": (
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609", 9912422),
    "train-labels-idx1-ubyte.gz": (
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c", 28881),
    "t10k-images-idx3-ubyte.gz": (
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6", 1648877),
    "t10k-labels-idx1-ubyte.gz": (
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6", 4542),
}

DATASETS = {
    "mnist": {
        "what": "60k+10k real handwritten digits, 28x28 (digits 0-9 only)",
        "licence": "Creative Commons Attribution-Share Alike 3.0 (Yann LeCun, Corinna Cortes)",
        "dir": "mnist",
        "real_handwriting": True,
        "covers": "0123456789",
    },
    "hasy": {
        "what": "HASYv2: 168k real handwritten symbol images, 369 classes, "
                "includes + - ( ) = / and digits",
        "licence": "CC BY-SA 4.0 (Martin Thoma). Cite arXiv:1701.08380.",
        "dir": "hasy",
        "real_handwriting": True,
        "covers": "0123456789+-*/()=",
        "urls": ["https://zenodo.org/record/259444/files/HASYv2.tar.bz2"],
        "expect": "hasy/HASYv2/hasy-data-labels.csv + hasy-data/*.png",
        "note": "Hosted on Zenodo. If Zenodo is unreachable, download HASYv2.tar.bz2 "
                "by hand, extract it into data/hasy/ and re-run train.py.",
    },
    "emnist": {
        "what": "EMNIST Digits: 280k real handwritten digits (a larger MNIST)",
        "licence": "NIST Special Database 19 terms; free for research. Cite arXiv:1702.05373.",
        "dir": "emnist",
        "real_handwriting": True,
        "covers": "0123456789",
        "urls": ["https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"],
        "expect": "emnist/emnist-digits-train-images-idx3-ubyte.gz (+ labels, test)",
        "note": "NIST hosts this behind a slow link and some networks block it. "
                "Optional: MNIST already covers the same classes.",
    },
    "crohme": {
        "what": "CROHME: online handwritten maths expressions (InkML traces) -- "
                "rendered to symbol images by this script",
        "licence": "Research use, CROHME/TC11 competition terms. Cite the CROHME papers.",
        "dir": "crohme",
        "real_handwriting": True,
        "covers": "0123456789+-*/()=.",
        "urls": ["https://www.isical.ac.in/~crohme/", "https://www.cs.rit.edu/~crohme2019/"],
        "expect": "crohme/**/*.inkml",
        "note": "Registration is required, so this cannot be fetched automatically. "
                "Drop the .inkml files into data/crohme/ and run "
                "`python scripts/download_data.py --render-crohme`.",
    },
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: str, timeout: int = 180) -> bool:
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
        return True
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"      ! {type(e).__name__}: {str(e)[:90]}")
        return False


def get_mnist(force: bool = False) -> dict:
    """Download the four MNIST files, trying each mirror until one verifies."""
    out = os.path.join(DATA, "mnist")
    os.makedirs(out, exist_ok=True)
    got, used = {}, []
    for name, (digest, size) in MNIST_FILES.items():
        path = os.path.join(out, name)
        if os.path.exists(path) and not force and sha256(path) == digest:
            print(f"  [ok]   {name} (already present, checksum verified)")
            got[name] = digest
            continue
        for mirror in MNIST_MIRRORS:
            print(f"  [get]  {name} <- {mirror.split('/')[2]}")
            if not fetch(f"{mirror}/{name}", path):
                continue
            actual = sha256(path)
            if actual != digest:
                print(f"      ! checksum mismatch ({actual[:12]}... != {digest[:12]}...), rejecting")
                os.remove(path)
                continue
            if os.path.getsize(path) != size:
                print("      ! unexpected size, rejecting")
                os.remove(path)
                continue
            print("      verified")
            got[name] = digest
            used.append(mirror)
            break
        else:
            raise SystemExit(
                f"Could not obtain {name} from any mirror.\n"
                f"Download it by hand into {out}/ and re-run."
            )
    return {"files": got, "mirrors_used": sorted(set(used))}


def load_mnist(data_dir: str | None = None):
    """(train_images, train_labels, test_images, test_labels) as uint8 arrays."""
    d = data_dir or os.path.join(DATA, "mnist")
    missing = [f for f in MNIST_FILES if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise FileNotFoundError(
            "MNIST is not downloaded yet. Run:  python scripts/download_data.py --only mnist"
        )

    def img(f):
        with gzip.open(os.path.join(d, f)) as g:
            return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 28, 28)

    def lab(f):
        with gzip.open(os.path.join(d, f)) as g:
            return np.frombuffer(g.read(), np.uint8, offset=8)

    names = list(MNIST_FILES)
    return img(names[0]), lab(names[1]), img(names[2]), lab(names[3])


def try_optional(key: str) -> dict:
    """Attempt an optional dataset; report honestly when it cannot be reached."""
    spec = DATASETS[key]
    out = os.path.join(DATA, spec["dir"])
    os.makedirs(out, exist_ok=True)
    if any(os.scandir(out)):
        print(f"  [ok]   {key}: files already present in data/{spec['dir']}/")
        return {"status": "present", "licence": spec["licence"]}
    for url in spec.get("urls", []):
        host = url.split("/")[2]
        print(f"  [try]  {key} <- {host}")
        dest = os.path.join(out, url.rsplit("/", 1)[-1])
        if url.endswith("/"):
            print("      (landing page only, registration required)")
            break
        if fetch(url, dest, timeout=60):
            print(f"      downloaded {os.path.getsize(dest)} bytes -- extract it, then re-run train.py")
            return {"status": "downloaded", "licence": spec["licence"], "source": url}
    print(f"      unreachable from this machine. {spec['note']}")
    return {"status": "unavailable", "licence": spec["licence"],
            "expected_path": f"data/{spec['expect']}", "note": spec["note"]}


def render_crohme() -> dict:
    """Turn CROHME InkML traces into per-symbol images under data/crohme/symbols/."""
    import glob
    import xml.etree.ElementTree as ET

    import cv2

    files = glob.glob(os.path.join(DATA, "crohme", "**", "*.inkml"), recursive=True)
    if not files:
        print("  no .inkml files in data/crohme/ -- nothing to render")
        return {"status": "unavailable", "symbols": 0}
    out = os.path.join(DATA, "crohme", "symbols")
    os.makedirs(out, exist_ok=True)
    keep = set("0123456789+-*/()=.")
    n = 0
    for path in files:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        ns = {"ink": "http://www.w3.org/2003/InkML"}
        traces = {}
        for t in root.findall(".//ink:trace", ns) or root.findall(".//trace"):
            pts = []
            for chunk in (t.text or "").strip().split(","):
                v = chunk.split()
                if len(v) >= 2:
                    pts.append((float(v[0]), float(v[1])))
            if pts:
                traces[t.get("id")] = pts
        for grp in root.findall(".//ink:traceGroup/ink:traceGroup", ns):
            ann = grp.find("ink:annotation", ns)
            label = (ann.text or "").strip() if ann is not None else ""
            label = {"x": "*", "times": "*", "div": "/", "\\div": "/"}.get(label, label)
            if label not in keep:
                continue
            pts = [p for v in grp.findall("ink:traceView", ns)
                   for p in traces.get(v.get("traceDataRef"), [])]
            if len(pts) < 2:
                continue
            a = np.array(pts, float)
            a -= a.min(0)
            scale = 80.0 / max(a.max(0).max(), 1e-6)
            a = (a * scale + 10).astype(np.int32)
            img = np.zeros((int(a[:, 1].max()) + 12, int(a[:, 0].max()) + 12), np.uint8)
            cv2.polylines(img, [a], False, 255, 4, cv2.LINE_AA)
            safe = {"+": "plus", "-": "minus", "*": "times", "/": "div",
                    "(": "lpar", ")": "rpar", "=": "eq",
                    ".": "dot"}.get(label, label)
            cv2.imwrite(os.path.join(out, f"{safe}_{n:06d}.png"), img)
            n += 1
    print(f"  rendered {n} real handwritten symbols to data/crohme/symbols/")
    return {"status": "rendered" if n else "unavailable", "symbols": n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(DATASETS), help="fetch just one dataset")
    ap.add_argument("--list", action="store_true",
                    help="show sources and licences, download nothing")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--render-crohme", action="store_true",
                    help="render InkML traces already in data/crohme/")
    a = ap.parse_args()

    if a.list:
        for k, s in DATASETS.items():
            print(f"\n{k}\n  {s['what']}\n  licence: {s['licence']}\n  path: data/{s['dir']}/")
            if "expect" in s:
                print(f"  manual drop-in: data/{s['expect']}")
        return

    os.makedirs(DATA, exist_ok=True)
    man = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}
    if os.path.exists(MANIFEST):
        with contextlib.suppress(json.JSONDecodeError, OSError), open(MANIFEST) as f:
            man["datasets"] = json.load(f).get("datasets", {})

    if a.render_crohme:
        man["datasets"]["crohme"] = {**DATASETS["crohme"], **render_crohme()}
    else:
        wanted = [a.only] if a.only else list(DATASETS)
        for key in wanted:
            print(f"\n== {key}: {DATASETS[key]['what']}")
            print(f"   licence: {DATASETS[key]['licence']}")
            if key == "mnist":
                info = get_mnist(a.force)
                info.update(status="ok", licence=DATASETS[key]["licence"])
            else:
                info = try_optional(key)
            man["datasets"][key] = {"covers": DATASETS[key]["covers"],
                                    "real_handwriting": DATASETS[key]["real_handwriting"],
                                    **info}

    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=2)
    print(f"\nmanifest -> {os.path.relpath(MANIFEST, HERE)}")
    real = [k for k, v in man["datasets"].items()
            if v.get("real_handwriting") and v.get("status") in ("ok", "present", "rendered")]
    print("real handwriting available:", ", ".join(real) or "none")
    missing = [k for k, v in man["datasets"].items() if v.get("status") == "unavailable"]
    if missing:
        print("not reachable (operators stay synthetic):", ", ".join(missing))


import numpy as np  # noqa: E402  (after the docstring so --list works without numpy tricks)

if __name__ == "__main__":
    sys.exit(main())
