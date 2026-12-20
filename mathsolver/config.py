"""Tunable thresholds for the whole pipeline, in one place.

Every number a reviewer might want to argue about lives here rather than being
sprinkled through the code. Values can be overridden with environment variables
prefixed MATHSOLVER_ (e.g. MATHSOLVER_LOW_CONF=0.5).
"""
import os


def _f(name: str, default: float) -> float:
    return float(os.environ.get("MATHSOLVER_" + name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get("MATHSOLVER_" + name, default))


# ---- classifier -------------------------------------------------------
IMG = 28                 # network input is IMG x IMG, two channels
BOX = 20                 # MNIST-style: longest side scaled to this many px
STRETCH = 24             # aspect-destroying view: glyph stretched to this box
N_GEOM = 9               # length of the geometric side-input vector

# ---- confidence / status policy (P0-4) --------------------------------
LOW_CONF = _f("LOW_CONF", 0.60)        # a symbol below this makes the result "uncertain"
REJECT_CONF = _f("REJECT_CONF", 0.50)  # p(reject) above this for a symbol -> junk
MIN_OK_CONF = _f("MIN_OK_CONF", 0.50)  # overall confidence below this -> "uncertain"
MIN_ANSWER_CONF = _f("MIN_ANSWER_CONF", 0.08)  # below this, give no answer at all: a
                                       # reading assembled from 4th choices is not a reading
CLOSE_SCORE = _f("CLOSE_SCORE", 2.0)   # nats; rival reading within this and a different
                                       # answer -> "uncertain" (ambiguous)
REJECT_FRACTION = _f("REJECT_FRACTION", 0.5)  # this share of symbols junk -> "rejected"
MIN_INK_FRACTION = _f("MIN_INK_FRACTION", 0.0004)  # less ink than this -> blank
MAX_INK_FRACTION = _f("MAX_INK_FRACTION", 0.60)    # more ink than this -> not writing

# ---- segmentation (P0-3) ----------------------------------------------
SPECK_AREA = _i("SPECK_AREA", 12)       # absolute minimum ink pixels for a component
SPECK_REL = _f("SPECK_REL", 0.08)       # size relative to the tallest component
DOT_MAX_REL = _f("DOT_MAX_REL", 0.34)   # a "." is at most this tall relative to the line
WIDE_REL = _f("WIDE_REL", 1.15)         # wider than this x line height -> maybe touching
GAP_WARN_REL = _f("GAP_WARN_REL", 0.45)  # a hole this wide (x line height) between marks
GAP_WARN_MULT = _f("GAP_WARN_MULT", 2.2)  # or this many times the typical gap -> a symbol
                                        # may have been missed, e.g. a thin pen stroke lost
SPLIT_MIN_GAIN = _f("SPLIT_MIN_GAIN", 0.08)  # split kept only if parts beat the whole by this
MAX_SPLITS = _i("MAX_SPLITS", 3)        # most cuts tried in one wide component
SPLIT_MAX_WHOLE_CONF = _f("SPLIT_MAX_WHOLE_CONF", 0.85)  # don't cut a mark the model is
                                        # already sure about as a single symbol
SPLIT_MIN_PART_REL = _f("SPLIT_MIN_PART_REL", 0.14)      # a sliver this thin is not a symbol
SPLIT_COUNT_PENALTY = _f("SPLIT_COUNT_PENALTY", 0.10)    # price of each extra piece
DESKEW_MAX_DEG = _f("DESKEW_MAX_DEG", 12.0)
ILLUM_FLATTEN = _f("ILLUM_FLATTEN", 0.04)      # background spread above this -> flatten it
ILLUM_VAR_THRESHOLD = _f("ILLUM_VAR_THRESHOLD", 0.18)  # still uneven after that -> adaptive

# ---- decoding ---------------------------------------------------------
BEAM_WIDTH = _i("BEAM_WIDTH", 24)
TOP_K = _i("TOP_K", 4)                  # alternatives considered per symbol
N_CANDIDATES = _i("N_CANDIDATES", 3)    # interpretations returned

# ---- limits (P0-7) ----------------------------------------------------
MAX_SYMBOLS = _i("MAX_SYMBOLS", 48)
MAX_UPLOAD_MB = _f("MAX_UPLOAD_MB", 6.0)
MAX_PIXELS = _i("MAX_PIXELS", 4_000_000)
RATE_LIMIT_PER_MIN = _i("RATE_LIMIT_PER_MIN", 40)
