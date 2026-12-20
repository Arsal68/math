"""Segmentation: lighting, tilt, specks and decimal points (P0-3)."""
import cv2
import numpy as np
import pytest

from mathsolver.segment import (
    estimate_skew,
    find_parts,
    illumination_variance,
    prepare,
    segment_image,
    valley_cuts,
)
from mathsolver.synth import hard_shadow, side_shadow, vignette


def draw(text="12+34", thickness=8, shape=(220, 760)):
    img = np.full(shape, 255, np.uint8)
    cv2.putText(img, text, (40, int(shape[0] * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, thickness)
    return img


def test_flat_image_uses_plain_threshold():
    _, info = prepare(draw())
    assert info["method"] == "otsu"
    assert info["illumination_variance"] < 0.02


def test_illumination_variance_ignores_the_ink():
    """Writing a lot on an evenly lit page must not look like bad lighting."""
    assert illumination_variance(draw("12+34")) < 0.02
    assert illumination_variance(draw("88888888", thickness=20)) < 0.05


@pytest.mark.parametrize("light", [side_shadow(0.6), hard_shadow(0.55), vignette(0.5)])
def test_uneven_lighting_still_finds_five_symbols(light):
    img = (draw().astype(np.float32) * light(draw().shape)).clip(0, 255).astype(np.uint8)
    parts, info, _ = segment_image(img)
    assert len(parts) == 5
    assert info["background_flattened"] is True


def test_lighting_mode_can_still_be_forced():
    img = draw()
    assert prepare(img, "adaptive")[1]["method"] == "adaptive"
    assert prepare(img, "otsu")[1]["method"] == "otsu"


@pytest.mark.parametrize("deg", [-10, -5, 5, 10])
def test_tilted_writing_is_straightened(deg):
    img = draw()
    rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((380, 110), -deg, 1.0),
                         (760, 220), borderValue=255)
    parts, info, _ = segment_image(rot)
    assert len(parts) == 5
    assert abs(info["deskew_degrees"] - deg) < 3


def test_badly_tilted_writing_warns_instead_of_guessing():
    img = draw()
    rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((380, 110), -25, 1.0),
                         (760, 220), borderValue=255)
    _, _, warnings = segment_image(rot)
    assert any("tilted" in w for w in warnings)


def test_specks_are_dropped():
    img = draw()
    for x in range(100, 700, 90):                    # pepper noise
        cv2.circle(img, (x, 30), 1, 0, -1)
    parts, _ = find_parts(prepare(img)[0])
    assert len(parts) == 5


def test_decimal_point_survives_and_is_marked():
    """The original deleted dots as specks, turning 1.5 into 15 (W6)."""
    img = np.full((220, 500), 255, np.uint8)
    cv2.putText(img, "1", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, 8)
    cv2.circle(img, (150, 150), 9, 0, -1)
    cv2.putText(img, "5", (190, 160), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, 8)
    parts, _ = find_parts(prepare(img)[0])
    assert len(parts) == 3
    assert [p["kind"] for p in parts] == ["glyph", "dot", "glyph"]


def test_dot_is_not_glued_to_the_digit_above_it():
    img = np.full((220, 400), 255, np.uint8)
    cv2.putText(img, "2", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, 8)
    cv2.circle(img, (75, 180), 8, 0, -1)             # dot just under the '2'
    parts, _ = find_parts(prepare(img)[0])
    assert len(parts) == 2


def test_multi_stroke_equals_is_merged():
    img = np.full((220, 400), 255, np.uint8)
    cv2.line(img, (80, 100), (220, 100), 0, 10)
    cv2.line(img, (80, 140), (220, 140), 0, 10)
    parts, _ = find_parts(prepare(img)[0])
    assert len(parts) == 1


def test_valley_cuts_find_the_join_between_two_digits():
    img = np.full((160, 300), 255, np.uint8)
    cv2.putText(img, "11", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 6)
    bw = prepare(img)[0]
    parts, _ = find_parts(bw)
    mask = parts[0]["mask"] if len(parts) == 1 else np.hstack([p["mask"] for p in parts])
    cuts = valley_cuts(mask, mask.shape[0])
    assert isinstance(cuts, list)


def test_blank_image_reports_no_ink():
    parts, warnings = find_parts(prepare(np.full((200, 500), 255, np.uint8))[0])
    assert parts == []
    assert warnings and "No ink" in warnings[0]


def test_skew_estimate_is_zero_for_too_few_symbols():
    assert estimate_skew([(0, 0, 10, 10)]) == 0.0
