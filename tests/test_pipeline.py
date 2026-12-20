"""The never-silent-wrong policy: status, warnings and confidence (P0-4)."""
import numpy as np

from mathsolver.pipeline import OK, REJECTED, UNCERTAIN, interpret, resolve, solve_image
from tests.conftest import StubClassifier


def readings(labels, conf=0.95, p_reject=0.0):
    clf = StubClassifier(labels, conf, p_reject)
    parts = [dict(box=(i * 40, 10, 30, 60), mask=np.ones((60, 30), np.uint8) * 255, kind="glyph")
             for i in range(len(labels))]
    return clf.read(parts)


INFO = {"ink_fraction": 0.05}


def test_clean_reading_is_ok():
    res = interpret(readings(list("12+3")), INFO)
    assert res["status"] == OK
    assert res["answer"] == "15"
    assert res["warnings"] == []
    assert res["confidence"] > 0.9


def test_weak_symbol_makes_it_uncertain():
    res = interpret(readings(list("12+3"), conf=0.35), INFO)
    assert res["status"] == UNCERTAIN
    assert any("Not sure about" in w for w in res["warnings"])
    assert res["answer"] is not None                 # an answer is still offered


def test_blank_input_is_rejected():
    assert interpret([], {"ink_fraction": 0.0})["status"] == REJECTED
    assert interpret(readings(list("12")), {"ink_fraction": 0.0})["status"] == REJECTED


def test_mostly_junk_is_rejected():
    res = interpret(readings(list("12+3"), conf=0.2, p_reject=0.7), INFO)
    assert res["status"] == REJECTED
    assert res["answer"] is None


def test_unreadable_symbols_give_no_answer_rather_than_a_guess():
    res = interpret(readings(["+", "*"]), INFO)
    assert res["answer"] is None
    assert res["status"] in (UNCERTAIN, REJECTED)
    assert res["error"]


def test_old_response_fields_are_still_present():
    res = interpret(readings(list("12+3")), INFO)
    for key in ("symbols", "expression", "answer", "error", "corrected"):
        assert key in res
    for key in ("status", "warnings", "confidence", "candidates"):
        assert key in res
    assert len(res["symbols"][0]["top"]) == 3        # per-symbol top-3


def test_segmentation_doubt_propagates_to_the_status():
    res = interpret(readings(list("12+3")), INFO, ["Split one wide mark into 2 symbols."])
    assert res["status"] == UNCERTAIN
    assert any("separated" in w for w in res["warnings"])


def test_resolve_updates_the_answer_without_vision():
    tops = [[["/", 0.55], ["1", 0.40]], [["2", 0.95]], [["+", 0.93]], [["3", 0.90]]]
    before = resolve(tops, {})
    after = resolve(tops, {0: "1"})
    assert after["expression"] == "12+3"
    assert after["answer"] == "15"
    assert after["status"] == OK
    assert before["status"] == UNCERTAIN             # grammar had to overrule the model


def test_resolve_can_make_a_decimal():
    tops = [[["1", .9]], [["-", .5], [".", .45]], [["5", .9]]]
    assert resolve(tops, {1: "."})["answer"] == "1.5"


def test_noise_image_is_not_answered(stub):
    noise = (np.random.default_rng(0).random((200, 600)) * 255).astype(np.uint8)
    res = solve_image(noise)
    assert res["answer"] is None or res["status"] != OK
