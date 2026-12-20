"""Beam search: find the most probable *valid* reading, not the first one (P0-4)."""
from mathsolver.decode import beam_search, overall_confidence, per_symbol_confidence


def sym(top, p_reject=0.0):
    return dict(label=top[0][0], conf=top[0][1], alt=top[1][0] if len(top) > 1 else top[0][0],
                alt_conf=top[1][1] if len(top) > 1 else 0.0, top=top,
                math_top=[t for t in top if t[0] != "?"], p_reject=p_reject)


def test_picks_the_most_probable_valid_reading():
    syms = [sym([("/", .45), ("1", .40)]), sym([("2", .95)]),
            sym([("+", .90)]), sym([("/", .50), ("1", .42)]), sym([("4", .97)])]
    best = beam_search(syms)[0]
    assert "".join(best["labels"]) == "12+14"


def test_corrects_more_than_two_symbols():
    """The old decoder gave up after two swaps (W7)."""
    syms = [sym([("/", .4), ("1", .35)]), sym([("/", .4), ("1", .35)]),
            sym([("+", .9)]), sym([("/", .4), ("1", .35)]), sym([("/", .4), ("1", .35)])]
    best = beam_search(syms)[0]
    assert "".join(best["labels"]) == "11+11"


def test_returns_several_ranked_candidates():
    syms = [sym([("1", .5), ("7", .45)]), sym([("+", .9)]), sym([("2", .6), ("3", .35)])]
    out = beam_search(syms, n_candidates=3)
    assert 2 <= len(out) <= 3
    assert out[0]["score"] <= out[1]["score"]
    assert all("answer" in c for c in out)


def test_drops_a_mark_the_model_calls_junk():
    syms = [sym([("1", .98)]), sym([("?", .80), (".", .10)], p_reject=.80),
            sym([("+", .95)]), sym([("2", .97)])]
    best = beam_search(syms)[0]
    assert best["dropped"] == [1]
    assert "".join(best["labels"]) == "1+2"


def test_returns_nothing_when_no_reading_parses():
    assert beam_search([sym([("+", .9)]), sym([("*", .9)])]) == []


def test_empty_input():
    assert beam_search([]) == []


def test_confidence_is_the_geometric_mean():
    syms = [sym([("1", .9)]), sym([("+", .4)]), sym([("2", .9)])]
    conf = per_symbol_confidence(syms, ["1", "+", "2"], [])
    assert conf == [0.9, 0.4, 0.9]
    assert 0.65 < overall_confidence(conf) < 0.73       # (0.9*0.4*0.9)**(1/3)


def test_decimals_are_reachable_through_the_beam():
    syms = [sym([("1", .9)]), sym([(".", .8), ("-", .15)]), sym([("5", .9)]),
            sym([("+", .9)]), sym([("2", .9)])]
    best = beam_search(syms)[0]
    assert "".join(best["labels"]) == "1.5+2"
    assert best["answer"] == "3.5"
