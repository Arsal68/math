"""The incremental grammar must never prune a reading the parser would accept."""
import itertools

from mathsolver.grammar import feasible, is_complete
from mathsolver.parser import ExprError, evaluate

ALPHABET = list("0123456789+-*/()=.")


def test_grammar_never_rejects_something_the_parser_accepts():
    bad = []
    for length in (1, 2, 3, 4):
        for t in itertools.product(ALPHABET, repeat=length):
            try:
                evaluate(list(t))
            except (ExprError, ZeroDivisionError):
                continue
            if not is_complete(t):
                bad.append("".join(t))
    assert bad == [], f"grammar wrongly pruned: {bad[:10]}"


def test_prefixes_of_valid_expressions_stay_feasible():
    for expr in ["12+(3*4)=", "1.5+2", "2(3+4)", "-5+3", "(1+2)*(3-4)"]:
        for i in range(1, len(expr) + 1):
            assert feasible(list(expr[:i])), f"{expr[:i]!r} should still be reachable"


def test_obvious_nonsense_is_pruned():
    for expr in ["+2", "1)", "1..", "1.2.", "=1", "()"]:
        assert not is_complete(list(expr))
