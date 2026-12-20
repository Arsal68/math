"""The parser: exact arithmetic, decimals, and clear refusals (P0-5)."""
import pytest

from mathsolver.parser import ExprError, evaluate, fmt, tokenize


@pytest.mark.parametrize("expr,want", [
    ("12+(3*4)", "24"), ("2(3+4)", "14"), ("-5+3", "-2"), ("10/4", "2.5"),
    ("1.5+2", "3.5"), ("0.1+0.2", "0.3"), ("3.25*4", "13"), ("100-1.5", "98.5"),
    ("2+3*4", "14"), ("(2+3)*4", "20"), ("7", "7"), ("12+3=", "15"),
    ("0.5*0.5", "0.25"), ("1/8", "0.125"), ("3*-2", "-6"),
])
def test_values(expr, want):
    assert fmt(evaluate(list(expr))) == want


def test_decimals_are_exact_not_floating_point():
    # 0.1 + 0.2 is 0.30000000000000004 in binary floating point; Fractions are exact.
    assert fmt(evaluate(list("0.1+0.2"))) == "0.3"
    assert evaluate(list("0.1+0.2")) == evaluate(list("0.3"))


def test_repeating_decimal_is_rounded_not_wrong():
    assert fmt(evaluate(list("1/3"))).startswith("0.3333")


@pytest.mark.parametrize("expr,msg", [
    ("1..5", "two decimal points"), ("1.2.3", "two decimal points"),
    (".", "no digits"), ("5.", "no digits after it"),
    ("1+", "ends too early"), ("(1+2", "Missing"), ("1)", "Unexpected"),
    ("+", "Unexpected"), ("12=3", "only appear at the end"), ("1/0", "Division by zero"),
    ("1234567890123", "Number too large"), ("1.1234567", "Too many decimal places"),
])
def test_refusals(expr, msg):
    with pytest.raises(ExprError) as e:
        evaluate(list(expr))
    assert msg in str(e.value)


def test_length_limit():
    with pytest.raises(ExprError, match="too long"):
        evaluate(list("1+" * 40 + "1"))


def test_tokenize_groups_numbers():
    assert tokenize(list("12+3.5")) == ["12", "+", "3.5"]


def test_never_calls_eval_or_exec():
    """The whole package must never reach for eval/exec/compile.

    Checked on the parsed syntax tree rather than by searching the text, so a
    docstring that merely mentions eval() does not trip it and a real call
    cannot hide behind formatting.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "mathsolver"
    banned = {"eval", "exec", "compile", "__import__"}
    offenders = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id in banned:
                offenders.append(f"{path.name}:{node.lineno} {node.func.id}()")
    assert offenders == [], offenders
