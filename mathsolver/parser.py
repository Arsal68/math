"""Safe arithmetic evaluator. No eval(): a small recursive-descent parser.

Unchanged in spirit from the original -- exact arithmetic with Fraction,
precedence, brackets, unary minus, implicit multiplication -- with decimal
point support added (P0-5) and the same clear error messages.
"""
from decimal import Decimal, localcontext
from fractions import Fraction

from .config import MAX_SYMBOLS

MAX_DIGITS = 9          # per number, as before
MAX_DECIMALS = 6        # digits after the point


class ExprError(ValueError):
    """Raised for anything that is not a well-formed, computable expression."""


def tokenize(symbols):
    """['1','.','5','+','2'] -> ['1.5', '+', '2'].

    Digits and at most one '.' glue into a single number token. Raises ExprError
    for malformed numbers so a wrong reading can never be silently computed.
    """
    out, num = [], ""
    for s in symbols:
        if s.isdigit() or s == ".":
            if s == "." and "." in num:
                raise ExprError("A number has two decimal points")
            num += s
        else:
            if num:
                out.append(_check_number(num))
                num = ""
            out.append(s)
    if num:
        out.append(_check_number(num))
    return out


def _check_number(num):
    if num == ".":
        raise ExprError("A decimal point with no digits")
    whole, dot, frac = num.partition(".")
    if dot and not frac:
        raise ExprError("A decimal point with no digits after it")
    if len(whole) > MAX_DIGITS:
        raise ExprError("Number too large")
    if len(frac) > MAX_DECIMALS:
        raise ExprError("Too many decimal places")
    return num


def _number(tok):
    """Exact value of a decimal literal: '1.5' -> Fraction(3, 2)."""
    whole, dot, frac = tok.partition(".")
    v = Fraction(int(whole or 0))
    if dot and frac:
        v += Fraction(int(frac), 10 ** len(frac))
    return v


def evaluate(symbols):
    """symbols: list like ['1','2','+','(','3','*','4',')','=']. Returns a Fraction."""
    symbols = list(symbols)
    if symbols and symbols[-1] == "=":
        symbols = symbols[:-1]
    if not symbols:
        raise ExprError("Empty expression")
    if "=" in symbols:
        raise ExprError("'=' can only appear at the end")
    if len(symbols) > MAX_SYMBOLS:
        raise ExprError("Expression too long")
    t, pos = tokenize(symbols), [0]

    def peek():
        return t[pos[0]] if pos[0] < len(t) else None

    def take():
        pos[0] += 1
        return t[pos[0] - 1]

    def starts_operand(tok):
        return tok is not None and (tok == "(" or tok[0].isdigit() or tok[0] == ".")

    def expr():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    def term():
        v = unary()
        while peek() in ("*", "/") or starts_operand(peek()):  # also implicit: 2(3+4)
            if peek() in ("*", "/"):
                if take() == "*":
                    v = v * unary()
                else:
                    d = unary()
                    if d == 0:
                        raise ExprError("Division by zero")
                    v = v / d
            else:
                v = v * unary()
        return v

    def unary():
        if peek() == "-":
            take()
            return -unary()
        return primary()

    def primary():
        tok = peek()
        if tok is None:
            raise ExprError("Expression ends too early")
        if tok[0].isdigit() or tok[0] == ".":
            take()
            return _number(tok)
        if tok == "(":
            take()
            v = expr()
            if peek() != ")":
                raise ExprError("Missing ')'")
            take()
            return v
        raise ExprError(f"Unexpected '{tok}'")

    v = expr()
    if peek() is not None:
        raise ExprError(f"Unexpected '{peek()}'")
    if abs(v.numerator) > 10 ** 18 or v.denominator > 10 ** 18:
        raise ExprError("Result too large")
    return v


def fmt(v):
    """Fraction -> display string. Exact when the decimal terminates."""
    if v.denominator == 1:
        return str(v.numerator)
    rest = v.denominator
    for p in (2, 5):
        while rest % p == 0:
            rest //= p
    if rest == 1:                       # terminating decimal: print it exactly
        with localcontext() as ctx:
            ctx.prec = 40
            return str(Decimal(v.numerator) / Decimal(v.denominator))
    return f"{float(v):.6f}".rstrip("0").rstrip(".")
