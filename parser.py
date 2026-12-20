"""Safe arithmetic evaluator for recognised symbols. No eval(): a small recursive-descent parser."""
from fractions import Fraction


class ExprError(ValueError):
    pass


def _tokens(symbols):
    out, num = [], ""
    for s in symbols:
        if s.isdigit():
            num += s
        else:
            if num:
                out.append(num)
                num = ""
            out.append(s)
    if num:
        out.append(num)
    return out


def evaluate(symbols):
    """symbols: list like ['1','2','+','(','3','*','4',')','=']. Returns a Fraction."""
    symbols = list(symbols)
    if symbols and symbols[-1] == "=":
        symbols = symbols[:-1]
    if not symbols:
        raise ExprError("Empty expression")
    if "=" in symbols:
        raise ExprError("'=' can only appear at the end")
    if len(symbols) > 40:
        raise ExprError("Expression too long")
    t, pos = _tokens(symbols), [0]

    def peek():
        return t[pos[0]] if pos[0] < len(t) else None

    def take():
        pos[0] += 1
        return t[pos[0] - 1]

    def expr():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    def starts_operand(tok):
        return tok is not None and (tok == "(" or tok[0].isdigit())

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
        if tok[0].isdigit():
            take()
            if len(tok) > 9:
                raise ExprError("Number too large")
            return Fraction(int(tok))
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
    return v


def fmt(v):
    if v.denominator == 1:
        return str(v.numerator)
    return f"{float(v):.4f}".rstrip("0").rstrip(".")
