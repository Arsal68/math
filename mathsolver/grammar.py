"""Incremental grammar check used to prune beam search (P0-4).

`evaluate()` in parser.py is the final authority on whether a reading is valid.
But beam search needs to know, after every symbol, whether a partial reading can
still grow into a valid expression. Re-parsing each prefix would be quadratic and
would reject legal prefixes like "12+(" , so this module tracks the few facts
that matter in O(1) per symbol.
"""
from dataclasses import dataclass

START, DIGIT, DOT, OPEN, CLOSE, BINOP, EQ = range(7)
BINOPS = ("+", "-", "*", "/")


@dataclass(frozen=True)
class GrammarState:
    """What a partial expression looks like so far."""
    depth: int = 0          # unclosed '('
    last: int = START       # kind of the previous symbol
    has_dot: bool = False   # current number already contains '.'

    @property
    def operand_done(self) -> bool:
        """True when the symbols so far end in a finished value."""
        return self.last in (DIGIT, CLOSE)

    @property
    def complete(self) -> bool:
        """True when the symbols so far form a whole expression."""
        if self.last == EQ:
            return True
        return self.depth == 0 and self.operand_done

    def step(self, sym: str):
        """Return the state after `sym`, or None if `sym` cannot legally follow."""
        if self.last == EQ:
            return None                                  # nothing may follow '='
        if sym.isdigit():
            if self.last in (START, OPEN, BINOP, DOT, DIGIT, CLOSE):
                return GrammarState(self.depth, DIGIT, self.has_dot and self.last in (DIGIT, DOT))
            return None
        if sym == ".":
            if self.last in (START, OPEN, BINOP, CLOSE):
                return GrammarState(self.depth, DOT, True)
            if self.last == DIGIT and not self.has_dot:
                return GrammarState(self.depth, DOT, True)
            return None                                  # ".." or a second point
        if sym == "-":                                   # binary or unary, both fine
            if self.last == DOT:
                return None
            return GrammarState(self.depth, BINOP, False)
        if sym in BINOPS:                                # + * / need a value on the left
            return GrammarState(self.depth, BINOP, False) if self.operand_done else None
        if sym == "(":
            if self.last == DOT:
                return None                              # '.(' is never a number
            return GrammarState(self.depth + 1, OPEN, False)
        if sym == ")":
            if self.depth > 0 and self.operand_done:
                return GrammarState(self.depth - 1, CLOSE, False)
            return None
        if sym == "=":
            if self.depth == 0 and self.operand_done:
                return GrammarState(0, EQ, False)
            return None
        return None                                      # unknown symbol, e.g. REJECT


def feasible(symbols):
    """Can this sequence still become a valid expression?"""
    st = GrammarState()
    for s in symbols:
        st = st.step(s)
        if st is None:
            return False
    return True


def is_complete(symbols):
    """Is this sequence already a whole expression (grammatically)?"""
    st = GrammarState()
    for s in symbols:
        st = st.step(s)
        if st is None:
            return False
    return st.complete
