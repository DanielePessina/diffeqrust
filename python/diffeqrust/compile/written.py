"""Machine code for loops, with every pass written out. For models such as networks, where each pass reads its numbers from other places.

A loop has to look up in a table where its next number is, and cannot know how long the next sum is. Written out, both are part of the code.
LLVM takes seconds to improve code of this length. So we write good code ourselves, and LLVM only translates it, at its level 0.
"""
import re

import llvmlite.ir as ir
import numpy as np
import symengine as se

from . import machine as M

PIECE = 300     # The code is cut into functions of about so many instructions. A number that was read is read again in the next one.
CHAIN = 4       # So many terms are added one after another. Longer sums are halved, as the processor can add up both halves at once.
MOST = 60_000   # Terms of all sums together. That takes about half a second to prepare, and what is longer keeps its loops.


def irregular(loops):
    """Whether most passes only look numbers up: they read or write at places that follow no rule, and do little with what they find there. Written out,
    the places are free, but all arithmetic is there once more for each pass."""
    return 2 * sum(len(loop) for loop in loops if _looks_up(loop)) > sum(map(len, loops))


def _looks_up(loop):
    """Whether a pass takes more places from a table than it has operations."""
    places = _places(loop)
    if not 1 < len(loop) < 4 * len(M._runs(places)[1]):
        return False
    return (np.diff(places, 2) != 0).any(axis=1).sum() > len(_operations([se.sympify(f) for _, f in loop.statements]))


def _operations(formulas):
    """The different operations in some formulas."""
    found, rest = set(), list(formulas)
    while rest:
        f = rest.pop()
        if f.args and f not in found:
            found.add(f)
            rest += f.args
    return found


def short(loops):
    """Whether the code is ready soon."""
    return sum(len(loop) * len(loop.statements) for loop in loops) <= MOST


def _places(loop):
    return np.array([*(target for target, _ in loop.statements), *(column for _, column in loop.slots.columns.values())])


class _Formula:
    """One formula of a loop as text, with gaps for the numbers it reads. `minus`: the text is for the formula times -1."""

    def __init__(self, f, slots, number):
        self.number, self.minus = number, f.is_Mul and f.args[0].is_Number and float(f.args[0]) < 0
        f = -f if self.minus else f
        symbols = sorted(f.free_symbols, key=str)
        self.reads = [slots.columns[s] for s in symbols]  # For each number, its array and the places in it.
        function = ir.Function(ir.Module(), ir.FunctionType(M.F64, [M.F64] * len(symbols)), "f")
        b = ir.IRBuilder(function.append_basic_block())
        shared, (f,) = se.cse([f])
        known = dict(zip(symbols, function.args))
        for s, part in shared:
            known[s] = M._write(b, part, known)
        result = M._write(b, f, known)
        # A name in LLVM's text is `%"u0"`. Gap 0 is for a number that makes the names of this pass different from all others.
        gaps = {a.get_reference(): f"{{{i + 1}}}" for i, a in enumerate(function.args)}
        name = lambda found: gaps.get(found[0]) or f"%r{{0}}_{found[1].strip('.')}"
        fill = lambda text: re.sub(r'%"([^"]+)"', name, text)
        self.length = len(b.block.instructions)
        self.text, self.result = "".join(fill(str(step).strip()) + "\n" for step in b.block.instructions), fill(result.get_reference())
        self.is_copy = f.is_Symbol is True and not self.minus
        self.functions = {line for line in str(function.module).splitlines() if line.startswith("declare")}


class Written:
    """The code as text: `pieces` are functions that have to run one after another, and `functions` what they call."""

    def __init__(self, loops, stored, constants, size):
        self.place = {"stored": stored, "const": constants}
        self.pieces, self.functions = [], set()
        self._lines, self._known, self._count = [], {}, 0
        targets = self._targets(loops)
        for value, places in _where_written(targets).items():
            result = self._sum(targets[value])
            for place in places:
                self._store(result, *place)
            self._known["read", *value] = result
            if self._count > PIECE:
                self._end()
        for place in range(size):
            if ("out", place) not in targets:
                self._store("0.0", "out", place)
        self._end()

    def _targets(self, loops):
        """What is added up at each place, (array, place): its terms, each a formula and the places that it reads. In the order of the loops."""
        targets, number = {}, 0
        for loop in loops:
            for target, f in loop.statements:
                number += 1
                formula = _Formula(se.sympify(f), loop.slots, number)
                self.functions |= formula.functions
                arrays = [array for array, _ in formula.reads]
                columns = [self.place[array][column].tolist() if array in self.place else column.tolist() for array, column in formula.reads]
                passes = zip(*([(array, place) for place in column] for array, column in zip(arrays, columns))) if columns else [()] * len(loop)
                places = self.place[loop.base][target] if loop.base in self.place else target
                for place, reads in zip(places.tolist(), passes):
                    targets.setdefault((loop.base, place), []).append((formula, reads))
        return targets

    def _new(self, text):
        self._count += 1
        self._lines.append(f"%v{self._count} = {text}\n")
        return f"%v{self._count}"

    def _pointer(self, base, place):
        return self._new(f"getelementptr double, double* %{base}, i64 {place}")

    def _store(self, value, base, place):
        self._lines.append(f"store double {value}, double* {self._pointer(base, place)}\n")

    def _read(self, base, place):
        key = "read", base, place
        if key not in self._known:
            self._known[key] = self._new(f"load double, double* {self._pointer(base, place)}")
        return self._known[key]

    def _value(self, formula, reads):
        """One term, without its sign. The same term is worked out once in each piece."""
        key = formula.number, reads
        if key not in self._known:
            numbers = [self._read(*r) for r in reads]
            self._count += 1 + formula.length
            self._lines.append(formula.text.format(self._count, *numbers))
            self._known[key] = formula.result.format(self._count, *numbers)
        return self._known[key]

    def _sum(self, terms):
        """All terms added up. Those with a minus come last, so that they can be subtracted."""
        value, minus = self._part(sorted(terms, key=lambda term: term[0].minus))
        return self._new(f"fneg double {value}") if minus else value

    def _part(self, terms):
        """A part of a sum, and whether it is still to be multiplied by -1."""
        if len(terms) == 1:
            return self._value(*terms[0]), terms[0][0].minus
        cut = len(terms) // 2 if len(terms) > CHAIN else len(terms) - 1
        (a, a_minus), (b, b_minus) = self._part(terms[:cut]), self._part(terms[cut:])
        # As the terms are sorted, `a` can only have a minus if `b` has one.
        return self._new(f"{'fadd' if a_minus == b_minus else 'fsub'} contract double {a}, {b}"), a_minus  # `contract`: `a * b + c` may be one instruction.

    def _end(self):
        """Ends a piece."""
        if self._lines:
            self.pieces.append("".join(self._lines))
        self._lines, self._known, self._count = [], {}, 0


def _where_written(targets):
    """All places that each value is written to. A result that only repeats a stored value is written along with it, and what nobody reads is not stored."""
    writes, read = {target: [] for target in targets}, set()
    for target, terms in targets.items():
        formula, reads = terms[0]
        if target[0] == "out" and len(terms) == 1 and formula.is_copy and reads[0] in targets:
            writes[reads[0]].append(target)
        else:
            read.update(place for _, reads in terms for place in reads)
            if target[0] == "out":
                writes[target].append(target)
    for target in read.intersection(targets):
        writes[target].append(target)
    return {target: places for target, places in writes.items() if places}
