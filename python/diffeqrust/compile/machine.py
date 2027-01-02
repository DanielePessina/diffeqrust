"""Machine code for loops and for formulas, by LLVM through llvmlite (https://llvmlite.readthedocs.io).

The compiled function is `void f(double *out, const double *x, void *data)`. `data` points to its tables: which numbers the loops read and
write, and the constants. It asks for memory when it is called and gives it back, so many threads can run it at once.
"""
import ctypes
from copy import copy
from functools import partial

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np
import symengine as se

from . import arithmetic, neighbours

F64, I64, I32, I8 = ir.DoubleType(), ir.IntType(64), ir.IntType(32), ir.IntType(8)
FAST = ("contract",)              # `a * b + c` may be one instruction.
SUMS = ("contract", "reassoc")    # The terms of a sum may be added in any order, so several at once.
ON_STACK = 512                    # So many stored values go on the stack. To ask for memory takes about 50 ns.
LONG = 16                         # A sum of more terms than this is written after all others.
AT_ONCE = 4                       # So many sums take turns in a loop with more terms than that. With LLVM's usual 2, an M1 waits for each addition.
FEW = 64                          # LLVM writes out all passes of a loop with fewer if it can. With a table of places, that only costs time.
FUNCTIONS = {name: f"llvm.{name}" for name in ("exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh")}


class Machine:
    """Code and tables, as they are saved. It holds no addresses: `Loaded` runs it."""

    def __init__(self, trace, loops, size, written=None, inline=False):
        """`written`: the class `Written`, if every pass is to be written out. `inline`: long loops get `exp` and others from arithmetic.py."""
        self.size = size
        stored, constants = _places(loops, "stored", len(trace.op)), _places(loops, "const", len(trace.op))
        self.doubles = trace.value[constants >= 0]
        writer = _Writer(size, int(stored.max(initial=-1)) + 1, inline and not written and arithmetic.fits())
        if written:
            self.ints, code = np.zeros(1, np.int32), written(loops, stored, constants, size)
            self.code = _compiled(writer.written(code.pieces, code.functions), level=0)
            return
        # What is only added to begins at zero. So does what no loop writes, such as an entry that is always zero.
        if any(loop.add and loop.base == "out" for loop in loops) or all(loop.base == "stored" for loop in loops):
            writer.clear("out", 0, size)
        added = np.ones(int(stored.max(initial=-1)) + 1, bool)
        for target in (target for loop in loops if loop.base == "stored" and not loop.add for target, _ in loop.statements):
            added[stored[target]] = False
        if len(rest := np.flatnonzero(added)):
            writer.clear("stored", int(rest[0]), int(rest[-1] - rest[0]) + 1)
        writer.numbers = [self.doubles]
        for loop in loops:
            place = {"stored": stored, "const": constants}
            columns = [column if array not in place else place[array][column] for array, column in loop.slots.columns.values()]
            targets = [stored[target] if loop.base == "stored" else target for target, _ in loop.statements]
            writer.loop(loop, targets, columns)
        self.ints, self.doubles = np.concatenate([np.zeros(1, np.int64), *writer.ints]).astype(np.int32), np.concatenate(writer.numbers)
        self.code = _compiled(writer.text())

    @classmethod
    def of_formulas(cls, inputs, formulas, level):
        """Code without loops or tables: a formula for each value. See `code` in formulas.py."""
        writer = _Writer(len(formulas), 0)
        return cls._of_text(writer.written([writer.values(inputs, enumerate(formulas), level)]), len(formulas), level)

    @classmethod
    def one_of(cls, inputs, several, level):
        """Code for several functions with few formulas. Each is given as these, by place, and the rest is a copy. `Loaded.part` is one of the functions."""
        writer = _Writer(None, 0)
        return cls._of_text(writer.one_of([writer.values(inputs, new.items(), level) for new in several]), None, level)

    @classmethod
    def _of_text(cls, text, size, level):
        self = cls.__new__(cls)
        self.size, self.doubles, self.ints, self.code = size, np.zeros(0), np.zeros(1, np.int32), _compiled(text, level)
        return self


def _places(loops, array, count):
    """The place of each value in this array, close together and in their order. -1: it is not in it."""
    used = np.zeros(count, bool)
    for loop in loops:
        for own, column in loop.slots.columns.values():
            if own == array:
                used[column] = True
        if loop.base == array:
            for target, _ in loop.statements:
                used[target] = True
    return np.where(used, np.cumsum(used) - 1, -1)


def _runs(columns):
    """Cuts the passes of a loop where its columns do not go on by the same steps. Returns these steps, and where each run starts."""
    if columns.shape[1] == 1:
        return np.zeros(len(columns), np.int64), np.zeros(1, np.int64)
    steps = np.diff(columns, axis=1)
    kinds, count = np.unique(steps[:, ::len(steps[0]) // 1000 + 1], axis=1, return_counts=True)
    usual = kinds[:, count.argmax()]
    return usual, np.append(0, np.flatnonzero((steps != usual[:, None]).any(axis=0)) + 1)


def _usual_offsets(offsets, lengths):
    """The offsets that most passes have, and which runs have them: in a grid, those away from its edges. Y. Tang et al., The Pochoir stencil compiler,
    SPAA 2011, 10.1145/1989493.1989508, also make one loop for the inside and another one for the edges."""
    some = slice(None, None, len(lengths) // 1000 + 1)
    kinds, which = np.unique(offsets[:, some], axis=1, return_inverse=True)
    usual = kinds[:, np.bincount(which.ravel(), lengths[some]).argmax()]
    return usual, (offsets == usual[:, None]).all(axis=0)


class _For:
    """`with _For(b, n) as i:` is `for i in range(n)`, for n > 0. `hint`: what LLVM should do with it, as a name and a number."""

    def __init__(self, b, n, hint=None):
        self.b, self.n, self.hint = b, n, hint

    def __enter__(self):
        b, before = self.b, self.b.block
        self.body, self.after = b.append_basic_block(), b.append_basic_block()
        b.branch(self.body)
        b.position_at_end(self.body)
        self.i = b.phi(I64)
        self.i.add_incoming(I64(0), before)
        return self.i

    def __exit__(self, *_):
        b = self.b
        next = b.add(self.i, I64(1), flags=("nsw",))
        self.i.add_incoming(next, b.block)
        again = b.cbranch(b.icmp_signed("<", next, self.n), self.body, self.after)
        if self.hint:
            hint = b.module.add_metadata([f"llvm.loop.{self.hint[0]}", I32(self.hint[1])])
            own = b.module.add_metadata([hint, f"loop {len(b.module.metadata)}"])
            own.operands = (own, hint)  # LLVM knows the hints of a loop by this: the first one is the node itself.
            again.set_metadata("llvm.loop", own)
        b.position_at_end(self.after)


class _Builder(ir.IRBuilder):
    """`lanes`: in place of some functions of the system, those of arithmetic.py."""
    lanes = None


class _Writer:
    """Writes the function in LLVM's language."""

    def __init__(self, size, stored, inline=False):
        self.size, self.stored, self.ints, self._used = size, stored, [], 1
        self.module = ir.Module()
        numbers, ints = F64.as_pointer(), I32.as_pointer()
        self.function = ir.Function(self.module, ir.FunctionType(ir.VoidType(), [numbers, numbers, ints, numbers, numbers]), "loops")
        self.function.linkage = "internal"
        self.function.attributes.add("noinline")
        for a in self.function.args:
            a.add_attribute("noalias")  # The five arrays do not overlap.
        self.arrays = dict(zip(("out", "x", "ints", "const", "stored"), self.function.args))
        self.b = _Builder(self.function.append_basic_block())
        self._lanes, self._again = arithmetic.Lanes(self.function) if inline else None, ""

    def clear(self, base, first, count):
        """Sets a part of an array to zero."""
        memset = self.module.globals.get("memset") or ir.Function(self.module, ir.FunctionType(F64.as_pointer(), [F64.as_pointer(), I32, I64]), "memset")
        self.b.call(memset, [self.b.gep(self.arrays[base], [I64(first)]), I32(0), I64(8 * count)])

    def values(self, inputs, formulas, level):
        """The text for one formula after another, without a loop. `formulas`: pairs of a place and the formula for it."""
        places, formulas = zip(*formulas) if (formulas := list(formulas)) else ((), ())
        lines, known = _Lines(self.module, inputs), {}
        if level == 0:
            values = ((i, _write(lines, f, known)) for i, f in enumerate(formulas))
        else:  # At level 2, LLVM does equal steps together, which it finds if all shared parts come first.
            values = _when_needed(lines, formulas, known) if level == 1 else enumerate(_written_once(lines, formulas, known))
        for i, value in values:
            lines.store(value, "out", places[i])
        return "".join(lines.text)

    def loop(self, loop, targets, columns):
        """One loop, in the form that suits its columns."""
        b, count = self.b, len(targets[0])
        # What a loop writes is never what it reads. LLVM is told so with a name for what this one writes.
        domain = self.module.add_metadata([f"loop {self._used} {len(self.module.metadata)}"])
        self._written = self.module.add_metadata([self.module.add_metadata([f"written {len(self.module.metadata)}", domain])])
        all = np.array([*targets, *columns])
        steps, starts = _runs(all)
        found = neighbours.blocks(all, steps, starts) if loop.add and len(targets) == 1 and neighbours.suits(se.sympify(loop.statements[0][1])) else None
        if found:
            self._neighbours(loop, all[:, starts], steps, *found[:3])
            all = all[:, found[3]]
            count = all.shape[1]
            if not count:
                return
            steps, starts = _runs(all)
        b.lanes = self._lanes if count >= arithmetic.LONG * len(starts) and abs(steps).max() <= arithmetic.NEAR else None
        lengths = np.diff(starts, append=count)
        offsets, inside = _usual_offsets(all[:, starts] - steps[:, None] * starts, lengths)
        # Most places are `offset + step * i`, with the same offsets: no table for them.
        if len(starts) == 1 or 2 * lengths[inside].sum() >= max(count, 8 * inside.sum()):
            self._inner(loop, offsets, steps, starts[inside], lengths[inside])
            rest = np.repeat(~inside, lengths)
            if rest.any():
                self.loop(loop, *np.split(all[:, rest], [len(targets)]))
        elif count >= 4 * len(starts):  # The same in each run, with a table of where the runs start.
            lengths, tables = self._table(lengths), {}
            firsts = [self._shared(c[starts], tables) for c in all]
            with _For(b, I64(len(starts))) as r:
                begin = [first(r) for first in firsts]
                with _For(b, self._int(lengths, r)) as i:
                    self._pass(loop, [self._line(first, step, i) for first, step in zip(begin, steps)])
        elif loop.add and len(targets) == 1:
            self._sums(loop, all[:, np.argsort(all[0], kind="stable")])
        else:
            places = self._places(loop, all)
            with _For(b, I64(count), ("unroll.count", 1) if count < FEW else None) as i:
                self._pass(loop, [place(i) for place in places])

    def _inner(self, loop, offsets, steps, starts, lengths):
        """Runs that differ only in the number of their first pass. LLVM sees how far apart the places of a pass are, and can read neighbours together."""
        b, one = self.b, len(starts) == 1
        tables = None if one else (self._table(starts), self._table(lengths))
        with _For(b, I64(len(starts))) as r:
            start, length = (I64(int(starts[0])), I64(int(lengths[0]))) if one else (self._int(table, r) for table in tables)
            with _For(b, length) as i:
                k = b.add(start, i)
                self._pass(loop, [self._line(I64(int(offset)), step, k) for offset, step in zip(offsets, steps)])

    def _neighbours(self, loop, begin, steps, blocks, lengths, moves):
        """Blocks of sums that are added up together, see neighbours.py. `begin`: what the first pass of each sum reads."""
        b, many = self.b, neighbours.Together(self.b)
        lengths, firsts = self._table(lengths), [self._table(row[blocks]) for row in begin]
        with _For(b, I64(len(blocks))) as r:
            target, *first = [self._int(row, r) for row in firsts]
            length, before = self._int(lengths, r), b.block
            with _For(b, length) as i:
                sums = b.phi(neighbours.VECTOR)
                places = [self._line(row, step, i) for row, step in zip(first, steps[1:])]
                new, = self._formulas(loop, places, many, moves[1:])
                total = many.fadd(sums, new, flags=SUMS)
                sums.add_incoming(many.all(F64(0)), before)
                sums.add_incoming(total, b.block)
            to = b.gep(self.arrays[loop.base], [target])
            many.store(many.fadd(many.load(to), total, flags=SUMS), to)

    def _sums(self, loop, all):
        """All that goes to one target is added up before it is written."""
        b, starts = self.b, np.append(0, np.flatnonzero(np.diff(all[0])) + 1)
        begin, lengths, targets = self._table(starts), self._table(np.diff(starts, append=all.shape[1])), self._table(all[0][starts])
        places = self._places(loop, all[1:])
        with _For(b, I64(len(starts))) as r:
            first, length, before = self._int(begin, r), self._int(lengths, r), b.block
            with _For(b, length, ("interleave.count", AT_ONCE) if all.shape[1] >= LONG * len(starts) else None) as i:
                sum = b.phi(F64)
                k = b.add(first, i)
                new, = self._formulas(loop, [place(k) for place in places])
                total = b.fadd(sum, new, flags=SUMS)
                sum.add_incoming(F64(0), before)
                sum.add_incoming(total, b.block)
            self._write(loop, self._int(targets, r), total)

    def _table(self, values):
        """Keeps whole numbers in the table. Returns where they start."""
        self.ints.append(values)
        self._used += len(values)
        return self._used - len(values)

    def _int(self, first, i, more=0):
        b = self.b
        return b.add(b.sext(b.load(b.gep(self.arrays["ints"], [b.add(I64(first), i)])), I64), I64(more))

    def _places(self, loop, columns):
        """For each column a function that gives the place in each pass: from a table, or without one if the places go up by equal steps. Constants that do
        not are kept once more, in the order in which this loop reads them. Columns of targets may come before those of the symbols."""
        arrays, found, tables = [array for array, _ in loop.slots.columns.values()], [], {}
        for array, places in zip([loop.base] * (len(columns) - len(arrays)) + arrays, columns):
            (step,), starts = _runs(places[None])
            first = int(places[0])
            if len(starts) > 1 and array == "const":
                first, step, starts = sum(map(len, self.numbers)), 1, [0]
                self.numbers.append(self.numbers[0][places])
            found.append(partial(self._line, I64(first), step) if len(starts) == 1 else self._shared(places, tables))
        return found

    def _shared(self, places, tables):
        """A function that reads the place in each pass from a table. One that is always as far from another one, such as the next state of the same cell,
        shares its table in `tables`, and one that stays the same needs none."""
        first, apart = int(places[0]), places - places[0]
        if not apart.any():
            return lambda i: I64(first)
        key = apart.tobytes()
        if key not in tables:
            tables[key] = first, self._table(places)
        other, table = tables[key]
        return partial(self._int, table, more=first - other)

    def _line(self, first, step, i):
        return self.b.add(first, self.b.mul(i, I64(int(step)))) if step else first

    def _pass(self, loop, places):
        """One pass of a loop: `places` has where it writes, and then where its symbols are."""
        count = len(loop.statements)
        for value, place in zip(self._formulas(loop, places[count:]), places):
            self._write(loop, place, value)

    def _formulas(self, loop, places, many=None, moves=None):
        """The values of the formulas. `many`: for 32 sums at once, where the places with a 1 in `moves` are one further for each sum."""
        b, known = many or self.b, {}
        formulas = [se.sympify(f) for _, f in loop.statements]
        read = set().union(*(f.free_symbols for f in formulas), *(names.values() for _, _, names in loop.own))
        for k, ((s, (array, _)), place) in enumerate(zip(loop.slots.columns.items(), places)):
            if s in read:
                known[s] = (many if many and moves[k] else self.b).load(self.b.gep(self.arrays[array], [place]))
                known[s].set_metadata("noalias", self._written)
        for s, f, names in loop.own:
            known[s], = _written_once(b, [se.sympify(f)], {inner: known[outer] for inner, outer in names.items()})
        return _written_once(b, formulas, known)

    def _write(self, loop, place, value):
        b, to = self.b, self.b.gep(self.arrays[loop.base], [place])
        if loop.add:
            old = b.load(to)
            old.set_metadata("alias.scope", self._written)
            value = b.fadd(old, value, flags=SUMS)
        b.store(value, to).set_metadata("alias.scope", self._written)

    def text(self):
        """The text of the module."""
        text = str(self.finish())
        return "\n".join([line for line in text.splitlines() if not line.startswith('declare void @"again"')] + [self._again]) if self._again else text

    def written(self, pieces, functions=()):
        """The text of the module with these pieces of text, called one after another. `functions`: lines that declare what they call."""
        for k in range(len(pieces)):
            self._call_piece(k)
        return self._with(pieces, functions)

    def one_of(self, pieces):
        """The same, but a call copies numbers and then runs only one piece. The table says which one, how many numbers, and where they are in the inputs, or
        -1 if they are the constants."""
        b, numbers = self.b, F64.as_pointer()
        which, count, first = (b.load(b.gep(self.arrays["ints"], [I64(i)])) for i in range(3))
        copied = b.select(b.icmp_signed("<", first, I32(0)), self.arrays["const"], b.gep(self.arrays["x"], [b.sext(first, I64)]))
        memcpy = ir.Function(self.module, ir.FunctionType(numbers, [numbers, numbers, I64]), "memcpy")
        b.call(memcpy, [self.arrays["out"], copied, b.mul(b.sext(count, I64), I64(8))])
        end = b.append_basic_block()
        switch = b.switch(which, end)
        for k in range(len(pieces)):
            b.position_at_end(b.append_basic_block())
            switch.add_case(I32(k), b.block)
            self._call_piece(k)
            b.branch(end)
        b.position_at_end(end)
        return self._with(pieces)

    def _call_piece(self, k):
        self.b.call(ir.Function(self.module, ir.FunctionType(ir.VoidType(), [a.type for a in self.function.args]), f"piece{k}"), self.function.args)

    def _with(self, pieces, functions=()):
        text = "\n".join(line for line in str(self.finish()).splitlines() if not line.startswith('declare void @"piece'))
        arguments = "double* %out, double* %x, i32* %ints, double* %const, double* %stored"
        return "\n".join([text, *sorted(functions), *(f"define internal void @piece{k}({arguments}) {{\n{piece}ret void\n}}" for k, piece in enumerate(pieces))])

    def finish(self):
        """Adds `f`, which finds the tables and memory for the stored values, and `many`, which calls `f` for each row of a matrix."""
        if self._lanes:
            self._again = self._lanes.finish(self.b)
        self.b.ret_void()
        pointer, nothing = I8.as_pointer(), ir.VoidType()
        numbers = F64.as_pointer()
        f = ir.Function(self.module, ir.FunctionType(nothing, [numbers, numbers, pointer]), "f")
        b = ir.IRBuilder(f.append_basic_block())
        out, x, data = f.args
        tables = b.bitcast(data, pointer.as_pointer())
        ints, doubles = b.load(tables), b.load(b.gep(tables, [I64(1)]))
        few = self.stored <= ON_STACK
        malloc = ir.Function(self.module, ir.FunctionType(pointer, [I64]), "malloc")
        free = ir.Function(self.module, ir.FunctionType(nothing, [pointer]), "free")
        malloc.return_value.add_attribute("noalias")
        stored = b.bitcast(b.alloca(F64, max(self.stored, 1)), pointer) if few else b.call(malloc, [I64(8 * self.stored)])
        b.call(self.function, [out, x, b.bitcast(ints, I32.as_pointer()), b.bitcast(doubles, numbers), b.bitcast(stored, numbers)])
        if not few:
            b.call(free, [stored])
        b.ret_void()

        many = ir.Function(self.module, ir.FunctionType(nothing, [numbers, numbers, pointer, I64, I64]), "many")
        b = ir.IRBuilder(many.append_basic_block())
        out, x, data, rows, width = many.args
        if self.size is None:  # It is in the table, see `one_of`.
            ints = b.load(b.bitcast(data, I32.as_pointer().as_pointer()))
            size = b.sext(b.load(b.gep(ints, [I64(1)])), I64)
        else:
            size = I64(self.size)
        with _For(b, rows) as i:
            b.call(f, [b.gep(out, [b.mul(i, size)]), b.gep(x, [b.mul(i, width)]), data])
        b.ret_void()
        return self.module


class _Lines:
    """Straight code as text, with the methods of `ir.IRBuilder` that `_write` needs. An object for each instruction would take several times as long."""

    def __init__(self, module, inputs):
        self.module, self.text, self._places = module, [], {s: i for i, s in enumerate(inputs)}

    def _new(self, text):
        self.text.append(f"%v{len(self.text)} = {text}\n")
        return f"%v{len(self.text) - 1}"

    def load(self, base, place):
        return self._new(f"load double, double* {self._new(f'getelementptr double, double* %{base}, i64 {place}')}")

    def read(self, symbol):
        """An input of the function."""
        return self.load("x", self._places[symbol])

    def store(self, value, base, place):
        pointer = self._new(f"getelementptr double, double* %{base}, i64 {place}")
        self.text.append(f"store double {_name(value)}, double* {pointer}\n")

    def _of_two(step, kind):
        return lambda self, a, b, flags=(): self._new(f"{step} {' '.join(flags)} {kind} {_name(a)}, {_name(b)}")

    fadd, fmul, fdiv, and_, or_ = _of_two("fadd", "double"), _of_two("fmul", "double"), _of_two("fdiv", "double"), _of_two("and", "i1"), _of_two("or", "i1")

    def not_(self, a):
        return self._new(f"xor i1 {_name(a)}, true")

    def fcmp_ordered(self, sign, a, b):
        return self._new(f"fcmp {'olt' if sign == '<' else 'ole'} double {_name(a)}, {_name(b)}")

    def select(self, condition, a, b):
        return self._new(f"select i1 {_name(condition)}, double {_name(a)}, double {_name(b)}")

    def call(self, function, args):
        return self._new(f"call double {function.get_reference()}({', '.join(f'double {_name(a)}' for a in args)})")


def _name(value):
    """A value of `_Lines` is its name already, and a constant of llvmlite has one."""
    return value if isinstance(value, str) else value.get_reference()


def _written_once(b, formulas, known):
    """The formulas, with what they share worked out only once. `_write` finds equal parts, and SymEngine also those of longer sums and products."""
    shared, formulas = se.cse(formulas)
    for s, f in shared:
        known[s] = _write(b, f, known)
    return [_write(b, f, known) for f in formulas]


def _when_needed(b, formulas, known):
    """The same, but each shared part is written just before the first formula that needs it. Gives pairs: the number of a formula, and its value.

    Values that wait for a long time fill the registers, and LLVM then takes up to three times as long to order the steps. Long sums come last for
    the same reason: they need most of the others."""
    shared, formulas = se.cse(formulas)
    order = sorted(range(len(formulas)), key=lambda i: len(formulas[i].args) > LONG)
    for i, parts in zip(order, _needed_first(shared, [formulas[i] for i in order])):
        for s, f in parts:
            known[s] = _write(b, f, known)
        yield i, _write(b, formulas[i], known)


def _needed_first(shared, formulas):
    """For each formula, the shared parts that no formula before it needs. A part may need those that come before it in `shared`."""
    first = {}
    for i, f in enumerate(formulas):
        for s in f.free_symbols:
            first.setdefault(s, i)
    for s, f in reversed(shared):
        for part in f.free_symbols:
            first[part] = min(first[s], first.get(part, first[s]))
    parts = [[] for _ in formulas]
    for s, f in shared:
        parts[first[s]].append((s, f))
    return parts


def _write(b, f, known):
    """A formula of SymEngine in LLVM's language. `known` has the values that are there already, and gets those of all its parts, so that none is written twice."""
    if f in known:
        return known[f]
    of = partial(_write, b, known=known)  # Not a function of our own: Python limits how deep they nest, and so how deep a formula may.
    kind, args = type(f).__name__, f.args
    if f.is_Symbol is True:
        out = b.read(f)
    elif not args:
        out = ir.IntType(1)(kind == "BooleanTrue") if kind.startswith("Boolean") else F64(float(f))
    elif f.is_Add:
        out = of(args[0])
        for g in args[1:]:
            out = b.fadd(out, of(g), flags=FAST)
    elif f.is_Mul:
        out = _product(b, args, of)
    elif f.is_Pow:
        out = _power(b, *args, of)
    elif kind == "Piecewise":
        *pairs, last, _ = args
        out = of(last)
        for value, condition in reversed(list(zip(pairs[::2], pairs[1::2]))):
            out = b.select(of(condition), of(value), out)
    elif kind in ("StrictLessThan", "LessThan"):
        out = b.fcmp_ordered("<" if kind == "StrictLessThan" else "<=", of(args[0]), of(args[1]))
    elif kind == "Equality" and any(type(g).__name__ == "BooleanTrue" for g in args):  # How `cse` writes a condition that it has named.
        out = of(next(g for g in args if type(g).__name__ != "BooleanTrue"))
    elif kind in ("And", "Or"):
        out = of(args[0])
        for g in args[1:]:
            out = (b.and_ if kind == "And" else b.or_)(out, of(g))
    elif kind == "Not":
        out = b.not_(of(args[0]))
    else:
        out = _call(b, FUNCTIONS[kind.lower()], of(args[0]))
    known[f] = out
    return out


def _call(b, name, *args):
    if getattr(b, "lanes", None) and name in arithmetic.OWN:
        return b.lanes.call(b, name, *args)
    function = b.module.globals.get(f"{name}.f64") or ir.Function(b.module, ir.FunctionType(F64, [F64] * len(args)), f"{name}.f64")
    return b.call(function, args)


def _product(b, factors, of):
    """Factors with a negative power are divided by."""
    under = [g for g in factors if g.is_Pow and g.args[1].is_Number and float(g.args[1]) < 0]
    out = None
    for g in factors:
        if g not in under:
            out = of(g) if out is None else b.fmul(out, of(g), flags=FAST)
    for g in under:
        out = b.fdiv(F64(1) if out is None else out, of(g.args[0] ** -g.args[1]), flags=FAST)
    return out


def _power(b, base, exponent, of):
    """Small whole and half exponents become products and a root."""
    if base == se.E:
        return _call(b, "llvm.exp", of(exponent))
    e = float(exponent) if exponent.is_Number else None
    if e is None or 2 * abs(e) > 16 or 2 * e != int(2 * e):
        return _call(b, "llvm.pow", of(base), of(exponent))
    if e < 0:
        return b.fdiv(F64(1), of(base ** -exponent), flags=FAST)
    x = of(base)
    out = _call(b, "llvm.sqrt", x) if e != int(e) else None
    for _ in range(int(e)):
        out = x if out is None else b.fmul(out, x, flags=FAST)
    return out


def _machine(level=2):
    """This processor. With the "large" code model, calls of `exp` and `malloc` reach any address: the usual one ends at 128 MB on ARM."""
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    return llvm.Target.from_default_triple().create_target_machine(cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(), opt=level, reloc="pic", codemodel="large")


def _compiled(text, level=2):
    """The object code of a module, for this processor. LLVM only translates it at level 0, which is fast, chooses instructions and registers
    with care at level 1, and first rewrites it at level 2, which loops need."""
    machine = _machine(level)
    parsed = llvm.parse_assembly(text)
    parsed.triple, parsed.data_layout = llvm.get_default_triple(), str(machine.target_data)
    if level < 2:
        return machine.emit_object(parsed)
    choices = llvm.create_pipeline_tuning_options(speed_level=2)
    choices.loop_vectorization = choices.slp_vectorization = True
    passes = llvm.create_pass_builder(machine, choices)
    passes.getModulePassManager().run(parsed, passes)
    return machine.emit_object(parsed)


class Loaded:
    """A `Machine` that can be called, and has the `address` of its function and of its `data`. `pattern`: of the matrix that it gives, if its maker wants
    that kept. `saved`: what its file holds, from which it is made. `bytes`: the memory for all this, about."""

    def __init__(self, machine, pattern=None):
        self.pattern = pattern
        self.size = machine.size
        self.bytes = 100_000 + len(machine.code) + machine.ints.nbytes + machine.doubles.nbytes  # LLVM takes the first.
        self.bytes += sum(part.nbytes for part in pattern or ())
        self.saved, self._engine = (machine, pattern), llvm.create_mcjit_compiler(llvm.parse_assembly(""), _machine())
        engine = self._engine
        engine.add_object_file(llvm.ObjectFileRef.from_data(machine.code))
        engine.finalize_object()
        self.address = engine.get_function_address("f")
        self._with_tables(machine.ints, machine.doubles)
        self._many = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(engine.get_function_address("many"))

    def _with_tables(self, ints, doubles):
        self._tables = (ctypes.c_void_p * 2)(ints.ctypes.data, doubles.ctypes.data), ints, doubles  # These have to live as long as their addresses.
        self.data = ctypes.addressof(self._tables[0])

    def part(self, k, size, first=-1, numbers=()):
        """One function of `Machine.one_of`: the same code with another table. It copies `size` inputs from `first` on, or these `numbers`."""
        one = copy(self)
        one.size = size
        one._with_tables(np.array([k, size, first], np.int32), np.array(numbers, float))
        return one

    def __call__(self, x):
        """`x` is one input, or a matrix with one in each row."""
        x = np.ascontiguousarray(x, np.float64)
        rows = x if x.ndim == 2 else x[None]
        out = np.empty((len(rows), max(self.size, 1)))
        if self.size and len(rows):
            self._many(out.ctypes.data, rows.ctypes.data, self.data, *rows.shape)
        out = out[:, :self.size]
        return out if x.ndim == 2 else out[0]
