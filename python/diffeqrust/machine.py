"""Machine code for loops, by LLVM through llvmlite (https://llvmlite.readthedocs.io).

The compiled function is `void f(double *out, const double *x, void *data)`. `data` points to its tables: which numbers the loops read and
write, and the constants. It asks for memory when it is called and gives it back, so many threads can run it at once.
"""
import ctypes

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np
import symengine as se

from . import neighbours

F64, I64, I32, I8 = ir.DoubleType(), ir.IntType(64), ir.IntType(32), ir.IntType(8)
FAST = ("contract",)              # `a * b + c` may be one instruction.
SUMS = ("contract", "reassoc")    # The terms of a sum may be added in any order, so several at once.
FUNCTIONS = {name: f"llvm.{name}" for name in ("exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh")}


class Machine:
    """Code and tables, as they are saved. It holds no addresses: `Loaded` runs it."""

    def __init__(self, trace, loops, size, written=None):
        """`written`: the class `Written`, if every pass is to be written out."""
        self.size = size
        stored, constants = _places(loops, "stored", len(trace.op)), _places(loops, "const", len(trace.op))
        self.doubles = trace.value[constants >= 0]
        writer = _Writer(size, int(stored.max(initial=-1)) + 1)
        if written:
            self.ints = np.zeros(1, np.int32)
            self.code = _compiled(writer.written(written(loops, stored, constants, size)), level=0)
            return
        # What is only added to begins at zero. So does what no loop writes, such as an entry that is always zero.
        writer.clear({loop.base for loop in loops if loop.add} | ({"out"} if all(loop.base == "stored" for loop in loops) else set()))
        for loop in loops:
            place = {"stored": stored, "const": constants}
            columns = [column if array not in place else place[array][column] for array, column in loop.slots.columns.values()]
            targets = [stored[target] if loop.base == "stored" else target for target, _ in loop.statements]
            writer.loop(loop, targets, columns)
        self.ints = np.concatenate([np.zeros(1, np.int64), *writer.ints]).astype(np.int32)
        self.code = _compiled(str(writer.finish()))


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


class _For:
    """`with _For(b, n) as i:` is `for i in range(n)`, for n > 0."""

    def __init__(self, b, n):
        self.b, self.n = b, n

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
        b.cbranch(b.icmp_signed("<", next, self.n), self.body, self.after)
        b.position_at_end(self.after)


class _Writer:
    """Writes the function in LLVM's language."""

    def __init__(self, size, stored):
        self.size, self.stored, self.ints, self._used = size, stored, [], 1
        self.module = ir.Module()
        numbers, ints = F64.as_pointer(), I32.as_pointer()
        self.function = ir.Function(self.module, ir.FunctionType(ir.VoidType(), [numbers, numbers, ints, numbers, numbers]), "loops")
        self.function.linkage = "internal"
        self.function.attributes.add("noinline")
        for a in self.function.args:
            a.add_attribute("noalias")  # The five arrays do not overlap.
        self.arrays = dict(zip(("out", "x", "ints", "const", "stored"), self.function.args))
        self.b = ir.IRBuilder(self.function.append_basic_block())

    def clear(self, bases):
        """Sets arrays to zero."""
        memset = ir.Function(self.module, ir.FunctionType(F64.as_pointer(), [F64.as_pointer(), I32, I64]), "memset")
        for base in sorted(bases):
            self.b.call(memset, [self.arrays[base], I32(0), I64(8 * (self.size if base == "out" else self.stored))])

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
        if len(starts) == 1:  # Every place is `first + step * i`: no table.
            with _For(b, I64(count)) as i:
                self._pass(loop, [self._line(I64(int(c[0])), step, i) for c, step in zip(all, steps)])
        elif count >= 4 * len(starts):  # The same in each run, with a table of where the runs start.
            lengths, firsts = self._table(np.diff(starts, append=count)), [self._table(c[starts]) for c in all]
            with _For(b, I64(len(starts))) as r:
                begin = [self._int(first, r) for first in firsts]
                with _For(b, self._int(lengths, r)) as i:
                    self._pass(loop, [self._line(first, step, i) for first, step in zip(begin, steps)])
        elif loop.add and len(targets) == 1:
            self._sums(loop, all[:, np.argsort(all[0], kind="stable")])
        else:
            tables = [self._table(c) for c in all]
            with _For(b, I64(count)) as i:
                self._pass(loop, [self._int(table, i) for table in tables])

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
        tables = [self._table(c) for c in all[1:]]
        with _For(b, I64(len(starts))) as r:
            first, length, before = self._int(begin, r), self._int(lengths, r), b.block
            with _For(b, length) as i:
                sum = b.phi(F64)
                k = b.add(first, i)
                new, = self._formulas(loop, [self._int(table, k) for table in tables])
                total = b.fadd(sum, new, flags=SUMS)
                sum.add_incoming(F64(0), before)
                sum.add_incoming(total, b.block)
            self._write(loop, self._int(targets, r), total)

    def _table(self, values):
        """Keeps whole numbers in the table. Returns where they start."""
        self.ints.append(values)
        self._used += len(values)
        return self._used - len(values)

    def _int(self, first, i):
        b = self.b
        return b.sext(b.load(b.gep(self.arrays["ints"], [b.add(I64(first), i)])), I64)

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
        read = set().union(*(f.free_symbols for f in formulas))
        for k, ((s, (array, _)), place) in enumerate(zip(loop.slots.columns.items(), places)):
            if s in read:
                known[s] = (many if many and moves[k] else self.b).load(self.b.gep(self.arrays[array], [place]))
                known[s].set_metadata("noalias", self._written)
        shared, formulas = se.cse(formulas)
        for s, f in shared:
            known[s] = _write(b, f, known)
        return [_write(b, f, known) for f in formulas]

    def _write(self, loop, place, value):
        b, to = self.b, self.b.gep(self.arrays[loop.base], [place])
        if loop.add:
            old = b.load(to)
            old.set_metadata("alias.scope", self._written)
            value = b.fadd(old, value, flags=SUMS)
        b.store(value, to).set_metadata("alias.scope", self._written)

    def written(self, code):
        """The text of the module with the pieces of `code`, called one after another."""
        kinds = [a.type for a in self.function.args]
        for k in range(len(code.pieces)):
            self.b.call(ir.Function(self.module, ir.FunctionType(ir.VoidType(), kinds), f"piece{k}"), self.function.args)
        text = "\n".join(line for line in str(self.finish()).splitlines() if not line.startswith('declare void @"piece'))
        arguments = "double* %out, double* %x, i32* %ints, double* %const, double* %stored"
        return "\n".join([text, *sorted(code.functions), *(f"define internal void @piece{k}({arguments}) {{\n{piece}ret void\n}}" for k, piece in enumerate(code.pieces))])

    def finish(self):
        """Adds `f`, which finds the tables and memory for the stored values, and `many`, which calls `f` for each row of a matrix."""
        self.b.ret_void()
        pointer, nothing = I8.as_pointer(), ir.VoidType()
        numbers = F64.as_pointer()
        f = ir.Function(self.module, ir.FunctionType(nothing, [numbers, numbers, pointer]), "f")
        b = ir.IRBuilder(f.append_basic_block())
        out, x, data = f.args
        tables = b.bitcast(data, pointer.as_pointer())
        ints, doubles = b.load(tables), b.load(b.gep(tables, [I64(1)]))
        malloc = ir.Function(self.module, ir.FunctionType(pointer, [I64]), "malloc")
        free = ir.Function(self.module, ir.FunctionType(nothing, [pointer]), "free")
        malloc.return_value.add_attribute("noalias")
        stored = b.call(malloc, [I64(8 * self.stored)]) if self.stored else pointer(None)
        b.call(self.function, [out, x, b.bitcast(ints, I32.as_pointer()), b.bitcast(doubles, numbers), b.bitcast(stored, numbers)])
        if self.stored:
            b.call(free, [stored])
        b.ret_void()

        many = ir.Function(self.module, ir.FunctionType(nothing, [numbers, numbers, pointer, I64, I64]), "many")
        b = ir.IRBuilder(many.append_basic_block())
        out, x, data, rows, width = many.args
        with _For(b, rows) as i:
            b.call(f, [b.gep(out, [b.mul(i, I64(self.size))]), b.gep(x, [b.mul(i, width)]), data])
        b.ret_void()
        return self.module


def _write(b, f, known):
    """A formula of SymEngine in LLVM's language. `known` has the values of its symbols."""
    of = lambda g: _write(b, g, known)
    kind, args = type(f).__name__, f.args
    if f in known:
        return known[f]
    if not args and f.is_Symbol is not True:
        return ir.IntType(1)(kind == "BooleanTrue") if kind.startswith("Boolean") else F64(float(f))
    if f.is_Add:
        out = of(args[0])
        for g in args[1:]:
            out = b.fadd(out, of(g), flags=FAST)
        return out
    if f.is_Mul:
        return _product(b, args, of)
    if f.is_Pow:
        return _power(b, *args, of)
    if kind == "Piecewise":
        *pairs, last, _ = args
        out = of(last)
        for value, condition in reversed(list(zip(pairs[::2], pairs[1::2]))):
            out = b.select(of(condition), of(value), out)
        return out
    if kind in ("StrictLessThan", "LessThan"):
        return b.fcmp_ordered("<" if kind == "StrictLessThan" else "<=", of(args[0]), of(args[1]))
    if kind == "Equality" and any(type(g).__name__ == "BooleanTrue" for g in args):  # How `cse` writes a condition that it has named.
        return of(next(g for g in args if type(g).__name__ != "BooleanTrue"))
    if kind in ("And", "Or"):
        out = of(args[0])
        for g in args[1:]:
            out = (b.and_ if kind == "And" else b.or_)(out, of(g))
        return out
    if kind == "Not":
        return b.not_(of(args[0]))
    return _call(b, FUNCTIONS[kind.lower()], of(args[0]))


def _call(b, name, *args):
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
    """The object code of a module, for this processor. At level 0, LLVM only translates it, which is fast."""
    machine = _machine(level)
    parsed = llvm.parse_assembly(text)
    parsed.triple, parsed.data_layout = llvm.get_default_triple(), str(machine.target_data)
    if level == 0:
        return machine.emit_object(parsed)
    choices = llvm.create_pipeline_tuning_options(speed_level=2)
    choices.loop_vectorization = choices.slp_vectorization = True
    passes = llvm.create_pass_builder(machine, choices)
    passes.getModulePassManager().run(parsed, passes)
    return machine.emit_object(parsed)


class Loaded:
    """A `Machine` that can be called, and has the `address` of its function and of its `data`."""

    def __init__(self, machine):
        self.size = machine.size
        self._kept = machine, llvm.create_mcjit_compiler(llvm.parse_assembly(""), _machine())
        engine = self._kept[1]
        engine.add_object_file(llvm.ObjectFileRef.from_data(machine.code))
        engine.finalize_object()
        self._tables = (ctypes.c_void_p * 2)(machine.ints.ctypes.data, machine.doubles.ctypes.data)
        self.data, self.address = ctypes.addressof(self._tables), engine.get_function_address("f")
        self._many = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(engine.get_function_address("many"))

    def __call__(self, x):
        """`x` is one input, or a matrix with one in each row."""
        x = np.ascontiguousarray(x, np.float64)
        rows = x if x.ndim == 2 else x[None]
        out = np.empty((len(rows), max(self.size, 1)))
        if self.size and len(rows):
            self._many(out.ctypes.data, rows.ctypes.data, self.data, *rows.shape)
        out = out[:, :self.size]
        return out if x.ndim == 2 else out[0]
