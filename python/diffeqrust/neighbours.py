"""Sums that are neighbours, such as those of a convolution, are added up together.

Sum k of `np.convolve(a, b)` has the terms `a[i] * b[k - i]`. Sum k + 1 reads the same `a[i]`, and the number behind `b[k - i]`. So one pass can add a term to
each of 32 sums: `a[i]` times 32 numbers of `b` that are next to each other. The 32 results stay in registers until the sums are complete. For products of
matrices this is the "register blocking" of K. Goto and R. A. van de Geijn, Anatomy of high-performance matrix multiplication, ACM Transactions on
Mathematical Software 34 (2008), 12.

Neighbours can have a few terms more or less. The loop takes what all 32 have, and the usual loop adds the rest.
"""
import llvmlite.ir as ir
import numpy as np

MANY = 32   # Sums at once: half of the registers of ARM, or of x86 with AVX2. With 16, an M1 waits for each addition before it can begin the next.
SHORT = 16  # Terms in a sum, on average. Below this, the rest is too large a part.
NUMBER, WHOLE = ir.DoubleType(), ir.IntType(32)
VECTOR = ir.VectorType(NUMBER, MANY)


def suits(f):
    """Whether the formula has only sums, products and small whole powers. A function such as `exp` takes one number at a time."""
    if f.is_Pow:
        return f.args[1].is_Integer and abs(int(f.args[1])) <= 8 and suits(f.args[0])
    return f.is_Symbol is True or f.is_Number or (f.is_Add or f.is_Mul) and all(map(suits, f.args))


def blocks(places, steps, starts):
    """Finds sums that can go together. `places`: for each pass, where its sum is and what it reads, in runs that begin at `starts`.

    Returns the first run of each block, how many terms all its sums have, how far each place moves from one sum to the next, 0 or 1, and a mask of
    the passes that are left. None: there are too few."""
    count, runs = places.shape[1], len(starts)
    if steps[0] != 0 or runs < MANY or count < SHORT * runs:
        return None
    moves = np.diff(places[:, starts], axis=1)
    usual = moves[:, runs // 2]
    if usual[0] != 1 or not np.isin(usual, (0, 1)).all():
        return None
    alike, first, end = (moves == usual[:, None]).all(0), [], runs
    while end >= MANY:  # From the end.
        whole = alike[end - MANY:end - 1].all()
        end -= MANY if whole else 1
        if whole:
            first.append(end)
    if 2 * MANY * len(first) < runs:
        return None
    lengths = np.diff(starts, append=count)
    first = np.array(first)
    shared = lengths[first[:, None] + np.arange(MANY)].min(1)
    taken = np.zeros(runs, np.int64)
    taken[first[:, None] + np.arange(MANY)] = shared[:, None]
    left = np.arange(count) - np.repeat(starts, lengths) >= np.repeat(taken, lengths)
    return first, shared, usual, left


class Together:
    """Has the functions of `ir.IRBuilder` that `suits` allows, for vectors. A number that is not a vector stands for 32 equal ones."""

    def __init__(self, b):
        self.b = b

    def _step(name):
        return lambda self, x, y, flags=(): getattr(self.b, name)(self.all(x), self.all(y), flags=flags)

    fadd, fmul, fdiv = _step("fadd"), _step("fmul"), _step("fdiv")

    def all(self, x):
        if x.type == VECTOR:
            return x
        if isinstance(x, ir.Constant):
            return ir.Constant(VECTOR, [x.constant] * MANY)
        one = self.b.insert_element(ir.Constant(VECTOR, ir.Undefined), x, WHOLE(0))
        return self.b.shuffle_vector(one, ir.Constant(VECTOR, ir.Undefined), ir.Constant(ir.VectorType(WHOLE, MANY), [0] * MANY))

    def load(self, at):
        return self.b.load(self.b.bitcast(at, VECTOR.as_pointer()), align=8)

    def store(self, value, at):
        return self.b.store(self.all(value), self.b.bitcast(at, VECTOR.as_pointer()), align=8)
