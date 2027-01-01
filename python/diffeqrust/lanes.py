"""`exp`, `log`, `pow`, `sin`, `cos` and `tanh` as plain arithmetic, for loops.

A call of the system's `exp` takes one number. LLVM cannot put it into the lanes of the processor, and so the whole loop around it stays slow. Here each
function is a few products and sums without a branch: LLVM writes them into the loop, and then does two, four or eight numbers at once.

All follow the same three steps. The argument becomes a small number `r` and a whole number `k`, for example `x = k log(2) + r`. A polynomial gives the
function of `r`. Then `k` is put back. The first step is from W. J. Cody and W. Waite, Software Manual for the Elementary Functions, 1980: what is
subtracted has two or three parts, so that `r` keeps all its digits. With `a * b + c` rounded once (FMA), the parts can be full numbers: J.-M. Muller,
Elementary Functions, third edition 2016, chapter 11, which also has the trick in `_whole`. The polynomials are ours: each goes through the exact
function, in 40 digits, at the Chebyshev points of the range of `r`. `test_lanes.py` works them out again.

Also for 0, infinity, NaN and the smallest numbers, the result is at most this many units in the last place from the system's: 1 for `exp` and `log`, 2
for `sin` and `cos`, 3 for `tanh`, 4 for `pow`. Where that would take many more steps, the loop notes that an argument was rare, and the whole function of
the model is worked out once more with the system's functions: `sin` and `cos` from 2^48 on, `pow` of a negative number or with an exponent from 128 on.
"""
import math

import llvmlite.binding as llvm
import llvmlite.ir as ir

F64, I64, I1 = ir.DoubleType(), ir.IntType(64), ir.IntType(1)
LONG = 16  # Passes in a run. Shorter loops call the system's functions.
NEAR = 2   # Steps from what one pass reads to what the next one reads. With longer steps, LLVM mostly finds that lanes do not pay.

# Coefficients of r^0, r^1, ...
EXP = [float.fromhex(c) for c in (  # (exp(r) - 1 - r) / r^2, for |r| up to log(2) / 2.
    "0x1.0000000000001p-1", "0x1.5555555555556p-3", "0x1.5555555553d37p-5", "0x1.11111111109a6p-7", "0x1.6c16c1789d1d7p-10",
    "0x1.a01a01a7cebcdp-13", "0x1.a019b8ca26fcfp-16", "0x1.71de0d85293b8p-19", "0x1.2891d4ffbb0f9p-22", "0x1.af390ba7e6f47p-26")]
LOG = [float.fromhex(c) for c in (  # (log((1 + s) / (1 - s)) - 2 s) / s^3, in powers of s^2, for m = (1 + s) / (1 - s) from 1/sqrt(2) to sqrt(2).
    "0x1.5555555555555p-1", "0x1.9999999999a39p-2", "0x1.2492492476a1ap-2", "0x1.c71c7201a55d7p-3", "0x1.745cf8e4bba1bp-3",
    "0x1.3b1c3c1c81c8fp-3", "0x1.0fbde0f4ad17bp-3", "0x1.0c0aff044a970p-3")]
SIN = [float.fromhex(c) for c in (  # (sin(r) / r - 1) / r^2, in powers of r^2, for |r| up to pi / 4.
    "-0x1.5555555555555p-3", "0x1.1111111110babp-7", "-0x1.a01a019e820aep-13", "0x1.71de37946ed6dp-19", "-0x1.ae6008d114485p-26",
    "0x1.5e0a4fc16be59p-33")]
COS = [float.fromhex(c) for c in (  # (cos(r) - 1 + r^2 / 2) / r^4, in powers of r^2.
    "0x1.5555555555555p-5", "-0x1.6c16c16c16963p-10", "0x1.a01a019f4ddfdp-16", "-0x1.27e4fa16cc2d1p-22", "0x1.1eeb67d026ec6p-29",
    "-0x1.907cd8ff5ede7p-37")]
LOG2, LOG2_REST = float.fromhex("0x1.62e42fefa39efp-1"), float.fromhex("0x1.abc9e3b39803fp-56")
HALF_PI = [float.fromhex(c) for c in ("0x1.921fb54442d18p+0", "0x1.1a62633145c07p-54", "-0x1.f1976b7ed8fbcp-110")]  # The three parts of pi / 2.


def fits():
    """Whether this processor has FMA. Without it, each one would be a slow call. All 64-bit ARM processors have it, and x86 ones since 2013."""
    return llvm.get_default_triple().startswith(("arm64", "aarch64")) or llvm.get_host_cpu_features().get("fma", False)


class Number:
    """A number in LLVM's language, with Python's operators. `+`, `-` and `*` are rounded, and never rearranged."""

    def __init__(self, b, value):
        self.b, self.value = b, value

    def _of(self, other):
        return other.value if isinstance(other, Number) else F64(float(other))

    def _step(kind):
        return lambda self, other: Number(self.b, getattr(self.b, kind)(self.value, self._of(other)))

    __add__, __sub__, __mul__, __truediv__ = _step("fadd"), _step("fsub"), _step("fmul"), _step("fdiv")

    def _compare(sign):
        return lambda self, other: self.b.fcmp_ordered(sign, self.value, self._of(other))

    __lt__, __gt__, __eq__ = _compare("<"), _compare(">"), _compare("==")

    def fma(self, by, plus):
        """`self * by + plus`, rounded once."""
        return self._call("llvm.fma", by, plus)

    def __abs__(self):
        return self._call("llvm.fabs")

    def signed_as(self, other):
        return self._call("llvm.copysign", other)

    def _call(self, name, *others):
        return Number(self.b, self.b.call(_function(self.b.module, f"{name}.f64", 1 + len(others)), [self.value, *map(self._of, others)]))

    def bits(self):
        return self.b.bitcast(self.value, I64)


def _function(module, name, count):
    return module.globals.get(name) or ir.Function(module, ir.FunctionType(F64, [F64] * count), name)


def _bits(number):
    """The bits of a number that is known now, as a whole number."""
    return F64(float(number)).bitcast(I64)


def _choose(b, condition, a, otherwise):
    value = lambda x: x.value if isinstance(x, Number) else F64(float(x))
    return Number(b, b.select(condition, value(a), value(otherwise)))


def _polynomial(x, c):
    """`c[0] + c[1] x + c[2] x^2 + ...`. Neighbours are joined in pairs, so that the processor can do several steps at once (G. Estrin, 1960)."""
    c, power = list(c), x
    while len(c) > 1:
        pairs = [(low, high) for low, high in zip(c[::2], c[1::2])]
        c = [(high if isinstance(high, Number) else Number(x.b, F64(high))).fma(power, low) for low, high in pairs] + c[2 * len(pairs):]
        power = power * power if len(c) > 1 else power
    return c[0]


def _whole(x, times):
    """The whole number next to `x * times`, as a number and as bits. From 2^52 on, numbers have no digits behind the point: so the sum is rounded."""
    shift = 1.5 * 2.0**52
    sum = x.fma(times, shift)
    return sum - shift, x.b.sub(sum.bits(), _bits(shift))


def _power_of_two(b, k):
    """2^k: `k` goes where a number has its exponent."""
    return Number(b, b.bitcast(b.shl(b.add(k, I64(1023)), I64(52)), F64))


def _near_zero(x, rest=None):
    """x = k log(2) + r. Returns `k` and exp(r) - 1."""
    k, n = _whole(x, 1 / LOG2)
    r = k.fma(-LOG2_REST, k.fma(-LOG2, x))
    r = r + rest if rest else r
    return n, (r * r).fma(_polynomial(r, EXP), r)


def exp(x, rest=None):
    """exp(x + rest). The result is 2^k exp(r), but 2^1024 is too large for a number and 2^-1074 too small to be exact: so it goes in two steps."""
    b = x.b
    n, more = _near_zero(x, rest)
    small = x < 0
    scale = _power_of_two(b, b.add(n, b.select(small, I64(200), I64(-200))))
    out = more.fma(scale, scale) * _choose(b, small, 2.0**-200, 2.0**200)
    return _choose(b, x > 710, math.inf, _choose(b, x < -746, 0, out))


def _log(x):
    """log(x) for x >= 0 in two parts, a number and a small rest. x = 2^k m, with m between 1/sqrt(2) and sqrt(2), and s = (m - 1) / (m + 1): then
    log(m) = 2 s + s^3 P(s^2)."""
    b = x.b
    tiny = x < 2.0**-1022  # These have fewer digits, and no exponent of their own.
    y = _choose(b, tiny, x * 2.0**54, x)
    low = _bits(math.sqrt(0.5))
    moved = b.add(y.bits(), b.sub(_bits(1), low))
    m = Number(b, b.bitcast(b.add(b.and_(moved, I64(2**52 - 1)), low), F64))
    k = Number(b, b.bitcast(b.add(b.lshr(moved, I64(52)), _bits(2.0**52)), F64)) - _choose(b, tiny, 2.0**52 + 1023 + 54, 2.0**52 + 1023)
    f, sum = m - 1, m + 1
    lost, one = m - (sum - 1), Number(b, F64(1.0)) / sum
    s = f * one
    s_rest = (s * -1).fma(lost, (s * -1).fma(sum, f)) * one
    z = s * s
    a, twice = k * LOG2, s + s
    a_rest = k.fma(LOG2_REST, k.fma(LOG2, a * -1))
    most = a + twice
    back = most - a
    rest = (a - (most - back)) + (twice - back) + ((s * z).fma(_polynomial(z, LOG), s_rest + s_rest) + a_rest)
    out = most + rest
    return _choose(b, x < math.inf, _choose(b, x > 0, out, -math.inf), x), rest - (out - most)


def log(x):
    return _choose(x.b, x < 0, math.nan, _log(x)[0])


def pow(x, y):
    """exp(y log(x)), where the product has two parts as well. An error in it grows with its size."""
    b = x.b
    out, rest = _log(x)
    a = y * out
    more = y.fma(out, a * -1) + y * rest
    result = exp(a, _choose(b, abs(a) < 800, more, 0))
    return _choose(b, y == 0, 1, result)


def _sine(x, quarters):
    """The sine of x plus some quarters of a circle. x = k pi/2 + r: for an even k it is the sine of r, for an odd one the cosine, both with a sign."""
    b = x.b
    k, n = _whole(x, 2 / math.pi)
    r = x
    for part in HALF_PI:
        r = k.fma(-part, r)
    z, n = r * r, b.add(n, I64(quarters))
    sine = (r * z).fma(_polynomial(z, SIN), r)
    most = z.fma(-0.5, 1)
    cosine = most + (z * z).fma(_polynomial(z, COS), z.fma(-0.5, Number(b, F64(1.0)) - most))
    odd = b.icmp_unsigned("!=", b.and_(n, I64(1)), I64(0))
    sign = b.shl(b.and_(n, I64(2)), I64(62))
    return Number(b, b.bitcast(b.xor(_choose(b, odd, cosine, sine).bits(), sign), F64))


def sin(x):
    return _sine(x, 0)


def cos(x):
    return _sine(x, 1)


def tanh(x):
    """e / (e + 2) with e = exp(2 |x|) - 1. Beyond 20 it is 1."""
    b, size = x.b, abs(x)
    size = _choose(b, size > 20, 20, size)
    n, more = _near_zero(size + size)
    scale = _power_of_two(b, n)
    e = scale.fma(more, scale - 1)
    return (e / (e + 2)).signed_as(x)


def _rare(name, x, y=None):
    """Whether only the system's function is exact here, or None if that never happens."""
    b = x.b
    if name in ("sin", "cos"):
        return b.not_(abs(x) < 2.0**48)
    if name == "pow":
        return b.or_(b.icmp_signed("<", x.bits(), I64(0)), b.not_(abs(y) < 128))


OWN = {f"llvm.{f.__name__}": f for f in (exp, log, pow, sin, cos, tanh)}


class Lanes:
    """The functions above for the loops of one function in LLVM's language, `loops`."""

    def __init__(self, loops):
        self.loops, self.module = loops, loops.module
        self.used = {}  # For each function of the system that is replaced, ours.
        self.note = None  # Where a loop notes that an argument was rare.

    def call(self, b, name, args):
        """Our function in place of `name`. LLVM writes its steps into the loop."""
        if name not in self.used:
            self.used[name] = self._written(name, len(args))
        rare = _rare(OWN[name].__name__, *(Number(b, a) for a in args))
        if rare is not None:
            self._notes(b, rare)
        return b.call(self.used[name], args)

    def _written(self, name, count):
        own = _function(self.module, name.replace("llvm.", "own_"), count)
        own.linkage = "internal"
        own.attributes.add("alwaysinline")
        b = ir.IRBuilder(own.append_basic_block())
        b.ret(OWN[name](*(Number(b, a) for a in own.args)).value)
        return own

    def _notes(self, b, rare):
        if self.note is None:
            first = ir.IRBuilder()
            first.position_at_start(self.loops.entry_basic_block)
            self.note = first.alloca(I64)
            first.store(I64(0), self.note)
        b.store(b.or_(b.load(self.note), b.zext(rare, I64)), self.note)

    def finish(self, b):
        """Ends the function: if an argument was rare, all is worked out once more with the system's functions. Returns the text of the function
        that does that, or none. It is a copy, which LLVM only translates, as it hardly ever runs."""
        if self.note is None:
            return ""
        last = self.loops.append_basic_block()
        b.branch(last)
        b.position_at_end(last)  # So that the text can go on behind it.
        copy = str(self.loops).replace('@"loops"', '@"again"').replace("noinline", "noinline optnone", 1)
        for name, own in self.used.items():
            copy = copy.replace(own.get_reference(), _function(self.module, f"{name}.f64", len(own.args)).get_reference())
        again = ir.Function(self.module, self.loops.function_type, "again")
        with b.if_then(b.icmp_unsigned("!=", b.load(self.note), I64(0)), likely=False):
            b.call(again, self.loops.args)
        return copy.rstrip().removesuffix("}") + "  ret void\n}\n"
