"""Order and groups of rows. NumPy has these too, but for any kind of values: for rows, which are whole numbers that often come in order, less work is enough."""
import numpy as np

DIGIT = 16  # Bits. NumPy sorts numbers of this size without comparing them.


def order_of(rows):
    """As `np.argsort(rows, kind="stable")`, for whole numbers from 0 on, in a time that grows with their count only. They are ordered by their last 16 bits
    first and by the next ones then: D. E. Knuth, The Art of Computer Programming, volume 3, section 5.2.5."""
    if (rows[1:] >= rows[:-1]).all():
        return np.arange(len(rows))
    order, most = np.argsort(rows.astype(np.uint16), kind="stable"), int(rows.max())
    for shift in range(DIGIT, most.bit_length(), DIGIT):
        order = order[np.argsort((rows[order] >> shift).astype(np.uint16), kind="stable")]
    return order


def starts_of(owners, count):
    """Where the members of each of `count` owners begin, if they come in the order of their owners, and behind it where the last ones end."""
    return np.append(0, np.cumsum(np.bincount(owners, minlength=count)))


def kinds_of(values):
    """As `np.unique(values, return_inverse=True)`. Neighbours are often alike, so only the first one of each run is sorted."""
    first = np.flatnonzero(np.append(True, values[1:] != values[:-1])) if len(values) else np.empty(0, np.int64)
    kinds, inverse = np.unique(values[first], return_inverse=True)
    return kinds, np.repeat(inverse, np.diff(np.append(first, len(values))))


def groups_of(values):
    """The places of each kind of value, for one kind after another."""
    kinds, inverse = kinds_of(values)
    return [np.arange(len(values))] if len(kinds) == 1 else [np.flatnonzero(inverse == k) for k in range(len(kinds))]


def distinct(rows):
    """As `np.unique(rows)`, for whole numbers from 0 on."""
    rows = rows[order_of(rows)]
    return rows[np.append(True, rows[1:] != rows[:-1])] if len(rows) else rows


class Known:
    """What was made for some columns of rows, to find it again for a column with the same rows."""

    def __init__(self):
        self._made = {}

    def _alike(self, kind, column):
        """Those that agree in a few rows. To compare these few is enough for most."""
        return self._made.setdefault((kind, len(column), *column[::len(column) // 8 + 1].tolist()), [])

    def find(self, kind, column):
        return next((made for known, made in self._alike(kind, column) if np.array_equal(known, column)), None)

    def add(self, kind, column, made):
        self._alike(kind, column).append((column, made))
        return made
