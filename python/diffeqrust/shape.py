"""How the numbers of a state, or the parameters, are arranged: one number, an array, or named parts, which can have parts themselves.

The solver sees one long row of numbers. The user sees what `start` or `parameters` looks like. JAX does the same with its "pytrees"
(https://docs.jax.dev/en/latest/pytrees.html).
"""
import re
import sys
from typing import Any

import numpy as np

from .compile.symbols import Named

# `Parts`, an array or a number: only the model knows which, so a type checker cannot know more.
Arranged = Any


class Parts(dict):
    """Results by name: `y.blood` is `y["blood"]`. Only the second works for a name that dictionaries use themselves, such as
    "items"."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"there is no {name!r}, only {', '.join(list(self)[:20])}") from None

    def __dir__(self):
        return [*super().__dir__(), *self]


def known_to_jax():
    """JAX has to be told once that `Parts` hold arrays. If the program does not use JAX, this does nothing."""
    global _known
    if not _known and hasattr(sys.modules.get("jax"), "tree_util"):
        _known = True
        tree = sys.modules["jax"].tree_util
        tree.register_pytree_with_keys(Parts, lambda d: ([(tree.DictKey(name), part) for name, part in d.items()], tuple(d)), lambda names, parts: Parts(zip(names, parts)))


_known = False


def full(path, name):
    """The name of a part as the user writes it, such as `gut.drug` for `drug` in `gut`."""
    return f"{path}.{name}" if path else name


class Shape:
    """The arrangement of `example`, a dictionary, an array or a number. `what` it is, such as "state" or "parameter", is for messages."""

    def __init__(self, example, what="state"):
        self.what = what
        self.parts: dict[str, Shape] | None = None
        self.shape: tuple[int, ...] | None = None  # That of an array or a number. Dictionaries have `parts` instead.
        if not isinstance(example, dict):
            if np.asarray(example).dtype.kind in "US" or example is None:
                raise TypeError(f"each {what} needs a value, such as {{'x': 1.0}}, and not only a name")
            self.shape = np.shape(example)
            self.size = int(np.prod(self.shape))
            return
        self.parts, self._at, self.size = {}, {}, 0
        for name, part in example.items():
            if not isinstance(name, str):
                raise TypeError(f"the name of a {self.what} is a text, not {name!r}")
            inner = self.parts[name] = Shape(part, what)
            # What `Named` needs: the position of a number, or where a part is and how it is arranged.
            self._at[name] = self.size if inner.shape == () else (slice(self.size, self.size + inner.size), inner)
            self.size += inner.size
        self._flat = all(part.shape == () for part in self.parts.values())  # Only single numbers by name: the usual case, with a shorter way.

    def names(self, path=""):
        """A name for each number, such as `liver.bins[3]`."""
        if self.parts is None:
            return [path + (f"[{', '.join(map(str, i))}]" if i else "") for i in np.ndindex(self.shape or ())]
        return [name for key, part in self.parts.items() for name in part.names(full(path, key))]

    def each(self, make, start=0):
        """The arrangement as `Parts`, with `make(where, shape)` for each number or array. If that is None, it is left out."""
        if self.parts is None:
            return make(slice(start, start + self.size), self.shape)
        found = Parts()
        for name, part in self.parts.items():
            made = part.each(make, start)
            start += part.size
            if made is not None:
                found[name] = made
        return found if found or not self.parts else None

    def arrange(self, values, after=0):
        """Rows of numbers as `Parts` and arrays. The axis of the numbers has as many others behind it as `after` says."""
        known_to_jax()
        if self.parts and self._flat and not after:
            columns = values if values.ndim == 1 else values.T if values.ndim == 2 else [values[..., k] for k in range(self.size)]
            return Parts(zip(self.parts, columns))
        lead, tail = values.shape[:values.ndim - 1 - after], values.shape[values.ndim - after:]
        return self.each(lambda at, shape: values[(..., at, *[slice(None)] * after)].reshape(lead + shape + tail)[()])

    def split(self, values):
        """What a function of the user sees of a row of numbers or symbols. In a matrix, every row is one, and the first axis stays."""
        if self.parts is None:
            return values.reshape(values.shape[:-1] + self.shape)[()]
        return Named(self._at, values)

    def join(self, given, what, otherwise=None, path=""):
        """The other way round, for one state of numbers or symbols, as a list. `otherwise` has the values of parts left out."""
        if isinstance(given, Named):
            given = given[:]
        if isinstance(given, dict) and self.parts is not None:
            missing = [] if otherwise is not None else [n for n in self.parts if n not in given]
            unknown = [n for n in given if n not in self.parts]
            if missing or unknown:
                raise ValueError(f"{what} {_and(missing, unknown)} (states{f' in {path}' if path else ''})")
            out = [] if otherwise is None else list(otherwise)
            for name, part in self.parts.items():
                at = self._place(name)
                if name in given:
                    out[at] = part.join(given[name], what, None if otherwise is None else otherwise[at], full(path, name))
            return out
        if isinstance(given, dict):
            raise ValueError(f"{what} returned a dictionary for {path or 'the state'}, which is {self._text()}")
        values = np.asarray(given, dtype=object)
        shape = (self.size,) if self.shape is None else self.shape
        if values.shape == () and self.parts is None:  # One number serves a whole array.
            return [values.item()] * self.size
        if values.shape != shape:
            if values.ndim == len(shape) == 1:
                raise ValueError(f"{what} returned {len(values)} values for {self.size} states{f' in {path}' if path else ''}")
            raise ValueError(f"{what} returned an array of shape {values.shape} for {path or 'the state'}, which is {self._text()}")
        return list(values.ravel())

    def rows(self, given):
        """As `over`, and what is left out is zero."""
        return self.over(given, np.zeros((1, self.size)))

    def over(self, given, usual, path=""):
        """A matrix of numbers with a row for each solve in `given`, where each array may have one more axis in front.
        What is left out comes from `usual`, which has one row."""
        if given is None:
            return usual.copy()
        if isinstance(given, dict) and self.parts is not None:
            return self._parts_over(self.parts, given, usual, path)
        where = path or f"the {self.what}"
        if isinstance(given, dict):
            raise ValueError(f"{where} is {self._text()}, not a dictionary")
        values = np.array(given[:] if isinstance(given, Named) else given, dtype=np.float64)
        shape = (self.size,) if self.shape is None else self.shape
        if values.ndim == 0 and self.parts is None:
            return np.full((1, self.size), values)
        if values.shape[max(values.ndim - len(shape), 0):] != shape or values.ndim > len(shape) + 1:
            raise ValueError(f"{values.size} values for {self.size} {self.what}s" if values.ndim == len(shape) == 1 else
                             f"{where} is {self._text()}, and got an array of shape {values.shape}")
        return values.reshape(len(values) if values.ndim > len(shape) else 1, self.size)

    def _parts_over(self, parts, given, usual, path):
        """`over` for a dictionary. The work grows with what is given, and not with the size of the model."""
        if self._flat and all(isinstance(v, (float, int)) for v in given.values()):  # The usual cases, with a shorter way: all names, or some.
            if given.keys() == parts.keys():
                return np.array([[given[name] for name in parts]], np.float64)
            if given.keys() <= parts.keys():
                out = usual.copy()
                out[0, [self._at[name] for name in given]] = np.array(list(given.values()), np.float64)
                return out
        if unknown := [n for n in given if n not in parts]:
            raise ValueError(f"the model has no {self.what} {', '.join(repr(f'{path}.{n}' if path else n) for n in unknown[:10])}")
        places = {name: self._place(name) for name in given}
        # In the order of the model, so that of several mistakes the same one is reported, however the dictionary is written.
        found = [(at, parts[name].over(given[name], usual[:, at], full(path, name)))
                 for name, at in sorted(places.items(), key=lambda item: item[1].start)]
        count = {len(rows) for _, rows in found} - {1} or {1}
        if len(count) > 1:
            raise ValueError(f"the parts of {path or f'the {self.what}'} are for {' and '.join(map(str, sorted(count)))} solves")
        out = np.repeat(usual, *count, axis=0)
        for at, rows in found:
            out[:, at] = rows
        return out

    def _place(self, name):
        """Where the numbers of a part are."""
        at = self._at[name]
        return at[0] if isinstance(at, tuple) else slice(at, at + 1)

    def table(self, given, lead, path):
        """All numbers of a result in the last axis, behind the axes `lead`. Parts that are left out are zero, and so is None."""
        if given is None:
            return np.zeros((*lead, self.size))
        if isinstance(given, dict) and self.parts is not None:
            if unknown := [n for n in given if n not in self.parts]:
                raise ValueError(f"{path} has no {', '.join(map(repr, unknown[:10]))}")
            return np.concatenate([np.zeros((*lead, 0)), *(part.table(given.get(name), lead, f"{path}.{name}") for name, part in self.parts.items())], axis=-1)
        values, shape = np.array(given, dtype=np.float64), (*lead, *((self.size,) if self.shape is None else self.shape))
        if values.shape not in ((), shape):
            raise ValueError(f"{path} has the shape {shape}, and got an array of shape {values.shape}")
        return np.broadcast_to(values, shape).reshape(*lead, self.size)

    def named(self, given):
        """For each number, whether `given` has it."""
        if self.parts is None or not isinstance(given, dict):
            return np.full(self.size, given is not None)
        found = np.zeros(self.size, bool)
        for name in given.keys() & self.parts.keys():
            found[self._place(name)] = self.parts[name].named(given[name])
        return found

    def _text(self):
        if self.parts is not None:
            return f"a dictionary of {', '.join(map(repr, list(self.parts)[:10]))}"
        return f"an array of shape {self.shape}" if self.shape else "one number"


def flat(tree, lead, after=0):
    """The other way round for `arrange`: all numbers in one axis, behind the first `lead` axes and before the last `after`."""
    if isinstance(tree, dict):
        return np.concatenate([flat(part, lead, after) for part in tree.values()], axis=lead)
    a = np.asarray(tree)
    own = a.shape[lead:a.ndim - after]
    return a.reshape(a.shape[:lead] + (int(np.prod(own)),) + a.shape[a.ndim - after:])


def names_in(tree, lead, path):
    """Each number of a result, behind the first `lead` axes, by its full name, such as `liver.layers[3]`."""
    if isinstance(tree, dict):
        return {name: a for key, part in tree.items() for name, a in names_in(part, lead, full(path, key)).items()}
    return {path + (f"[{', '.join(map(str, i))}]" if i else ""): tree[(slice(None),) * lead + i] for i in np.ndindex(tree.shape[lead:])}


def inside(asked, names):
    """For each name in `asked`, the positions in `names` of the numbers that it stands for: `bins` is all of `bins[0]`, `bins[1]` and so on. One pass
    over `names`, however many are asked for."""
    found = {name: [] for name in asked}
    for i, name in enumerate(names):
        for part in (*(name[:end.start()] for end in _ENDS.finditer(name)), name):
            if part in found:
                found[part].append(i)
    return found


_ENDS = re.compile(r"[.\[]")  # Where the name of a part can end.


def _and(missing, unknown):
    return " and ".join(f"{label} {', '.join(map(repr, some[:10]))}" for label, some in (("lacks", missing), ("has unknown", unknown)) if some)
