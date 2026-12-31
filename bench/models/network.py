"""Networks of reactions from a BioNetGen .net file: the speed of each reaction is its rate times one or two amounts.

The parameters are the rates that differ, such as `0.5*kp2`. The files are in build/net, or in $NETS.
"""
import numpy as np

from diffeqrust import Model

from .bionetgen import Network
from .case import Case
from .formulas import c_code, sbml


class Reactions:
    """The reactions as arrays, sorted by their first and second amount, so that memory is read in order."""

    def __init__(self, name):
        net = Network(name)
        if net.fixed.any() or not all(net.left):
            raise ValueError("a species that stays constant, or a reaction from nothing: not in these networks")
        self.n, self.y0 = net.n, net.y0
        self.rates = sorted(set(net.rates))
        self.parameters = {name: float(net.k[net.rates.index(name)]) for name in self.rates}
        number = {name: j for j, name in enumerate(self.rates)}
        self.reactions = [(left, right, number[rate]) for left, right, rate in zip(net.left, net.right, net.rates)]
        changes = [{i: right.count(i) - left.count(i) for i in left + right if right.count(i) != left.count(i)} for left, right, _ in self.reactions]
        self.first = np.array([left[0] for left, _, _ in self.reactions])
        self.second = np.array([left[1] if len(left) > 1 else -1 for left, _, _ in self.reactions])
        self.rate = np.array([rate for *_, rate in self.reactions])
        self.ends = np.cumsum([0, *map(len, changes)])
        self.row = np.array([i for change in changes for i in change])
        self.change = np.array([float(v) for change in changes for v in change.values()])

    def rhs(self, t, y, p):
        """For diffeqrust, with a plain loop."""
        terms = [[] for _ in range(self.n)]
        for r, (left, _, rate) in enumerate(self.reactions):
            speed = p[rate]
            for i in left:
                speed = speed * y[i]
            for q in range(self.ends[r], self.ends[r + 1]):
                terms[self.row[q]].append(self.change[q] * speed if abs(self.change[q]) != 1 else speed if self.change[q] > 0 else -speed)
        return [sum(some) if some else 0.0 for some in terms]

    def rhs_jax(self, t, y, p):
        import jax.numpy as jnp

        amounts = jnp.append(y, 1.0)  # The last one stands for no second amount.
        speed = p[self.rate] * amounts[self.first] * amounts[self.second]
        reaction = np.repeat(np.arange(len(self.rate)), np.diff(self.ends))
        return jnp.zeros(self.n).at[self.row].add(self.change * speed[reaction])

    def rhs_jax_terms(self, t, y, p):
        """Each term written out: in XLA 1.6 times as fast as `rhs_jax`, but its derivatives take minutes to compile."""
        import jax.numpy as jnp

        return jnp.stack([jnp.asarray(v, y.dtype) for v in self.rhs(t, jnp.unstack(y), jnp.unstack(p))])

    def diffsl(self):
        """With sparse matrices: the reactions with the same rate and the same amounts are one, `f_i g_i q_i`."""
        kinds, which = np.unique(np.stack([self.first, self.second, self.rate]), axis=1, return_inverse=True)
        first, second, rate = kinds
        m, each = len(first), np.arange(len(first))
        two = second >= 0
        reaction = np.repeat(np.arange(len(self.rate)), np.diff(self.ends))
        inputs = ", ".join(f"p{j} = {v!r}" for j, v in enumerate(self.parameters.values()))
        return (f"in_i {{ {inputs} }}\n" + _sparse("A", each, first, np.ones(m), (m, self.n)) + _sparse("B", each[two], second[two], np.ones(two.sum()), (m, self.n))
                + _sparse("K", each, rate, np.ones(m), (m, len(self.rates))) + _sparse("C", self.row, which.ravel()[reaction], self.change, (self.n, m))
                + f"b_i {{ {', '.join(str(float(v)) for v in ~two)} }}\nu_i {{ {', '.join(repr(float(v)) for v in self.y0)} }}\n"
                + "q_i { K_ij * in_j }\nf_i { A_ij * u_j }\ng_i { B_ij * u_j }\nm_i { q_i * f_i * (g_i + b_i) }\nF_i { C_ij * m_j }\n")

    def python(self):
        """For diffeqpy, with NumPy: the speeds of all reactions at once, and then the sum for each substance."""
        reaction = np.repeat(np.arange(len(self.rate)), np.diff(self.ends))
        order = np.argsort(self.row, kind="stable")
        changed, begins = np.unique(self.row[order], return_index=True)
        # Each change gives an entry of the Jacobian for its first amount and, if there is one, for its second.
        two = self.second[reaction] >= 0
        columns, rows = np.r_[self.first[reaction], self.second[reaction][two]], np.r_[self.row, self.row[two]]
        keys, place = np.unique(np.r_[columns * self.n + rows, np.arange(self.n) * (self.n + 1)], return_inverse=True)
        arrays = dict(first=self.first, second=self.second, rate=self.rate, reaction=reaction, change=self.change, order=order, changed=changed, begins=begins,
                      two=np.flatnonzero(two), place=place.ravel()[:len(rows)])
        head = f"import numpy as np\n\nstarts, rows, mass = {np.searchsorted(keys, np.arange(self.n + 1) * self.n).tolist()}, {(keys % self.n).tolist()}, {[1] * self.n}\n"
        return head + "".join(f"{name} = np.array({a.tolist()})\n" for name, a in arrays.items()) + PYTHON

    def sbml(self):
        laws = [(left, right, " * ".join([f"p{rate}", *(f"s{i}" for i in left)])) for left, right, rate in self.reactions]
        return sbml(self.n, self.parameters.values(), self.y0, reactions=laws)


PYTHON = """

def rhs(du, u, p, t):
    amounts = np.append(np.asarray(u), 1.0)  # The last one stands for no second amount.
    speed = np.asarray(p)[rate] * amounts[first] * amounts[second]
    du[changed] = np.add.reduceat((change * speed[reaction])[order], begins)


def jacobian(u, p, t):
    amounts, k = np.append(np.asarray(u), 1.0), np.asarray(p)[rate]
    by_first, by_second = change * (k * amounts[second])[reaction], change * (k * amounts[first])[reaction]
    return np.bincount(place, np.append(by_first, by_second[two]), len(rows))


def by_time(u, p, t):
    return np.zeros(len(u))
"""


def _sparse(name, rows, columns, values, shape):
    """A matrix in DiffSL. A zero in the last corner fixes its shape."""
    entries = {}
    for i, j, v in zip(rows.tolist(), columns.tolist(), values.tolist()):
        entries[i, j] = entries.get((i, j), 0.0) + v
    entries.setdefault((shape[0] - 1, shape[1] - 1), 0.0)
    return f"{name}_ij {{\n" + ",\n".join(f"({i}, {j}): {v!r}" for (i, j), v in sorted(entries.items())) + "\n}\n"


def network(name, times, jax=False):
    r = Reactions(name)
    model = Model(r.rhs, r.y0, r.parameters)
    return Case(name=name, model=model, parameters=r.parameters, times=times, size=1.0, c=lambda: c_code(model), rhs_jax=r.rhs_jax if jax else None, rhs_jax_terms=r.rhs_jax_terms if jax else None, diffsl=r.diffsl, sbml=r.sbml, python=r.python)
