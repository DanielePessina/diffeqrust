"""C code for grids: the equations of one cell, written once, in a loop over all cells.

A cell has a few states, and reads itself and some neighbours. Its derivatives come from the same formulas, with SymEngine.
"""
import numpy as np
import symengine as se

from diffeqrust.formulas import Derivatives

from .formulas import _array, tables, text

# Cells whose neighbours lie at the usual distance read them directly. The others, at the walls, look them up in `near`.
FRAME = """
#define EACH_CELL(BODY) \\
    for (int r = 0; r < RUNS; r++) { \\
        if (usual[r]) for (int i = runs[r]; i < runs[r + 1]; i++) { const double u[] = {USUAL}; BODY; } \\
        else for (int i = runs[r]; i < runs[r + 1]; i++) { double u[NEAR]; for (int k = 0; k < NEAR; k++) u[k] = y[near[NEAR * i + k]]; BODY; } \\
    }
#define GIVEN double t, const double *restrict y, const double *restrict p

void model_start(const double *p, double *y) { memcpy(y, start, sizeof start); }
void model_start_dp(const double *p, double *dy) { memset(dy, 0, sizeof(double) * STATES * PARAMETERS); }
void model_dfdt(double t, const double *y, const double *p, double *dt) { memset(dt, 0, sizeof(double) * STATES); }
void model_jac(GIVEN, double *restrict values) {
    memset(values, 0, sizeof(double) * JAC_ENTRIES);
    EACH_CELL(double d[JAC_TERMS]; cell_jac(i, u, p, d); for (int k = 0; k < JAC_TERMS; k++) values[jac_at[JAC_TERMS * i + k]] += d[k])
}
void model_dfdp(GIVEN, double *restrict values) {
    memset(values, 0, sizeof(double) * DFDP_ENTRIES);
    EACH_CELL(double d[DFDP_TERMS]; cell_dfdp(i, u, p, d); for (int k = 0; k < DFDP_TERMS; k++) values[dfdp_at[DFDP_TERMS * i + k]] += d[k])
}
void model_jtv(GIVEN, const double *restrict v, double *restrict out) {
    memset(out, 0, sizeof(double) * STATES);
    EACH_CELL(double d[NEAR]; cell_jtv(i, u, p, v + EACH * i, d); for (int k = 0; k < NEAR; k++) out[near[NEAR * i + k]] += d[k])
}
void model_ptv(GIVEN, const double *restrict v, double *restrict out) {
    memset(out, 0, sizeof(double) * PARAMETERS);
    EACH_CELL(double d[PARAMETERS]; cell_ptv(i, u, p, v + EACH * i, d); for (int k = 0; k < PARAMETERS; k++) out[k] += d[k])
}
"""
RHS = """void model_rhs(GIVEN, double *restrict dy) {
    for (int i = EACH * CELLS; i < STATES; i++) dy[i] = 0;
    EACH_CELL(cell_rhs(i, u, p, dy + EACH * i))
}
"""


def _pattern(rows, columns, height, width, diagonal=False):
    """The pattern of a matrix with these entries, some of them several times: the starts of its columns, its rows, and the place of each entry."""
    keys = columns.astype(np.int64) * height + rows
    all, at = np.unique(np.concatenate([keys, np.arange(height) * (height + 1)] if diagonal else [keys]), return_inverse=True)
    return np.searchsorted(all, np.arange(width + 1) * height), all % height, at.ravel()[:len(keys)]


def grid_code(cell, near, constants, parameters, start, balanced=(), rhs=RHS):
    """All of model.h for a grid.

    cell        `cell(u, c, p)` gives the right sides of a cell's states, from the states that it reads, its constants and the parameters.
    near        For each cell, the numbers of the states that it reads.
    constants   Those that differ between cells, one row for each constant.
    start       The first state. States behind those of the cells stay as they are.
    balanced    Which states of a cell have no derivative.
    rhs         C code for the right side, where that is faster than the loop over cells.
    """
    cells, reads = near.shape
    u, c, p, v = ([se.Symbol(f"{letter}{k}") for k in range(size)] for letter, size in (("u", reads), ("c", len(constants)), ("p", parameters), ("v", 4)))
    f = [se.sympify(e) for e in cell(u, c, p)]
    each, n = len(f), len(start)
    names = {s: f"{s.name[0]}[{s.name[1:]}]" for s in u + p + v} | {s: f"c{k}[i]" for k, s in enumerate(c)}

    def function(name, formulas, extra=""):
        found, left = se.cse(formulas)
        own = names | {s: str(s) for s, _ in found}
        lines = [f"    double {s} = {text(e, own)};" for s, e in found] + [f"    out[{k}] = {text(e, own)};" for k, e in enumerate(left)]
        return f"static inline void cell_{name}(int i, const double *restrict u, const double *restrict p, {extra}double *restrict out) {{\n" + "\n".join(lines) + "\n}\n"

    def terms(by):
        starts, rows, values = Derivatives(by).sparse(f)
        return np.asarray(rows, int), np.repeat(np.arange(len(by)), np.diff(np.asarray(starts, int))), list(values)

    rows, columns, jac = terms(u)
    p_rows, p_columns, dfdp = terms(p)
    first = each * np.arange(cells)[:, None]
    starts, all_rows, jac_at = _pattern((first + rows).ravel(), near[:, columns].ravel(), n, n, diagonal=True)
    p_starts, all_p_rows, dfdp_at = _pattern((first + p_rows).ravel(), np.tile(p_columns, cells), n, parameters)
    back = lambda rows, columns, values, size: [se.Add(*(e * v[i] for i, j, e in zip(rows, columns, values) if j == k)) for k in range(size)]

    distance = near - first
    kinds, count = np.unique(distance, axis=0, return_counts=True)
    is_usual = (distance == kinds[count.argmax()]).all(axis=1)
    runs = np.r_[0, np.flatnonzero(np.diff(is_usual)) + 1, cells]
    mass = np.ones(n)
    for s in balanced:
        mass[s:each * cells:each] = 0
    sizes = {"STATES": n, "PARAMETERS": parameters, "CELLS": cells, "EACH": each, "NEAR": reads, "RUNS": len(runs) - 1, "JAC_TERMS": len(jac), "DFDP_TERMS": len(dfdp),
             "JAC_ENTRIES": len(all_rows), "DFDP_ENTRIES": len(all_p_rows), "USUAL": ", ".join(f"y[EACH * i + ({d})]" for d in kinds[count.argmax()])}
    return ("".join(f"#define {name} {size}\n" for name, size in sizes.items()) + tables(n, parameters, (starts, all_rows), (p_starts, all_p_rows), mass)
            + _array("start", start, "double") + _array("near", near.ravel()) + _array("runs", runs) + _array("usual", is_usual[runs[:-1]].astype(int))
            + _array("jac_at", jac_at) + _array("dfdp_at", dfdp_at) + "".join(_array(f"c{k}", row, "double") for k, row in enumerate(constants))
            + function("rhs", f) + function("jac", jac) + function("dfdp", dfdp)
            + function("jtv", back(rows, columns, jac, reads), "const double *restrict v, ") + function("ptv", back(p_rows, p_columns, dfdp, parameters), "const double *restrict v, ")
            + FRAME + rhs)


def around(side, mirror=False):
    """The numbers of the four cells around each cell of a square grid, as rows of `side * side`. Behind a wall is the other side, or a mirror."""
    i, j = np.divmod(np.arange(side * side), side)
    def at(k):
        return np.abs((side - 1) - np.abs((side - 1) - k)) if mirror else k % side
    return np.array([at(i - 1) * side + j, at(i + 1) * side + j, i * side + at(j - 1), i * side + at(j + 1)])
