"""`np.interp` in a model: straight lines between the points of a table, as steps that the model has anyway."""
import numpy as np

from .symbols import _switches, noting


def interp(x, xp, fp, left=None, right=None, period=None):
    """As `np.interp`, for values that are not known yet: the first value, and then for each line how much of its rise lies below `x`.

    The solver stops at each point, as the slope changes there. If `x` is the time itself, the points are known before the solve. Another number chooses its
    line with `np.where`, and the solver finds where that changes. For an array of numbers, such as the cells of a grid, it does not stop: one of them passes
    a point all the time.
    """
    if left is not None or right is not None or period is not None:
        raise TypeError("np.interp in a model has no left, right or period: beyond the table, the first or the last value holds")
    xp, fp = (np.stack(v) if isinstance(v, (list, tuple)) and v else v for v in (xp, fp))
    if np.ndim(xp) != 1 or np.shape(xp) != np.shape(fp) or not np.size(xp):
        raise ValueError(f"np.interp needs as many values as points, each in one row, not the shapes {np.shape(xp)} and {np.shape(fp)}")
    if type(xp) is np.ndarray:
        _check(xp, fp)
    if np.size(xp) == 1:
        xp, fp = np.repeat(xp, 2), np.repeat(fp, 2)
    switches = _switches.get()
    if switches is not None and (np.ndim(x) or switches.add_table(x, xp)):
        with noting(None):
            return _lines(x, xp, fp)
    return _lines(x, xp, fp)


def _lines(x, xp, fp):
    x = np.expand_dims(x, -1) if np.ndim(x) else x
    begin, end = xp[:-1], xp[1:]
    # A line without a length, as at the end of a shorter table, is never between its ends.
    below = np.where(x < begin, 0.0, np.where(x < end, (x - begin) / (end - begin), 1.0))
    return fp[0] + (np.diff(fp) * below).sum(axis=-1)


def _check(xp, fp):
    """What can be seen of a table of numbers. Points that are parameters are looked at when the model is solved."""
    if (np.diff(xp) < 0).any() or not np.isfinite(xp).all():
        raise ValueError("the points of np.interp have to go up")
    same = np.flatnonzero(np.diff(xp) == 0)
    if type(fp) is np.ndarray and (fp[same] != fp[same + 1]).any():
        raise ValueError(f"np.interp has two values at {xp[same[0]]:g}: a jump is np.where(x < {xp[same[0]]:g}, before, after)")
