"""Order and groups of rows are the same as NumPy's, which ordering.py is a quicker way to."""
import numpy as np
import pytest

from diffeqrust.compile.ordering import Known, distinct, groups_of, kinds_of, order_of, starts_of

RANDOM = np.random.default_rng(1)
COLUMNS = {"none": np.empty(0, np.int64), "one": np.array([7]), "in order": np.arange(1000), "alike": np.full(50, 3), "few": RANDOM.integers(0, 5, 1000),
           "many": RANDOM.integers(0, 300_000, 200_000), "last bits alike": RANDOM.integers(0, 9, 5000) << 16, "large": RANDOM.integers(0, 1 << 50, 5000)}


@pytest.mark.parametrize("column", COLUMNS.values(), ids=COLUMNS)
def test_the_same_as_numpy(column):
    np.testing.assert_array_equal(order_of(column), np.argsort(column, kind="stable"))
    np.testing.assert_array_equal(distinct(column), np.unique(column))
    for ours, numpy in zip(kinds_of(column), np.unique(column, return_inverse=True)):
        np.testing.assert_array_equal(ours, numpy)
    for ours, kind in zip(groups_of(column), np.unique(column), strict=True) if len(column) else []:
        np.testing.assert_array_equal(ours, np.flatnonzero(column == kind))


def test_where_the_members_of_each_owner_begin():
    np.testing.assert_array_equal(starts_of(np.array([0, 0, 2, 2, 2]), 4), [0, 2, 2, 5, 5])


def test_columns_that_agree_in_a_few_rows_are_told_apart():
    known, column = Known(), np.arange(1000)
    other = column.copy()
    other[1] = 5  # None of the few that are compared first.
    known.add("x", column, "first")
    assert known.find("x", column.copy()) == "first"
    assert known.find("x", other) is None and known.find("stored", column) is None
