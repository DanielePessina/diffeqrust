"""The tests compile everything themselves: no code from an earlier version, and nothing left behind.
To test with saved code: DIFFEQRUST_CACHE=/tmp/saved pytest, twice.
To test all models with loops, also the small ones: LOOPS=1 pytest. What goes the other way is written to the file that LOOPS_LOG names."""
import os

import pytest

os.environ.setdefault("DIFFEQRUST_CACHE", "off")


@pytest.fixture(autouse=True)
def _nothing_in_memory():
    """Nor does a test find the code of another one."""
    from diffeqrust import cache
    cache.recent.clear()


if os.environ.get("LOOPS"):
    from diffeqrust.compile import ways

    ways.SMALL = ways.ALIKE = 0
    read, by_symbols = ways.read, ways.BySymbols

    def with_loops(compile, *args):
        def noted(levels):
            import sys
            if os.environ.get("LOOPS_LOG"):
                why = sys._getframe(2).f_locals.get("why")
                with open(os.environ["LOOPS_LOG"], "a") as file:
                    file.write(f"{os.environ.get('PYTEST_CURRENT_TEST')}: {type(why).__name__}: {why}\n")
            return by_symbols(levels)

        ways.BySymbols = noted
        return read("auto", *args)

    ways.read = with_loops

    def pytest_collection_modifyitems(items):
        """These are about the choice between the ways, and there is none here."""
        choice = "test_another_model_or_option_is_compiled[other2]", "test_a_long_recurrence", "test_small_models_have_no_loops", "test_a_choice_of_the_user"
        for item in items:
            if item.name.startswith(choice):
                item.add_marker(pytest.mark.skip(reason="every model has loops here"))
