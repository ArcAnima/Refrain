"""The training slot map shared by execution, reference caching and the figures.

Slots are indexed in the original 40-call schedule. A slot + 40 denotes the
third visit. It selects a different visit code, not a new block of weights.
"""
from functools import lru_cache

INSERTED = (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
KEPT = tuple(i for i in range(40) if i not in INSERTED)
ORIGINAL = tuple(KEPT.index(i - 1 if i in INSERTED else i) for i in range(40))
CENTRAL = tuple(range(20)) + tuple(range(8, 28))
CENTRAL_REPEAT = tuple(range(20, 32))


@lru_cache(maxsize=6, typed=True)
def slots(central, depth):
    """Return logical slots in execution order, without renumbering trained weights."""
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("Depth must be 1, 2 or 3.")
    if central:
        middle = CENTRAL_REPEAT if depth >= 2 else ()
        third = tuple(i + 40 for i in CENTRAL_REPEAT) if depth == 3 else ()
        return tuple(range(20)) + middle + third + tuple(range(32, 40))
    return tuple(
        step
        for i in range(40)
        for step in ((i,) if i not in INSERTED else (i, i + 40)[:depth - 1])
    )


def reads_reference(slot, mode, role):
    """Mixed style starts at logical slot 14. Pure Style participates throughout."""
    return role != "style" or mode not in ("mix", "duo") or slot % 40 >= 14


def split_region(slot, scope):
    return scope == "All blocks" or (scope == "Middle blocks" and 8 <= slot % 40 < 32)
