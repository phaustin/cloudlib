import numpy as np

from .._typing import FloatArray


def nudge(Vec: FloatArray) -> FloatArray:
    """

    Returns an array with the same entires as Vec (1D array), except
    all entries that are equal (within a tolerance) are "nudged" (one of the
    entires is increased by a percentage).

    Tests
    - - - -
    >>> p = np.array([1.,1.,2.,3.,3.,4.])
    >>> pnew = nudge(p)
    >>> ptest = np.array([1, 1.001, 2, 3, 3.003, 4])
    >>> bool(np.all(abs(ptest - pnew) < 1.e-8))
    True

    The input is not modified, and a repeat at the start is nudged:

    >>> p
    array([1., 1., 2., 3., 3., 4.])
    >>> nudge(np.array([1., 1., 2.]))
    array([1.   , 1.001, 2.   ])

    """

    newVec = Vec.copy()
    (hit,) = np.where(np.abs(np.diff(Vec)) < 1.0e-8)
    if hit.size > 0:
        newVec[hit + 1] = Vec[hit] + 1.0e-3 * Vec[hit]
    return newVec


def _test() -> None:
    import doctest

    doctest.testmod()


if __name__ == "__main__":
    _test()
