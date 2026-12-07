"""
Type aliases shared across cloudlib.

FloatArray
    A numpy array of float64.

FloatOrArray
    A float or a float64 array.

Functions that work elementwise are typed with two overloads:

    @overload
    def find_rsat(temp: float, press: float) -> float: ...
    @overload
    def find_rsat(temp: FloatOrArray, press: FloatOrArray) -> FloatArray: ...

so all-float arguments give a float, and any array argument (numpy
broadcasts floats against arrays) gives an array.  Use
np.asarray(..., dtype=float) to pass a list.
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

FloatOrArray = float | FloatArray
