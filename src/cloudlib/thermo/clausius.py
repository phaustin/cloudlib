"""
Clausius-Clapeyron equation and its integral for saturation vapor
pressure over liquid water.
"""

from typing import overload

import numpy as np
import numpy.typing as npt

from .._typing import FloatArray, FloatOrArray
from .constants import constants as c
from .thermfn import find_lv


@overload
def dedT(T: float) -> float: ...
@overload
def dedT(T: FloatOrArray) -> FloatArray: ...
def dedT(T: FloatOrArray) -> FloatOrArray:
    """
    Clausius-Clapeyron equation:

        de*/dT = Lv(T) e* / (Rv T**2)

    with the temperature-dependent latent heat

        Lv(T) = lv0 - (cl - cpv)(T - Tc)

    from thermfn.find_lv, the same Lv(T) that esat integrates, so dedT(T) is the
    exact derivative of esat.

    Parameters
    ----------
    T : float or array
        Temperature (K)


    Returns
    -------
    float or array
        de*/dT (Pa/K)

    Examples
    --------
    >>> round(float(dedT(300.)), 1)
    207.2
    """
    es = esat(T)
    deriv = find_lv(T) * es / (c.Rv * T**2)
    return deriv


@overload
def esat(T: float) -> float: ...
@overload
def esat(T: npt.ArrayLike) -> FloatArray: ...
def esat(T: npt.ArrayLike) -> FloatOrArray:
    """
    Saturation vapor pressure from the integrated Clausius-Clapeyron
    equation with Lv(T) = lv0 + (cpv - cl)(T - Tc):

        ln(e*/e0) = (lv0 - (cpv - cl) Tc)/Rv * (1/Tc - 1/T)
                    + (cpv - cl)/Rv * ln(T/Tc)

    Parameters
    ----------
    T : float or array
        Temperature (K)

    Returns
    -------
    float or array
        e* (Pa)

    Examples
    --------
    >>> round(float(esat(273.15)), 1)
    610.7
    """
    T = np.asarray(T, dtype=float)
    dc = c.cpv - c.cl
    log_ratio = (c.lv0 - dc * c.Tc) / c.Rv * (
        1.0 / c.Tc - 1.0 / T
    ) + dc / c.Rv * np.log(T / c.Tc)
    return c.e0 * np.exp(log_ratio)


@overload
def ws(T: float, p: float, eps: float = c.eps) -> float: ...
@overload
def ws(T: FloatOrArray, p: FloatOrArray, eps: float = c.eps) -> FloatArray: ...
def ws(T: FloatOrArray, p: FloatOrArray, eps: float = c.eps) -> FloatOrArray:
    """
    Saturation mixing ratio:

        w_s = eps * e_s / p

    Parameters
    ----------
    T : float or array
        Temperature (K)
    p : float or array
        Pressure (Pa)
    eps : float
        Rd/Rv, default constants.eps

    Returns
    -------
    float or array
        w_s (kg/kg)

    Examples
    --------
    >>> round(float(ws(300., 1e5)), 5)
    0.02195
    """
    return eps * esat(T) / p


@overload
def dws_dt(
    T: float, p: float, dTdt: float, dpdt: float, eps: float = c.eps
) -> float: ...
@overload
def dws_dt(
    T: FloatOrArray,
    p: FloatOrArray,
    dTdt: FloatOrArray,
    dpdt: FloatOrArray,
    eps: float = c.eps,
) -> FloatArray: ...
def dws_dt(
    T: FloatOrArray,
    p: FloatOrArray,
    dTdt: FloatOrArray,
    dpdt: FloatOrArray,
    eps: float = c.eps,
) -> FloatOrArray:
    """
    Time rate of change of the saturation mixing ratio:

        dw_s/dt = eps * [ (1/p) (de_s/dT) (dT/dt) - (e_s/p**2) (dp/dt) ]

    de_s/dT comes from dedT, which uses the temperature-dependent latent
    heat Lv(T) = lv0 + (cpv - cl)(T - Tc).

    Parameters
    ----------
    T : float or array
        Temperature (K)
    p : float or array
        Pressure (Pa)
    dTdt : float or array
        Rate of temperature change (K/s)
    dpdt : float or array
        Rate of pressure change (Pa/s)
    eps : float
        Rd/Rv, default constants.eps

    Returns
    -------
    float or array
        dw_s/dt (kg/kg/s)

    Examples
    --------
    Parcel at 300 K, 1000 hPa, rising at 1 m/s and cooling dry adiabatically:

    >>> print(f"{float(dws_dt(300., 1e5, -0.0098, -11.4)):.3e}")
    -1.013e-05
    """
    es = esat(T)
    return eps * (dedT(T) * dTdt / p - es * dpdt / p**2)
