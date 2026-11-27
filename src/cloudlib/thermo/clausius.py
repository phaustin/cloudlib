"""
Clausius-Clapeyron equation and its integral for saturation vapor
pressure over liquid water.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaterConstants:
    """
    Thermodynamic constants for water (SI units).

    Frozen, so a single instance can be shared safely. To change a value,
    make a new instance, e.g. ``WaterConstants(T0=273.16, e0=611.2)``
    or ``dataclasses.replace(DEFAULT, Lv0=2.5e6)``.

    Attributes
    ----------
    T0 : float
        Reference temperature (K)
    e0 : float
        Saturation vapor pressure at T0 (Pa)
    Lv0 : float
        Latent heat of vaporization at T0 (J/kg)
    cpv : float
        Specific heat of water vapor at constant pressure (J/kg/K)
    cl : float
        Specific heat of liquid water (J/kg/K)
    Rv : float
        Gas constant for water vapor (J/kg/K)
    """
    T0: float = 273.15
    e0: float = 610.7
    Lv0: float = 2.501e6
    cpv: float = 1870.0
    cl: float = 4190.0
    Rv: float = 461.5


DEFAULT = WaterConstants()


def dedT(T, e_star, c=DEFAULT):
    """
    Clausius-Clapeyron equation:

        de*/dT = Lv e* / (Rv T**2)

    Uses the constant latent heat c.Lv0.

    Parameters
    ----------
    T : float or array
        Temperature (K)
    e_star : float or array
        Saturation vapor pressure (Pa)
    c : WaterConstants
        Constants to use, default DEFAULT

    Returns
    -------
    float or array
        de*/dT (Pa/K)

    Examples
    --------
    >>> round(float(dedT(300., 3530.)), 1)
    212.6
    """
    return c.Lv0 * e_star / (c.Rv * T**2)


def esat(T, c=DEFAULT):
    """
    Saturation vapor pressure from the integrated Clausius-Clapeyron
    equation with Lv(T) = Lv0 + (cpv - cl)(T - T0):

        ln(e*/e0) = (Lv0 - (cpv - cl) T0)/Rv * (1/T0 - 1/T)
                    + (cpv - cl)/Rv * ln(T/T0)

    Parameters
    ----------
    T : float or array
        Temperature (K)
    c : WaterConstants
        Constants to use, default DEFAULT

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
    log_ratio = ((c.Lv0 - dc * c.T0) / c.Rv * (1.0 / c.T0 - 1.0 / T)
                 + dc / c.Rv * np.log(T / c.T0))
    return c.e0 * np.exp(log_ratio)


def ws(T, p, eps=0.622, c=DEFAULT):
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
        Rd/Rv, default 0.622
    c : WaterConstants
        Constants passed to esat, default DEFAULT

    Returns
    -------
    float or array
        w_s (kg/kg)

    Examples
    --------
    >>> round(float(ws(300., 1e5)), 5)
    0.02195
    """
    return eps * esat(T, c) / p


def dws_dt(T, p, dTdt, dpdt, eps=0.622, c=DEFAULT):
    """
    Time rate of change of the saturation mixing ratio:

        dw_s/dt = eps * [ (1/p) (de_s/dT) (dT/dt) - (e_s/p**2) (dp/dt) ]

    de_s/dT comes from dedT, which uses the constant latent heat c.Lv0.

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
        Rd/Rv, default 0.622
    c : WaterConstants
        Constants passed to esat and dedT, default DEFAULT

    Returns
    -------
    float or array
        dw_s/dt (kg/kg/s)

    Examples
    --------
    Parcel at 300 K, 1000 hPa, rising at 1 m/s and cooling dry adiabatically:

    >>> print(f"{float(dws_dt(300., 1e5, -0.0098, -11.4)):.3e}")
    -1.045e-05
    """
    es = esat(T, c)
    return eps * (dedT(T, es, c) * dTdt / p - es * dpdt / p**2)
