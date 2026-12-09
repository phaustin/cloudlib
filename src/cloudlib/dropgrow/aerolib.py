"""
calculate lognormal aerosol mass/number distributions
"""

from collections.abc import Callable
from typing import Protocol, overload

import numpy as np

from .._typing import FloatArray, FloatOrArray
from ..thermo.constants import constants as c

# saturation ratio over a solution drop, as a function of
# radius r (m) and aerosol mass m (kg)
KoehlerFun = Callable[[float, float], float]


class Aerosol(Protocol):
    """
    Aerosol constants read by the Koehler functions, e.g. the
    SimpleNamespace(**input_dict["aerosol"]).
    """

    @property
    def Sigma(self) -> float: ...  # surface tension (N/m)
    @property
    def vanHoff(self) -> float: ...  # van 't Hoff factor
    @property
    def Ms(self) -> float: ...  # molecular weight of the solute (g/mol)
    @property
    def Mw(self) -> float: ...  # molecular weight of water (g/mol)


class Parcel(Protocol):
    """
    Parcel conditions read by the Koehler functions, e.g. the
    SimpleNamespace(**input_dict["initial_conditions"]).
    """

    @property
    def Tinit(self) -> float: ...  # temperature (K)


@overload
def lognormal(x: float, mu: float, sigma: float) -> float: ...
@overload
def lognormal(x: FloatOrArray, mu: float, sigma: float) -> FloatArray: ...
def lognormal(x: FloatOrArray, mu: float, sigma: float) -> FloatOrArray:
    """
    Calculate lognormal distribution for variable x

    parameters
    ----------
    x: vector (float)
      aerosol masses (kg)  (for example)

    mu: float
       log(mean mass)

    sigma: float
       log(standard deviation)

    returns
    -------

    out: vector (float)
        lognormal pdf, normalized to 1 (units: 1/[x], where [x] are the units of x)


    """
    out = (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(
        -((np.log(x) - mu) ** 2.0) / (2 * sigma**2.0)
    )
    return out


def create_koehler(aero: Aerosol, parcel: Parcel) -> KoehlerFun:
    """
    generate a koehler function for specific aerosol/parcel conditions

    Parameters
    ----------

    aero: SimpleNamespace
      constants used for the aerosol terms in the Koehler equation

    parcel: SimpleNamespace
          constants used for the thermodynmaic terms in the
          droplet growth/Koehler equations

    Returns
    -------

    find_S: function
          function to find saturation over curved solution


    """

    def find_S(r: float, m: float) -> float:
        """
        Parameters
        ----------
        r: float (m)
           drop radius
        m: float (kg)
           aerosol mass (kg)

        Returns
        -------

        Function to calculate saturation over the curved solution drop
        """
        #
        # reset negative radii to 0.001 micron
        #
        # if r < 0.:
        #     r = 1.e-9
        # use exact koehler equation
        #
        a = (2.0 * aero.Sigma) / (c.Rv * parcel.Tinit * c.rhol)  # curvature term
        ns = m * aero.vanHoff / aero.Ms
        nw = 4 / 3.0 * np.pi * r**3.0 * c.rhol / aero.Mw
        S = (nw / (ns + nw)) * np.exp(a / r)
        return S

    return find_S


def find_koehler_coeffs(aero: Aerosol, parcel: Parcel) -> tuple[float, float]:
    """

    Returns the a, b coefficients for the approximate Koehler eqn

    Parameters
    ----------

    aero: SimpleNamespace
      constants used for the aerosol terms in the Koehler equation

    parcel: SimpleNamespace
          constants used for the thermodynmaic terms in the
          droplet growth/Koehler equations

    Returns
    -------

    a: float
       coefficient for a/r term (m)

    b: float
       coefficient for b*m/r^3 term (m^3/kg)



    """
    a = (2.0 * aero.Sigma) / (c.Rv * parcel.Tinit * c.rhol)  # curvature term
    b = (aero.vanHoff * aero.Mw) / (
        (4.0 / 3.0) * np.pi * c.rhol * aero.Ms
    )  # solution term, no mass
    return a, b
