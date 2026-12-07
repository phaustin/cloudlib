from dataclasses import dataclass


@dataclass(frozen=True, init=False)
class constants:
    """
    A class containing constants relevant to atmospheric science.

    Frozen and takes no arguments: values can't be set on an instance,
    and ``constants()`` always gives the values below. They can also be
    read from the class itself, e.g. ``constants.Rd``.

    References
    ----------

    Emanuel appendix 2

    """

    pa2hPa: float = 1.0e-2
    hPa2pa: float = 1.0e2
    Tp: float = 273.16
    # triple point in kelvin
    Tc: float = 273.15
    # 0 deg C in Kelvin
    eps: float = 0.622
    # Rd/Rv
    phi0: float = 9155.80612
    # lv0/Tp  (J/kg/K)
    es0: float = 6.112
    # saturation vapor pressure at Tp (hPa)
    e0: float = 610.7
    # saturation vapor pressure at Tc (Pa), reference value for clausius.esat
    p0: float = 1.0e5
    # Pa
    lv0: float = 2.501e6
    # latent heat of vaporization at Tc (J/kg)
    Rv: float = 461.50
    # J/kg/K
    Rd: float = 287.04
    # J/kg/K
    cpv: float = 1870.0
    # Heat capacity of water vapor (J/kg/K)
    cl: float = 4190.0
    # Heat capacity of liquid water (J/kg/K)
    cpd: float = 1005.7
    # Heat capacity of dry air (J/kg/K)
    delta: float = (1 - eps) / eps
    # Thompkins 2.33 for Tv
    g0: float = 9.8
    # m/s^2
    D: float = 2.36e-5
    # Diffusivity m^2/s^1
    # Note: fairly strong function of temperature
    #       and pressure -- this is at 100kPa, 10degC
    rhol: float = 1000.0
    # density of liquid water (kg/m^3)
