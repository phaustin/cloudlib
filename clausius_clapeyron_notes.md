# Clausius-Clapeyron functions for cloudlib

Notes from a Claude Code session (2026-11-26) that turned the
Clausius-Clapeyron equation and its integral into Python and added them to
`cloudlib.thermo.clausius`.

## 1. The differential equation

$$
\frac{d e^*}{d T}=\frac{L_v e^*}{R_v T^2}
$$

First version:

```python
def dedT(T, e_star, Lv=2.5e6, Rv=461.5):
    return Lv * e_star / (Rv * T**2)
```

- At T = 300 K and e* ≈ 3530 Pa, de*/dT ≈ 212 Pa/K. That is about a 6% increase
  in e* per kelvin.
- The arguments are ordered `f(T, e)`, so the function can go straight into
  `scipy.integrate.solve_ivp`, or into `odeint` with `tfirst=True`.
- Pressure appears on both sides of the equation, so `dedT` returns the same
  pressure units it is given (Pa in gives Pa/K, hPa in gives hPa/K).

## 2. The definite integral about the reference point

With a latent heat that is linear in temperature,
$L_v(T) = L_{v0} + (c_{pv} - c_l)(T - T_0)$:

$$
\ln \frac{e^*}{6.107}=\frac{L_{v 0}-\left(c_{p v}-c_l\right) T_0}{R_v}\left(\frac{1}{T_0}-\frac{1}{T}\right)+\frac{c_{p v}-c_l}{R_v} \ln \frac{T}{T_0}
$$

- The 6.107 hPa reference value goes with T0 = 273.15 K (0 °C). At the true
  triple point, T0 = 273.16 K, the reference value is about 6.112 hPa
  (611.2 Pa).
- At 300 K, `esat` gives about 3530 Pa (35.3 hPa). Bolton's empirical formula
  gives about 35.4 hPa.

## 3. Refactor: shared constants in a dataclass

The constants T0, e0, Lv0, cpv, cl and Rv were moved into a frozen dataclass
that both functions take as an optional argument `c`. Because the class is
frozen, a single shared `DEFAULT` instance is safe to use as the default
argument. To change a value, make a new instance:

```python
triple = WaterConstants(T0=273.16, e0=611.2)
esat(300., c=triple)

import dataclasses
dataclasses.replace(DEFAULT, Lv0=2.5e6)
```

## 4. Switch e0 from hPa to Pa

`e0` changed from 6.107 hPa to 610.7 Pa, so `esat` now returns Pa. `dedT`
needed no code change, only its docstring.

## 5. Final code (`src/cloudlib/thermo/clausius.py`)

```python
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WaterConstants:
    T0: float = 273.15     # reference temperature (K)
    e0: float = 610.7      # saturation vapor pressure at T0 (Pa)
    Lv0: float = 2.501e6   # latent heat of vaporization at T0 (J/kg)
    cpv: float = 1870.0    # specific heat of water vapor, const. pressure (J/kg/K)
    cl: float = 4190.0     # specific heat of liquid water (J/kg/K)
    Rv: float = 461.5      # gas constant for water vapor (J/kg/K)


DEFAULT = WaterConstants()


def dedT(T, e_star, c=DEFAULT):
    """de*/dT = Lv0 e* / (Rv T**2), in Pa/K for e_star in Pa."""
    return c.Lv0 * e_star / (c.Rv * T**2)


def esat(T, c=DEFAULT):
    """Saturation vapor pressure (Pa) from integrated Clausius-Clapeyron."""
    T = np.asarray(T, dtype=float)
    dc = c.cpv - c.cl
    log_ratio = ((c.Lv0 - dc * c.T0) / c.Rv * (1.0 / c.T0 - 1.0 / T)
                 + dc / c.Rv * np.log(T / c.T0))
    return c.e0 * np.exp(log_ratio)
```

The module in the repo has full numpy-style docstrings and doctests.

Usage:

```python
from cloudlib.thermo.clausius import WaterConstants, dedT, esat

esat(300.)                 # ~3530 Pa
dedT(300., esat(300.))     # ~212 Pa/K
```

## 6. Adding the module to cloudlib

- **New module:** `src/cloudlib/thermo/clausius.py`. `thermfn.py` and the
  existing `constants` class were left untouched.
- **Tests:** `test_clausius_esat_and_dedT` in `tests/test_package.py` checks
  that:
  - `esat(273.15)` returns `e0`.
  - `esat` agrees with the empirical `find_esat` to within 0.5% from 250 to
    310 K. The largest gap is about 0.36%, at 310 K.
  - `dedT` matches a centered finite difference of `esat` at T0.
  - A custom `WaterConstants` instance works.
- **Docs:** a `clausius` automodule entry was added to `full_listing.md`.
- **Result:** all tests pass, including the module's doctests.

### Constant vs. temperature-dependent latent heat

`dedT` uses the constant `Lv0`, while `esat` integrates with Lv(T). The two are
consistent only at T0. At 300 K, Lv(T) ≈ 2.44e6 J/kg, about 2.5% below `Lv0`,
so `dedT(300, esat(300))` is about 2.5% larger than the true slope of `esat`.
For this reason, the finite-difference test is evaluated at T0. Passing
Lv(T) to `dedT` would make the two consistent at all temperatures.

### Two sets of constants

The default constants here differ slightly from the existing
`cloudlib.thermo.constants` class, whose `es0` is 6.112 hPa at the triple point
`Tp` = 273.16 K. Here, `e0` is 610.7 Pa at 273.15 K.

## 7. Saturation mixing ratio and its rate of change

$$
\begin{aligned}
w_s &= \epsilon \frac{e_s}{p} \\
\frac{d w_s}{d t} &=\epsilon \left [ \frac{1}{p} \frac{d e_s}{d T} \frac{d T}{d t} - \frac{e_s}{p^2} \frac{d p}{d t} \right ]
\end{aligned}
$$

These were added to `clausius.py`. They get e_s and de_s/dT from `esat` and
`dedT`, so the same `WaterConstants` instance controls all four functions.
ε (Rd/Rv = 0.622) is a keyword argument because it isn't in
`WaterConstants`.

```python
def ws(T, p, eps=0.622, c=DEFAULT):
    """Saturation mixing ratio (kg/kg), p in Pa."""
    return eps * esat(T, c) / p


def dws_dt(T, p, dTdt, dpdt, eps=0.622, c=DEFAULT):
    """dw_s/dt (kg/kg/s), dTdt in K/s, dpdt in Pa/s."""
    es = esat(T, c)
    return eps * (dedT(T, es, c) * dTdt / p - es * dpdt / p**2)
```

**Example:** a parcel at 300 K and 1000 hPa, rising at 1 m/s and cooling at
the dry adiabatic rate, so dT/dt = −9.8e-3 K/s and dp/dt = −ρgw ≈ −11.4 Pa/s:

```python
ws(300., 1e5)                       # 0.02195 kg/kg (~22 g/kg)
dws_dt(300., 1e5, -0.0098, -11.4)   # -1.045e-5 kg/kg/s
```

w_s drops by about 0.6 g/kg per minute. Cooling lowers w_s, and falling
pressure raises it partly back up. The cooling term wins.

Because `dws_dt` uses `dedT`, it carries the same constant-latent-heat
bias, about 2.5% at 300 K.

**Tests:** `test_clausius_ws_and_dws_dt` in `tests/test_package.py` checks
that:

- `ws` equals ε·e_s/p.
- At T0, `dws_dt` matches a centered finite difference of `ws` along a path
  where both temperature and pressure change.
- With temperature held fixed, `dws_dt` reduces to −w_s·(dp/dt)/p.

All 9 tests pass, including the doctests.
