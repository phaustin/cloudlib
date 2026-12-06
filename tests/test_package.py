import importlib.metadata
import importlib.resources as ir
import json

import numpy as np

import cloudlib
from cloudlib.thermo.thermfn import find_esat


def test_version():
    assert importlib.metadata.version("cloudlib")


def test_esat_at_freezing():
    # saturation vapour pressure at 273.15 K is about 611 Pa
    assert np.isclose(find_esat(273.15), 611.0, rtol=0.01)


def test_data_files_installed():
    data = ir.files("cloudlib") / "data"
    for name in ["dropgrow.json", "aero_nacl.json", "ammonium_sulphate.json"]:
        json.loads((data / name).read_text())
    for site in ["quillayute", "littlerock", "delrio"]:
        assert (data / site / "metadata.json").is_file()


def test_clausius_esat_and_dedT():
    from cloudlib.thermo.clausius import dedT, esat

    # reference point reproduces e0
    assert np.isclose(esat(273.15), 610.7)
    # agrees with the empirical find_esat to within 0.5% over 250-310 K
    T = np.linspace(250., 310., 13)
    assert np.allclose(esat(T), find_esat(T), rtol=5e-3)
    # dedT matches a centered finite difference of esat at Tc, where
    # Lv(T) = lv0 (elsewhere they differ because dedT uses constant lv0)
    h = 0.01
    fd = (esat(273.15 + h) - esat(273.15 - h)) / (2 * h)
    assert np.isclose(dedT(273.15, esat(273.15)), fd, rtol=1e-5)


def test_clausius_ws_and_dws_dt():
    from cloudlib.thermo.clausius import dws_dt, esat, ws

    assert np.isclose(ws(300., 1e5), 0.622 * esat(300.) / 1e5)
    # at T0 (where dedT is exact) dws_dt matches a finite difference of
    # ws along a path T(t) = T0 + dTdt*t, p(t) = p0 + dpdt*t
    T0, p0, dTdt, dpdt, h = 273.15, 8.e4, -0.0098, -11.4, 1.e-2
    fd = (ws(T0 + dTdt * h, p0 + dpdt * h)
          - ws(T0 - dTdt * h, p0 - dpdt * h)) / (2 * h)
    assert np.isclose(dws_dt(T0, p0, dTdt, dpdt), fd, rtol=1e-5)
    # pressure-only change: dws/dt = -ws * (dp/dt) / p
    assert np.isclose(dws_dt(300., 1e5, 0., -11.4), ws(300., 1e5) * 11.4 / 1e5)


def test_constants_frozen():
    import dataclasses

    import pytest

    from cloudlib.thermo.constants import constants

    c = constants()
    assert c.Tc == constants.Tc == 273.15
    assert np.isclose(c.delta, (1 - c.eps) / c.eps)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.Rd = 0.
    with pytest.raises(TypeError):
        constants(Rd=0.)
