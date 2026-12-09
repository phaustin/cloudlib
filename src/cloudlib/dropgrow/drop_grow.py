"""
calculate the grow history of droplet categories in a constant velocity updraft
"""

import datetime
import json
from collections import OrderedDict as od
from types import SimpleNamespace
from typing import Protocol, cast

import numpy as np
import pandas as pd
from gen_utils.utils.helper_funs import find_centers
from matplotlib import pyplot as plt
from scipy.integrate import odeint

from .._typing import FloatArray
from ..thermo.constants import constants as c
from ..thermo.rootfinder import find_interval, fzero
from ..thermo.thermfn import find_esat, find_lv
from .aerolib import Aerosol, KoehlerFun, Parcel, create_koehler, lognormal


class CloudVars(Protocol):
    """
    Fields of cloud_tup read while integrating, e.g. the
    SimpleNamespace(**cloud_vars) built in __main__ below.
    """

    @property
    def ndist(self) -> FloatArray: ...  # droplet number in each bin (#/kg)
    @property
    def masses(self) -> FloatArray: ...  # aerosol mass in each bin (kg)
    @property
    def dry_radius(self) -> list[float]: ...  # dry aerosol radius (m)
    @property
    def koehler_fun(self) -> KoehlerFun: ...
    @property
    def rt(self) -> float: ...  # total water mixing ratio (kg/kg)
    @property
    def wvel(self) -> float: ...  # updraft velocity (m/s)


def find_diff(logr: float, S_target: float, m: float, koehler_fun: KoehlerFun) -> float:
    """
    zero function for rootfinder

    Parameters
    ----------

    logr: float
       log of radius
    S_target: float
          Satutation ratio to match
    m: float
      aerosol mass (kg)

    koehler_fun: function
       function that returns S as function of radius (m) and aerosol mass (kg)

    Returns
    -------

    Sdiff: float
       difference between target and guess
    """
    r = np.exp(logr)
    return S_target - koehler_fun(r, m)


def rlcalc(var_vec: FloatArray, cloud_tup: CloudVars, nvars: int = 3) -> float:
    """
    calculate the liquid water by integrating n(r)r**3

    Parameters
    ----------

    var_vec: vector(float)
           vector of values to be integrated
    cloud_tup: SimpleNamespace
        tuple of necessary coefficients

    nvars:  int
        number of bulk thermodynamic variables (i.e. number of variables
        that are not droplet radii

    """
    rl = cloud_tup.ndist * (var_vec[:-nvars] ** 3.0)
    rl = np.sum(rl)
    rl = rl * 4.0 / 3.0 * np.pi * c.rhol
    return rl


def Scalc(var_vec: FloatArray, cloud_tup: CloudVars) -> float:
    """
    calculate the environmental saturation using conservation
    of total water mixing ratio cloud_tup.rt and the current
    value of the liquid water mixing ratio rl

    Parameters
    ----------

    var_vec: vector(float)
        vector of values to be integrated

    cloud_tup: SimpleNamespace
           tuple of necessary coefficients

    Returns
    -------

    Sout: float
       environmental saturation

    """
    temp, press, _height = var_vec[-3:]
    rl = rlcalc(var_vec, cloud_tup)
    rv = cloud_tup.rt - rl
    e = rv * press / (c.eps + rv)
    Sout = e / find_esat(temp)
    return Sout


def find_derivs(
    var_vec: FloatArray, the_time: float, cloud_tup: CloudVars
) -> FloatArray:
    """
    calcuate derivatives of var_vec

    Parameters
    ----------

    var_vec: vector(float)
        vector of values to be integrated

    the_time: float
       timestep

    cloud_tup: SimpleNamespace
           tuple of necessary coefficients


    Returns
    -------

    deriv_vec: vector(float)
         derivatives of each of var_vec

    """
    # print('inside: ',var_vec)
    temp, press, _height = var_vec[-3:]
    numrads = len(var_vec) - 3
    dry_radius = cloud_tup.dry_radius
    rho = press / (c.Rd * temp)
    #
    # find the evironmental S by water balance
    #
    S = Scalc(var_vec, cloud_tup)
    deriv_vec = np.zeros_like(var_vec)
    # dropgrow notes equaton 18 (W&H p. 170)
    for i in range(numrads):
        m = cloud_tup.masses[i]
        var_vec[i] = max(var_vec[i], dry_radius[i])
        Seq = cloud_tup.koehler_fun(var_vec[i], m)
        rhovr = (Seq * find_esat(temp)) / (c.Rv * temp)
        rhovinf = S * find_esat(temp) / (c.Rv * temp)
        # day 25 drop_grow.pdf eqn. 18
        deriv_vec[i] = (c.D / (var_vec[i] * c.rhol)) * (rhovinf - rhovr)
    #
    # moist adiabat day 25 equation 21a
    #
    deriv_vec[-3] = (
        find_lv(temp) / c.cpd * rlderiv(var_vec, deriv_vec, cloud_tup)
        - c.g0 / c.cpd * cloud_tup.wvel
    )
    #
    # hydrostatic balance  dp/dt = -rho g dz/dt
    #
    deriv_vec[-2] = -1.0 * rho * c.g0 * cloud_tup.wvel
    #
    # how far up have we traveled?
    #
    deriv_vec[-1] = cloud_tup.wvel
    return deriv_vec


def rlderiv(
    var_vec: FloatArray, deriv_vec: FloatArray, cloud_tup: CloudVars, nvars: int = 3
) -> float:
    """
    calculate the time derivative of the liquid water content
    using drop_grow.pdf eqn 21b

    Parameters
    ----------

    var_vec: vector(float)
        vector of values to be integrated

    deriv_vec: vector(float)
         derivatives of each of var_vec members

    cloud_tup: SimpleNamespace
           tuple of input coefficients

    nvars:  int
        number of bulk thermodynamic variables (i.e. number of variables
        that are not droplet radii

    Returns
    -------

    drldt: float
         rate of change of rl
    """
    rlderiv = (var_vec[:-nvars]) ** 2.0
    rlderiv = cloud_tup.ndist * rlderiv
    rlderiv = rlderiv * deriv_vec[:-nvars]
    drldt = np.sum(rlderiv) * 4.0 * np.pi * c.rhol
    return drldt


if __name__ == "__main__":
    import importlib.resources as ir
    import pprint

    pp = pprint.PrettyPrinter(indent=4)
    with ir.open_text("cloudlib.data", "dropgrow.json") as f:
        input_dict = json.load(f)
    pp.pprint(input_dict)
    #
    # set the edges of the mass bins
    # 31 edges means we have 30 droplet bins
    #
    numrads = 30
    mass_vals = np.linspace(-20, -16, numrads + 1)
    mass_vals = 10**mass_vals
    mu = input_dict["aerosol"]["themean"]
    sigma = input_dict["aerosol"]["sd"]
    totmass = input_dict["aerosol"]["totmass"]
    mdist = totmass * lognormal(mass_vals, np.log(mu), np.log(sigma))
    mdist = find_centers(mdist) * np.diff(mass_vals)
    center_mass = find_centers(mass_vals)
    ndist = mdist / center_mass

    cloud_vars = od()
    cloud_vars["mdist"] = mdist
    cloud_vars["ndist"] = ndist
    cloud_vars["center_mass"] = center_mass

    aero = SimpleNamespace(**input_dict["aerosol"])
    parcel = SimpleNamespace(**input_dict["initial_conditions"])

    koehler_fun = create_koehler(cast(Aerosol, aero), cast(Parcel, parcel))

    S_target = parcel.Sinit
    logr_start = np.log(0.1e-6)

    initial_radius = []
    dry_radius = []
    for mass in center_mass:
        brackets = np.array(
            find_interval(find_diff, logr_start, S_target, mass, koehler_fun)
        )
        left_bracket, right_bracket = (
            np.exp(brackets) * 1.0e6
        )  # get brackets in microns for printing
        equil_rad = np.exp(fzero(find_diff, brackets, S_target, mass, koehler_fun))

        initial_radius.append(equil_rad)
        dry_rad = (mass / (4.0 / 3.0 * np.pi * aero.rhoaero)) ** (1.0 / 3.0)
        dry_radius.append(dry_rad)

        print("mass = {mass:6.3g} kg\n".format_map(locals()))
        print(
            f"equlibrium radius at S={S_target} is {equil_rad * 1.0e6:5.3f} microns\n"
        )

    cloud_vars["initial_radiius"] = initial_radius
    cloud_vars["dry_radius"] = dry_radius
    cloud_vars["masses"] = center_mass
    cloud_vars["koehler_fun"] = koehler_fun
    numrads = len(initial_radius)
    var_vec = np.empty(numrads + 3)
    for i in range(numrads):
        var_vec[i] = initial_radius[i]

    var_vec[-3] = parcel.Tinit
    var_vec[-2] = parcel.Pinit
    var_vec[-1] = parcel.Zinit

    cloud_tup = cast(CloudVars, SimpleNamespace(**cloud_vars))
    # calculate the total water (kg/kg)
    rl = rlcalc(var_vec, cloud_tup)
    e = parcel.Sinit * find_esat(parcel.Tinit)
    rv = c.eps * e / (parcel.Pinit - e)
    # save total water
    cloud_vars["rt"] = rv + rl
    cloud_vars["wvel"] = parcel.wvel

    cloud_tup = cast(CloudVars, SimpleNamespace(**cloud_vars))

    var_out = []
    time_out = []

    tinit = input_dict["integration"]["dt"]
    dt = input_dict["integration"]["dt"]
    tfin = input_dict["integration"]["tend"]

    t = np.arange(0, tfin, dt)
    sol = odeint(find_derivs, var_vec, t, args=(cloud_tup,))
    colnames = [f"r{item}" for item in range(30)]
    colnames.extend(["temp", "press", "z"])
    output = pd.DataFrame.from_records(sol, columns=colnames)

    plt.close("all")
    fig, ax = plt.subplots(1, 1)
    for i in colnames[:-3]:
        ax.plot(output[i] * 1.0e6, output["z"] * 1.0e-3, label=i)
        # ax.plot(i,'z',data=output)
    plt.show()

    if input_dict["dump_output"]:
        outfile_name = f"{input_dict['output_file']}.csv"
        with open(outfile_name, "w") as store:
            output.to_csv(store)

        metadata_name = f"{input_dict['output_file']}.json"
        date = datetime.datetime.now().strftime("%Y-%m-%d")
        with open(metadata_name, "w") as meta:
            history = f"file produced by drop_grow.py on {date}"
            print("history: ", history)
            input_dict["history"] = history
            json.dump(input_dict, meta, indent=4)
