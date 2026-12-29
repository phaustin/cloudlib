# cloudlib

Python code for atmospheric thermodynamics, soundings, skew-T diagrams and
droplet growth, written for the UBC course ATSC 405.

| Module                         | What it does                                                        |
|--------------------------------|---------------------------------------------------------------------|
| `cloudlib.thermo.thermfn`      | Vapor pressure, mixing ratio, potential temperatures, LCL, moist adiabats, buoyancy |
| `cloudlib.thermo.clausius`     | Clausius-Clapeyron equation and its integral                        |
| `cloudlib.thermo.constants`    | Physical constants for atmospheric science                          |
| `cloudlib.thermo.rootfinder`   | Bracket and find the root of a function                             |
| `cloudlib.soundings.wyominglib` | Download soundings from the University of Wyoming site and read them into pandas dataframes |
| `cloudlib.skewT.skewlib`       | Skew-T ln P diagram with dry adiabats                               |
| `cloudlib.skewT.fullskew`      | Skew-T ln P diagram that adds saturation mixing ratio and θes lines |
| `cloudlib.dropgrow.aerolib`    | Lognormal aerosol distributions and Köhler functions                |
| `cloudlib.dropgrow.drop_grow`  | Growth of droplet categories in a constant velocity updraft         |

The package also installs sample soundings for Quillayute, Little Rock and
Del Rio, and the aerosol and droplet growth input files, in `cloudlib/data`.

## Installation

Add cloudlib to a [pixi](https://pixi.sh) project:

```bash
pixi workspace channel add conda-forge eoas_ubc
pixi add cloudlib
```

or to a conda environment:

```bash
conda install -c eoas_ubc -c conda-forge cloudlib
```

Both channels are needed: cloudlib and its dependency
[gen_utils](https://github.com/phaustin/gen_utils) are on `eoas_ubc`, and
everything else is on `conda-forge`. The package is `noarch: python`, for
Python 3.10 or later.

## Examples

Temperatures are in K, pressures in Pa and mixing ratios in kg/kg. Many of
the functions accept either floats or numpy arrays.

```python
import numpy as np
from cloudlib.thermo.thermfn import find_esat, find_lcl, find_rsat, find_theta

find_esat(np.array([273.15, 293.15]))  # saturation vapor pressure: 611, 2337 Pa
find_rsat(293.15, 9.0e4)  # saturation mixing ratio: 0.0166 kg/kg
find_theta(293.15, 9.0e4)  # potential temperature: 302.1 K
Tlcl, plcl = find_lcl(283.15, 293.15, 9.0e4)  # (Td, T, p) -> 280.9 K, 77505 Pa
```

Read the sample Little Rock soundings into dataframes, keyed by
(year, month, day, hour) in UTC:

```python
import importlib.resources as ir
from cloudlib.soundings.wyominglib import read_soundings

soundings = read_soundings(ir.files("cloudlib") / "data" / "littlerock")
df = soundings["sounding_dict"][(2012, 7, 1, 0)]
```

`write_soundings` in the same module downloads new soundings into a folder,
replacing that folder if it already exists.

Draw a skew-T diagram:

```python
import matplotlib.pyplot as plt
from cloudlib.skewT.fullskew import makeSkewWet

fig, ax = plt.subplots(figsize=(8, 8))
ax, skew = makeSkewWet(ax)
```

## Building the conda package

The build runs locally. You need [pixi](https://pixi.sh), which installs
everything else:

```bash
pixi run test            # run the tests
pixi run build-conda     # run the tests, then build and test the conda package
pixi run build-conda-dev # the same, for a commit without a release tag
```

The new package is `output/noarch/cloudlib-<version>-<hash>_0.conda`. Each
build deletes the old `output/` folder first.

`build-conda` stops unless the current commit has the `v*` tag that matches the
version in `recipe/recipe.yaml`, so a package can't be built with an old version
number. For a test build of any other commit, use `build-conda-dev`. That
package still carries the recipe's version, so don't upload it.

These tasks are driven by [Meson](https://mesonbuild.com) (see `meson.build`),
which runs pytest and then rattler-build with `recipe/recipe.yaml`. To run the
steps separately, from inside `pixi shell`:

```bash
meson setup builddir              # once
meson test -C builddir            # pytest
meson compile -C builddir conda   # the conda package; set BUILD_UNTAGGED=1 to skip the tag check
```

### Checking Linux and Windows

A local build only tests the machine it runs on. To run the same build on
Linux, macOS and Windows, push your branch and start the GitHub Actions
workflow by hand; it never runs on its own:

```bash
gh workflow run conda-build.yml --ref BRANCH
```

The workflow stops with an error if `pixi.lock` is out of date, so run
`pixi lock` and commit the result after changing the dependencies in
`pyproject.toml`.

### Releasing a new version

The package version comes from `recipe/recipe.yaml`, not from the git tag, so
update the recipe before you commit and tag. For example, for 0.3.0:

```bash
pixi run sync_recipe_version --tag v0.3.0
git commit -am "Set recipe version to 0.3.0"
git tag v0.3.0                    # only after the commit has succeeded
pixi run build-conda
git push origin main v0.3.0
ana org upload output/noarch/*.conda
```

The last step uploads to the anaconda.org account you are logged in to; check
it with `ana whoami`.

## License

BSD-3-Clause; see [LICENSE](LICENSE).
