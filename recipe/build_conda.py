"""Build the conda package into a fresh output/ (run by meson.build).

usage: build_conda.py RATTLER_BUILD SOURCE_ROOT
"""

import shutil
import subprocess
import sys
from pathlib import Path

rattler_build, root = sys.argv[1], Path(sys.argv[2])
output = root / "output"
if output.exists():
    shutil.rmtree(output)
sys.exit(
    subprocess.call(
        [
            rattler_build,
            "build",
            "--recipe",
            str(root / "recipe" / "recipe.yaml"),
            "--output-dir",
            str(output),
            # gen_utils, a run dependency, is only on eoas_ubc
            "--channel",
            "conda-forge",
            "--channel",
            "eoas_ubc",
        ],
        cwd=root,
    )
)
