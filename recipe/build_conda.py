"""Build the conda package into a fresh output/ (run by meson.build).

usage: build_conda.py RATTLER_BUILD SOURCE_ROOT

The package gets its version from recipe.yaml, so stop unless HEAD has the
matching v* tag.  Set BUILD_UNTAGGED=1 (pixi run build-conda-dev) to skip
that check for a test build.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from gen_utils.utils.sync_recipe_version import get_recipe_version, git


def check_version(root: Path) -> None:
    """Exit with a message unless a tag on HEAD matches the recipe version."""
    recipe = root / "recipe" / "recipe.yaml"
    version = get_recipe_version(recipe.read_text(encoding="utf-8"))
    if os.environ.get("BUILD_UNTAGGED") == "1":
        print(
            f"test build, labelled {version} without checking the tag: not a release",
            flush=True,
        )
        return
    tags = git("tag", "--points-at", "HEAD", "--list", "v*", cwd=root).split()
    if f"v{version}" not in tags:
        sys.exit(
            f"error: the recipe version is {version}, but the v* tags on this "
            f"commit are: {', '.join(tags) or 'none'}\n"
            "For a release: sync_recipe_version --tag vX.Y.Z, commit, "
            "git tag vX.Y.Z, then build.\n"
            "For a test build: pixi run build-conda-dev"
        )
    if git("status", "--porcelain", "--untracked-files=no", cwd=root):
        print(f"warning: uncommitted changes will be built into {version}", flush=True)


rattler_build, root = sys.argv[1], Path(sys.argv[2])
check_version(root)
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
