# Local test and build of the conda package, also run on Linux, macOS and
# Windows by .github/workflows/conda-build.yml.  There is nothing to compile:
# meson just drives pytest and rattler-build, using the tools in the pixi
# environment.
#
#   pixi run build-conda                 # tests, then the conda package
#   pixi run build-conda-dev             # same, on a commit without a tag
#
# or, inside "pixi shell":
#   meson setup builddir                 # once
#   meson test -C builddir               # pytest only
#   meson compile -C builddir conda      # conda package only, into output/
project('cloudlib', meson_version: '>=1.1.0')

# the python running meson, i.e. the one in the pixi environment
python = import('python').find_installation()
rattler_build = find_program('rattler-build')

test(
  'pytest',
  python,
  args: ['-m', 'pytest'],
  workdir: meson.project_source_root(),
  timeout: 600,
)

# Not part of the default "meson compile", because it is slow.  It removes the
# old output/ first, so output/noarch/*.conda is only ever the new package.
run_target(
  'conda',
  command: [
    python,
    files('recipe/build_conda.py'),
    rattler_build,
    meson.project_source_root(),
  ],
)
