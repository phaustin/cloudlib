#! /bin/bash -v
pixi exec -c eoas_ubc -c conda-forge --spec cloudlib=0.2.0 python -c "import cloudlib, importlib.metadata as m; print(m.version('cloudlib'))"
