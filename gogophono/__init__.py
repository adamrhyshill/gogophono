import os

# Cap BLAS threads before numpy/scipy are imported. OpenBLAS otherwise starts
# one thread per core when it loads (64+ on an HPC login node), which can hit
# the node's per-user thread limit and hang the import. gogophono's own numpy
# work is light; heavy runs go through job scripts, which set these themselves.
# setdefault keeps any value the user has already exported.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
del _var
