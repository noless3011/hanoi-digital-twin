"""Hanoi traffic digital twin, Python side: measurement from video and simulation trajectories
(twin/measure). The simulator itself is the C++ program in twin/src (docs/twin.md).

Parallel runs use one process per core, so numeric libraries are kept to one thread each.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
