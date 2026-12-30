"""Experiments of the paper. Run a script from the main folder with `python -m experiments.<name>`.

Every process uses one BLAS thread. The variables have to be set before NumPy is imported.
"""
import os

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'
