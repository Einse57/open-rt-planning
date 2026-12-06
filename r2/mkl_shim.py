"""Runtime shim: route pyRadPlan physical-dose products through oneMKL (sparse_dot_mkl).
Monkeypatch only; nothing in site-packages is edited. Call enable()."""
import numpy as np, scipy.sparse as sp
import sparse_dot_mkl as sdm
from pyRadPlan.quantities._dose import Dose
from pyRadPlan.quantities._base import FluenceDependentQuantity
_cache = {}
def _mats(A):
    k = id(A)
    if k not in _cache:
        A64 = sp.csr_matrix(A, dtype=np.float64)          # forward: CSR
        At64 = sp.csr_matrix(sp.csc_matrix(A, dtype=np.float64).T)  # backward: CSR of A^T
        for M in (A64, At64):
            M.indices = M.indices.astype(np.int32); M.indptr = M.indptr.astype(np.int32)
        _cache[k] = (A, A64, At64)                          # keep A alive so id stays unique
    return _cache[k][1], _cache[k][2]
_orig_fwd = Dose._compute_quantity_single_scenario
_orig_bp = FluenceDependentQuantity._backproject
def _fwd(self, scenario_index):
    A = self._dij.physical_dose.flat[scenario_index]; w = self._w_cache
    if sp.issparse(A) and isinstance(w, np.ndarray):
        A64, _ = _mats(A)
        return self.array_backend.asarray(sdm.dot_product_mkl(A64, np.ascontiguousarray(w, dtype=np.float64)), copy=False)
    return _orig_fwd(self, scenario_index)
def _bp(self, matrix, d):
    if sp.issparse(matrix) and isinstance(d, np.ndarray):
        _, At64 = _mats(matrix)
        dd = np.asarray(d, dtype=np.float64)
        if dd.ndim == 1:
            out = sdm.dot_product_mkl(At64, dd)
        else:   # (k, voxels) @ A  ->  (A^T @ d^T)^T
            out = sdm.dot_product_mkl(At64, np.ascontiguousarray(dd.T)).T
        return self.array_backend.asarray(out, copy=False)
    return _orig_bp(self, matrix, d)
def enable():
    Dose._compute_quantity_single_scenario = _fwd
    FluenceDependentQuantity._backproject = _bp
