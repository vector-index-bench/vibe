import ctypes
import os
import tempfile

import numpy as np

from ..base.module import BaseANN

_BV_METRIC_MAP = {
    "ip": 0,
    "dot": 0,
    "cosine": 1,
    "angular": 1,
    "normalized": 1,
    "euclidean": 2,
    "l2": 2,
}

_BV_HIT_DTYPE = np.dtype([("id", "<i4"), ("score", "<f4")], align=True)


class _BvBuildParams(ctypes.Structure):
    _fields_ = [
        ("nlist", ctypes.c_uint32),
        ("build_flags", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("graph_m", ctypes.c_uint32),
        ("graph_ef_c", ctypes.c_uint32),
    ]


class _BvSearchParams(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("nprobe", ctypes.c_uint32),
        ("rerank_k", ctypes.c_uint32),
        ("enable_p3", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("ef_search", ctypes.c_uint32),
        ("rerank_mode", ctypes.c_uint32),
    ]


class _BvHit(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int32), ("score", ctypes.c_float)]


class _BvQStats(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint64),
        ("clusters_scanned", ctypes.c_uint64),
        ("clusters_total", ctypes.c_uint64),
        ("tier1_evals", ctypes.c_uint64),
        ("tier2_evals", ctypes.c_uint64),
        ("tier2_rerank_pruned", ctypes.c_uint64),
        ("p3_hits", ctypes.c_uint64),
        ("prefilter_used", ctypes.c_uint64),
        ("elapsed_us", ctypes.c_double),
    ]


class ByteVerityGraphRaBitQ4(BaseANN):
    """VIBE adapter for ByteVerity VectorDB v0.3 (compact 4-bit quantized graph + exact-bound pruned FP32 rerank)."""

    def __init__(self, metric, graph_m=0, graph_ef_c=128):
        m_key = str(metric).lower()
        if m_key not in _BV_METRIC_MAP:
            raise NotImplementedError(f"ByteVerityGraphRaBitQ4 does not support metric {metric}")
        self._metric = m_key
        self._metric_code = _BV_METRIC_MAP[m_key]
        self._graph_m = int(graph_m)
        self._graph_ef_c = int(graph_ef_c)
        self._ef_search = 128
        self._rerank_k = 128
        self._tmpdir = tempfile.TemporaryDirectory(prefix="bv_vibe_")
        self._prefix = os.path.join(self._tmpdir.name, "idx")
        self._lib_path = os.environ.get("BV_VECTORDB_LIB", "/opt/byteverity/lib/libbv_vectordb.so")
        self._lib = None
        self._lib_search = None
        self._lib_search_batch = None
        self._idx = None
        # Reusable buffers for prepared single & batch queries (zero allocation inside timed search)
        self._sp = _BvSearchParams(3, 128, 128, 1, 1, 128, 0)
        self._sp_ptr = ctypes.byref(self._sp)
        self._st = _BvQStats()
        self._st_ptr = ctypes.byref(self._st)
        self._prep_k = -1
        self._prep_q = None
        self._prep_q_ptr = None
        self._hits_arr = None
        self._hits_ptr = None
        self._batch_nq = -1
        self._batch_k = -1
        self._batch_q = None
        self._batch_q_ptr = None
        self._batch_hits_arr = None
        self._batch_hits_ptr = None
        self.res = None
        self.name = f"ByteVerityVectorDB(m={self._graph_m},ef_c={self._graph_ef_c})"

    def _ensure_lib(self):
        if self._lib is None:
            lib = ctypes.CDLL(self._lib_path)
            lib.bv_vdb_build_file.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(_BvBuildParams),
                ctypes.c_char_p,
            ]
            lib.bv_vdb_build_file.restype = ctypes.c_int
            lib.bv_vdb_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
            lib.bv_vdb_open.restype = ctypes.c_void_p
            lib.bv_vdb_search.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.POINTER(_BvSearchParams),
                ctypes.POINTER(_BvHit),
                ctypes.POINTER(_BvQStats),
            ]
            lib.bv_vdb_search.restype = ctypes.c_int
            lib.bv_vdb_search_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_BvSearchParams),
                ctypes.POINTER(_BvHit),
                ctypes.POINTER(_BvQStats),
            ]
            lib.bv_vdb_search_batch.restype = ctypes.c_int
            lib.bv_vdb_close.argtypes = [ctypes.c_void_p]
            self._lib = lib
            self._lib_search = lib.bv_vdb_search
            self._lib_search_batch = lib.bv_vdb_search_batch

    def _sync_search_params(self, k):
        kk = int(k)
        ef = max(self._ef_search, kk)
        rr = 0 if self._rerank_k == 0 else min(max(self._rerank_k, kk), ef)
        self._sp.mode = 3
        self._sp.nprobe = ef
        self._sp.rerank_k = rr
        self._sp.enable_p3 = 1
        self._sp.num_threads = 1
        self._sp.ef_search = ef
        self._sp.rerank_mode = 0

    def fit(self, X):
        self._ensure_lib()
        arr = np.ascontiguousarray(X, dtype=np.float32)
        n, dim = arr.shape
        bp = _BvBuildParams(0, 8, 42, 1, self._graph_m, self._graph_ef_c)
        rc = self._lib.bv_vdb_build_file(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            dim,
            self._metric_code,
            None,
            ctypes.byref(bp),
            self._prefix.encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError(f"bv_vdb_build_file failed rc={rc}")
        self._idx = self._lib.bv_vdb_open(self._prefix.encode("utf-8"), 8)
        if not self._idx:
            raise RuntimeError("bv_vdb_open failed")

    def set_query_arguments(self, ef_search, rerank_k=128):
        self._ef_search = int(ef_search)
        self._rerank_k = int(rerank_k)
        if self._prep_k > 0:
            self._sync_search_params(self._prep_k)
        self.name = (
            f"ByteVerityVectorDB(m={self._graph_m},ef_c={self._graph_ef_c},"
            f"ef={self._ef_search},rr={self._rerank_k})"
        )

    def prepare_query(self, v, n):
        kk = int(n)
        if kk != self._prep_k or self._hits_arr is None:
            self._prep_k = kk
            self._hits_arr = np.empty(kk, dtype=_BV_HIT_DTYPE)
            self._hits_ptr = self._hits_arr.ctypes.data_as(ctypes.POINTER(_BvHit))
        self._sync_search_params(kk)
        self._prep_q = np.ascontiguousarray(v, dtype=np.float32)
        self._prep_q_ptr = self._prep_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def run_prepared_query(self):
        rc = self._lib_search(
            self._idx,
            self._prep_q_ptr,
            self._prep_k,
            self._sp_ptr,
            self._hits_ptr,
            self._st_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"bv_vdb_search failed rc={rc}")

    def get_prepared_query_results(self):
        ids = self._hits_arr["id"]
        valid = ids[ids >= 0]
        return valid.copy()

    def query(self, v, n):
        self.prepare_query(v, n)
        self.run_prepared_query()
        return self.get_prepared_query_results()

    def prepare_batch_query(self, X, n):
        q_arr = np.ascontiguousarray(X, dtype=np.float32)
        nq = int(q_arr.shape[0])
        kk = int(n)
        if nq != self._batch_nq or kk != self._batch_k or self._batch_hits_arr is None:
            self._batch_nq = nq
            self._batch_k = kk
            self._batch_hits_arr = np.empty((nq, kk), dtype=_BV_HIT_DTYPE)
            self._batch_hits_ptr = self._batch_hits_arr.ctypes.data_as(ctypes.POINTER(_BvHit))
        self._sync_search_params(kk)
        self._batch_q = q_arr
        self._batch_q_ptr = self._batch_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def run_batch_query(self):
        rc = self._lib_search_batch(
            self._idx,
            self._batch_q_ptr,
            self._batch_nq,
            self._batch_k,
            self._sp_ptr,
            self._batch_hits_ptr,
            self._st_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"bv_vdb_search_batch failed rc={rc}")

    def batch_query(self, X, n):
        self.prepare_batch_query(X, n)
        self.run_batch_query()

    def get_batch_results(self):
        self.res = self._batch_hits_arr["id"].copy()
        return self.res

    def done(self):
        if self._lib is not None and self._idx is not None:
            self._lib.bv_vdb_close(self._idx)
            self._idx = None
        self._tmpdir.cleanup()
