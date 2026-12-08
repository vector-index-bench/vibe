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
    """VIBE adapter for ByteVerity VectorDB v0.3 Graph-RaBitQ4 (portable x86-64-v3, ZMM=0)."""

    def __init__(self, metric, graph_m=0, graph_ef_c=96):
        m_key = str(metric).lower()
        if m_key not in _BV_METRIC_MAP:
            raise NotImplementedError(f"ByteVerityGraphRaBitQ4 does not support metric {metric}")
        self._metric = m_key
        self._metric_code = _BV_METRIC_MAP[m_key]
        self._graph_m = int(graph_m)
        self._graph_ef_c = int(graph_ef_c)
        self._ef_search = 64
        self._rerank_k = 64
        self._tmpdir = tempfile.TemporaryDirectory(prefix="bv_vibe_")
        self._prefix = os.path.join(self._tmpdir.name, "idx")
        self._lib_path = os.environ.get("BV_VECTORDB_LIB", "/opt/byteverity/lib/libbv_vectordb.so")
        self._lib = None
        self._idx = None
        self.res = None
        self.name = f"ByteVerityGraphRaBitQ4(m={self._graph_m},ef_c={self._graph_ef_c})"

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

    def set_query_arguments(self, ef_search, rerank_k=64):
        self._ef_search = int(ef_search)
        self._rerank_k = int(rerank_k)
        self.name = (
            f"ByteVerityGraphRaBitQ4(m={self._graph_m},ef_c={self._graph_ef_c},"
            f"ef={self._ef_search},rr={self._rerank_k})"
        )

    def query(self, v, n):
        q = np.ascontiguousarray(v, dtype=np.float32)
        sp = _BvSearchParams(3, self._ef_search, self._rerank_k, 1, 1, self._ef_search, 0)
        hits = (_BvHit * int(n))()
        st = _BvQStats()
        rc = self._lib.bv_vdb_search(
            self._idx,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n),
            ctypes.byref(sp),
            hits,
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"bv_vdb_search failed rc={rc}")
        return np.array([hits[i].id for i in range(int(n))], dtype=np.int32)

    def batch_query(self, X, n):
        q_arr = np.ascontiguousarray(X, dtype=np.float32)
        nq = int(q_arr.shape[0])
        kk = int(n)
        sp = _BvSearchParams(3, self._ef_search, self._rerank_k, 1, 1, self._ef_search, 0)
        hits = (_BvHit * (nq * kk))()
        st = _BvQStats()
        rc = self._lib.bv_vdb_search_batch(
            self._idx,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nq,
            kk,
            ctypes.byref(sp),
            hits,
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"bv_vdb_search_batch failed rc={rc}")
        self.res = np.array(
            [[hits[qi * kk + j].id for j in range(kk)] for qi in range(nq)],
            dtype=np.int32,
        )

    def get_batch_results(self):
        return self.res

    def done(self):
        if self._lib is not None and self._idx is not None:
            self._lib.bv_vdb_close(self._idx)
            self._idx = None
        self._tmpdir.cleanup()
