"""Vector Index Benchmark for Embeddings (VIBE) adapter for DOT Spherical VecDB v2.3.1
(HNSW-Paley4 & IVF-Paley4 compressed-domain spherical quantization algorithms).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable

import numpy as np
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex

from ..base.module import BaseANN

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def _map_vibe_metric(metric: str) -> str:
    m = str(metric).lower()
    if m in ("cosine", "normalized", "angular"):
        return "cosine"
    if m in ("ip", "dot", "mips"):
        return "mips"
    raise NotImplementedError(f"DOT Spherical VecDB supports cosine/normalized/ip metrics, got {metric!r}")


class _DotSphericalVIBEBase(BaseANN):
    """Shared VIBE single-core adapter base.

    100% of query staging, L2/MIPS normalization, APL cone unwarping, Paley-II transform,
    and SIMD search execute strictly inside the timed `query(v, n)` call.
    """

    def __init__(self, metric: str, n_threads: int = 1) -> None:
        self._vibe_metric = str(metric).lower()
        self._metric = _map_vibe_metric(metric)
        self.n_threads = max(1, int(n_threads))
        self._raw_dim = 0
        self._eff_dim = 0
        self._index: Any = None
        self._prep_buf: Any = None
        self._batch_res: np.ndarray = np.empty((0, 0), dtype=np.int64)
        self._batch_sc: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.res: Any = None
        self.name = "DotSphericalVecDB"

    def get_batch_results(self) -> Iterable[np.ndarray]:
        self.res = [self._batch_res[i][np.isfinite(self._batch_sc[i])] for i in range(len(self._batch_res))]
        return self.res

    def get_additional(self) -> Dict[str, Any]:
        return {
            "index_ram_bytes": int(self._index.ram_bytes) if self._index is not None else 0,
            "raw_dim": int(self._raw_dim),
            "eff_dim": int(self._eff_dim),
        }

    def done(self) -> None:
        self._prep_buf = None
        self._index = None
        self._batch_res = np.empty((0, 0), dtype=np.int64)
        self._batch_sc = np.empty((0, 0), dtype=np.float32)
        self.res = None


class DotSphericalHNSW(_DotSphericalVIBEBase):
    """VIBE HNSW-Paley4 adapter (100% compressed-domain 4-bit graph, optional E8/FP16 rerank)."""

    def __init__(
        self,
        metric: str,
        M: int = 16,
        ef_construction: int = 160,
        e8_residual: bool = False,
        fp16_rerank: bool = False,
        use_apl: bool = True,
    ) -> None:
        super().__init__(metric, n_threads=1)
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.e8_residual = bool(e8_residual)
        self.fp16_rerank = bool(fp16_rerank)
        self.use_apl = bool(use_apl)
        self._ef_search = 64
        self._rerank_k = 0
        self.name = (
            f"DotSphericalHNSW(M={self.M},efc={self.ef_construction},"
            f"apl={int(self.use_apl)},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)})"
        )

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D float32 array in fit(), got {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])
        self._index = SphericalHNSWIndex(
            dim=self._raw_dim,
            M=self.M,
            ef_construction=self.ef_construction,
            metric=self._metric,
            use_apl=self.use_apl,
            build_e8_residual=self.e8_residual,
            build_fp16_rerank=self.fp16_rerank,
        )
        self._eff_dim = int(self._index.eff_dim)
        self._index.add(Xf, n_threads=self.n_threads)
        self._prep_buf = self._index.new_prepared_buffer(top_k=100)

    def set_query_arguments(self, ef_search: Any, rerank_k: int = 0) -> None:
        if isinstance(ef_search, (tuple, list)):
            self._ef_search = int(ef_search[0])
            self._rerank_k = int(ef_search[1]) if len(ef_search) >= 2 else int(rerank_k)
        else:
            self._ef_search = int(ef_search)
            self._rerank_k = int(rerank_k)
        eff_rr = self._effective_rerank_k(1) if (self.e8_residual or self.fp16_rerank) else 0
        self.name = (
            f"DotSphericalHNSW(M={self.M},efc={self.ef_construction},"
            f"apl={int(self.use_apl)},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)},"
            f"ef={self._ef_search},rr={eff_rr})"
        )

    def _effective_rerank_k(self, k: int) -> int:
        if not (self.e8_residual or self.fp16_rerank):
            return 0
        ef_eff = max(self._ef_search, int(k))
        if self._rerank_k > 0:
            return min(max(self._rerank_k, int(k)), ef_eff)
        cap = 300 if self.fp16_rerank else 256
        return min(ef_eff, cap)

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("DotSphericalHNSW.query() called before fit()")
        kk = max(1, int(n))
        if self._prep_buf is None:
            self._prep_buf = self._index.new_prepared_buffer(top_k=kk)
        self._prep_buf.stage_raw(v, raw_dim=self._raw_dim)
        nres = self._index.run_prepared_query(
            self._prep_buf,
            top_k=kk,
            ef_search=max(self._ef_search, kk),
            rerank_k=self._effective_rerank_k(kk),
        )
        ids = self._prep_buf.ids_view(nres)
        sc = self._prep_buf.out_sc[:nres]
        return ids[np.isfinite(sc)].copy()

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("DotSphericalHNSW.batch_query() called before fit()")
        kk = max(1, int(n))
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        self._batch_res, self._batch_sc = self._index.search_batch(
            Xf,
            top_k=kk,
            ef_search=max(self._ef_search, kk),
            rerank_k=self._effective_rerank_k(kk),
            n_threads=self.n_threads,
        )


class DotSphericalIVF(_DotSphericalVIBEBase):
    """VIBE IVF-Paley4 adapter (cluster-routed Local-APL 4-bit scan, optional 1b/E8/FP16)."""

    def __init__(
        self,
        metric: str,
        nlist: int = 1024,
        build_1bit: bool = False,
        e8_residual: bool = True,
        fp16_rerank: bool = False,
        use_apl: bool = True,
    ) -> None:
        super().__init__(metric, n_threads=1)
        self.nlist = int(nlist)
        self.build_1bit = bool(build_1bit)
        self.e8_residual = bool(e8_residual)
        self.fp16_rerank = bool(fp16_rerank)
        self.use_apl = bool(use_apl)
        self._nprobe = 32
        self._rerank_k = 0
        self._prefilter_1bit_m = 0
        self.name = (
            f"DotSphericalIVF(C={self.nlist},apl={int(self.use_apl)},"
            f"b1={int(self.build_1bit)},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)})"
        )

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D float32 array in fit(), got {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])
        c_eff = min(self.nlist, max(1, Xf.shape[0] // 16))
        self._nlist_eff = c_eff
        self._index = SphericalIVFIndex(
            dim=self._raw_dim,
            nlist=c_eff,
            metric=self._metric,
            use_apl=self.use_apl,
            build_1bit=self.build_1bit,
            build_e8_residual=self.e8_residual,
            build_fp16_rerank=self.fp16_rerank,
        )
        self._eff_dim = int(self._index.eff_dim)
        self._index.add(Xf, n_threads=self.n_threads)
        self._prep_buf = self._index.new_prepared_buffer(top_k=100)

    def set_query_arguments(self, nprobe: Any, rerank_k: int = 0, prefilter_1bit_m: int = 0) -> None:
        if isinstance(nprobe, (tuple, list)):
            self._nprobe = int(nprobe[0])
            self._rerank_k = int(nprobe[1]) if len(nprobe) >= 2 else int(rerank_k)
            self._prefilter_1bit_m = int(nprobe[2]) if len(nprobe) >= 3 else int(prefilter_1bit_m)
        else:
            self._nprobe = int(nprobe)
            self._rerank_k = int(rerank_k)
            self._prefilter_1bit_m = int(prefilter_1bit_m)
        pf_str = f",pf={self._prefilter_1bit_m}" if self._prefilter_1bit_m > 0 else ""
        self.name = (
            f"DotSphericalIVF(C={self.nlist},apl={int(self.use_apl)},"
            f"b1={int(self.build_1bit)},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)},"
            f"np={self._nprobe},rr={self._rerank_k}{pf_str})"
        )

    def _effective_rerank_k(self, k: int) -> int:
        if self.e8_residual or self.fp16_rerank:
            return max(self._rerank_k, int(k))
        return int(self._rerank_k)

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("DotSphericalIVF.query() called before fit()")
        kk = max(1, int(n))
        if self._prep_buf is None:
            self._prep_buf = self._index.new_prepared_buffer(top_k=kk)
        self._prep_buf.stage_raw(v, raw_dim=self._raw_dim)
        nres = self._index.run_prepared_query(
            self._prep_buf,
            top_k=kk,
            nprobe=self._nprobe,
            prefilter_1bit_m=self._prefilter_1bit_m,
            rerank_k=self._effective_rerank_k(kk),
            n_threads=self.n_threads,
        )
        ids = self._prep_buf.ids_view(nres)
        sc = self._prep_buf.out_sc[:nres]
        return ids[np.isfinite(sc)].copy()

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("DotSphericalIVF.batch_query() called before fit()")
        kk = max(1, int(n))
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        self._batch_res, self._batch_sc = self._index.search_batch(
            Xf,
            top_k=kk,
            nprobe=self._nprobe,
            prefilter_1bit_m=self._prefilter_1bit_m,
            rerank_k=self._effective_rerank_k(kk),
            n_threads=self.n_threads,
        )
