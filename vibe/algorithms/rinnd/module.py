import numpy as np
import rinnd

from ..base.module import BaseANN

# Cosine distance modes of RINND's older symmetric 8-bit quantizations (cosine and normalized data).
LEGACY_COSINE_MODES = ("sq8u", "sq8p", "int8")


class RINND(BaseANN):
    """RINND index; with ``quantization`` it searches over quantized vectors and reranks the best
    ``candidate_width`` candidates with exact distances (from a float16 copy with
    ``rerank_precision="float16"``).

    ``quantization`` is ``"sq8"`` or ``"sq4"`` (per-feature affine 8-bit or 4-bit codes searched with
    an int8-weighted query, on any metric) or one of RINND's older symmetric cosine modes
    (``"sq8u"``, ``"sq8p"``, ``"int8"``; cosine and normalized data only). Inner product ("ip") uses
    RINND's metric "mips": each point gets the extra feature sqrt(M^2 - |x|^2) (M the largest norm) and
    queries a zero, so that euclidean order is inner-product order.

    Configurations pass the arguments positionally, so their order matters: entries that do not
    quantize can give just the first four.
    """

    def __init__(
        self,
        metric,
        n_neighbors,
        pruning_degree_multiplier,
        diversify_prob,
        quantization=None,
        diversify_alpha=1.0,
        rerank_precision="float32",
        quantization_dims=None,
        vertex_order="tree",
        search_tree_leaf_size=None,
    ):
        if quantization in LEGACY_COSINE_MODES and metric not in ("cosine", "normalized"):
            raise NotImplementedError(f"RINND {quantization} quantization does not support metric {metric}")
        self.metric = metric
        self.n_neighbors = n_neighbors
        self.pruning_degree_multiplier = pruning_degree_multiplier
        self.diversify_prob = diversify_prob
        self.quantization = quantization
        self.diversify_alpha = diversify_alpha
        self.rerank_precision = rerank_precision
        self.quantization_dims = quantization_dims
        self.vertex_order = vertex_order
        self.search_tree_leaf_size = search_tree_leaf_size
        self.epsilon = 0.0
        self.candidate_width = None

    def _index_kwargs(self):
        if self.metric in ("cosine", "normalized"):
            # Cosine on unit vectors searched with a direct (1 - dot) distance.
            metric_kwargs = dict(
                metric="cosine",
                normalize=True,
                input_normalized=self.metric == "normalized",
                cosine_distance_mode="direct",
            )
        else:
            metric_kwargs = dict(metric={"euclidean": "euclidean", "ip": "mips"}[self.metric])
        kwargs = dict(
            n_neighbors=self.n_neighbors,
            pruning_degree_multiplier=self.pruning_degree_multiplier,
            diversify_prob=self.diversify_prob,
            random_state=42,
            n_jobs=1,
            **metric_kwargs,
        )
        # Only passed when used, as older RINND releases lack them.
        if self.diversify_alpha != 1.0:
            kwargs["diversify_alpha"] = self.diversify_alpha
        if self.vertex_order != "tree":
            kwargs["vertex_order"] = self.vertex_order
        if self.search_tree_leaf_size is not None:
            kwargs["search_tree_leaf_size"] = self.search_tree_leaf_size
        if self.quantization in LEGACY_COSINE_MODES:
            kwargs["cosine_distance_mode"] = self.quantization
        elif self.quantization is not None:
            kwargs["quantization"] = self.quantization
            if self.quantization_dims is not None:
                kwargs["quantization_dims"] = self.quantization_dims
            if self.rerank_precision != "float32":
                kwargs["rerank_precision"] = self.rerank_precision
        return kwargs

    def fit(self, X):
        self.index = rinnd.RINND(np.ascontiguousarray(X, dtype=np.float32), **self._index_kwargs())
        # Build the query structures now, so that they count as build time.
        self.index.prepare()

    def fit_ood(self, X_train, X_learn, X_learn_neighbors):
        """Adapt the index to the learn queries (VIBE calls this for ``ood: true`` definitions on
        datasets with a sample of the queries and their nearest neighbours)."""
        if self.metric not in ("euclidean", "cosine", "normalized", "ip") or self.quantization in LEGACY_COSINE_MODES:
            return self.fit(X_train)
        self.index = rinnd.RINND(
            np.ascontiguousarray(X_train, dtype=np.float32),
            query_sample=np.ascontiguousarray(X_learn, dtype=np.float32),
            query_neighbors=np.ascontiguousarray(X_learn_neighbors, dtype=np.int32),
            **self._index_kwargs(),
        )
        self.index.prepare()
        self._query_sample = True

    def set_query_arguments(self, epsilon, candidate_width=None):
        """``candidate_width`` applies to quantized searches only (None: twice the number of neighbours).
        Configurations listing explicit settings pass ``[epsilon, candidate_width]`` as one argument."""
        if isinstance(epsilon, (list, tuple)):
            epsilon, candidate_width = epsilon
        self.epsilon = float(epsilon)
        self.candidate_width = None if candidate_width is None else int(candidate_width)

    def query(self, v, n):
        v = np.ascontiguousarray(v, dtype=np.float32)
        if self.quantization is None:
            return self.index.query_one_indices(v, k=n, epsilon=self.epsilon)
        width = max(n, 2 * n if self.candidate_width is None else self.candidate_width)
        return self.index.query_one_indices_quantized(
            v, k=n, epsilon=self.epsilon, candidate_width=width, rerank_width=width
        )

    def _build_str(self):
        s = "n_neighbors=%d, pruning_mult=%.2f, diversify_prob=%.3f" % (
            self.n_neighbors,
            self.pruning_degree_multiplier,
            self.diversify_prob,
        )
        if self.diversify_alpha != 1.0:
            s += ", alpha=%.2f" % self.diversify_alpha
        if self.vertex_order != "tree":
            s += ", order=%s" % self.vertex_order
        if self.search_tree_leaf_size is not None:
            s += ", tree_leaf=%d" % self.search_tree_leaf_size
        if getattr(self, "_query_sample", False):
            s += ", query_sample"
        if self.quantization is not None:
            quantization = self.quantization
            if self.rerank_precision != "float32":
                quantization += "/%s" % self.rerank_precision
            if self.quantization_dims is not None:
                quantization += ", dims=%s" % self.quantization_dims
            s += ", quantization=%s" % quantization
        return s

    def __str__(self):
        if self.quantization is None:
            return "RINND(%s, epsilon=%.3f)" % (self._build_str(), self.epsilon)
        return "RINND(%s, epsilon=%.3f, candidate_width=%s)" % (
            self._build_str(),
            self.epsilon,
            self.candidate_width,
        )
