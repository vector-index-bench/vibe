import numpy as np
import pynndescent

from ..base.module import BaseANN

# VIBE distance -> pynndescent metric. "dot" normalizes the data and searches with a
# log-transformed dot product; "mips" appends sqrt(M^2 - |x|^2) to each point (M the largest
# norm) and pads queries with a zero, so that a euclidean index on that data ranks by inner product.
METRICS = {
    "euclidean": "euclidean",
    "normalized": "dot",
    "cosine": "dot",
    "ip": "mips",
    "hamming": "bit_hamming",
}


class PyNNDescent(BaseANN):
    def __init__(
        self,
        metric,
        n_neighbors,
        pruning_degree_multiplier,
        diversify_prob,
        diversify_alpha=1.0,
        diversify_method="standard",
        degree_prune_aggressiveness=1.0,
        search_tree_leaf_budget=1,
    ):
        self.metric = metric
        self.n_neighbors = n_neighbors
        self.pruning_degree_multiplier = pruning_degree_multiplier
        self.diversify_prob = diversify_prob
        self.diversify_alpha = diversify_alpha
        self.diversify_method = diversify_method
        self.degree_prune_aggressiveness = degree_prune_aggressiveness
        self.search_tree_leaf_budget = search_tree_leaf_budget
        self.epsilon = 0.0

        self._metric = METRICS[metric]
        # Normalized datasets already have unit-norm queries, so the search can skip normalizing them.
        self._pre_normalized = metric == "normalized" and self._metric == "dot"

    def _index_kwargs(self):
        kwargs = dict(
            n_neighbors=self.n_neighbors,
            metric=self._metric,
            pruning_degree_multiplier=self.pruning_degree_multiplier,
            diversify_prob=self.diversify_prob,
            diversify_method=self.diversify_method,
            degree_prune_aggressiveness=self.degree_prune_aggressiveness,
            search_tree_leaf_budget=self.search_tree_leaf_budget,
            low_memory=True,
            n_jobs=1,
            verbose=False,
        )
        if self.diversify_alpha != 1.0:
            # Only passed when used, as pynndescent releases before 0.8 lack it.
            kwargs["diversify_alpha"] = self.diversify_alpha
        return kwargs

    def fit(self, X):
        self.index = pynndescent.NNDescent(X, **self._index_kwargs())
        # Build the search graph and search function now, so that it counts as build time.
        self.index.prepare()

    def fit_ood(self, X_train, X_learn, X_learn_neighbors):
        """Adapt the search index to the learn queries (needs pynndescent >= 0.8).

        VIBE calls this instead of fit() for definitions with ``ood: true`` on datasets
        that come with a sample of the queries (X_learn) and their nearest neighbours.
        """
        if self._metric not in ("euclidean", "dot", "mips"):
            return self.fit(X_train)
        self.index = pynndescent.NNDescent(X_train, **self._index_kwargs())
        self.index.prepare(query_sample=X_learn, query_neighbors=X_learn_neighbors)
        self._query_sample = True

    def set_query_arguments(self, epsilon):
        self.epsilon = float(epsilon)

    def query(self, v, n):
        return self.index.query_indices(
            v[np.newaxis, :], k=n, epsilon=self.epsilon, pre_normalized=self._pre_normalized
        )[0]

    def _build_str(self):
        s = "n_neighbors=%d, pruning_mult=%.2f, diversify_prob=%.3f" % (
            self.n_neighbors,
            self.pruning_degree_multiplier,
            self.diversify_prob,
        )
        if self.diversify_alpha != 1.0:
            s += ", alpha=%.2f" % self.diversify_alpha
        if self.diversify_method != "standard":
            s += ", diversify=%s(%.2f)" % (self.diversify_method, self.degree_prune_aggressiveness)
        if self.search_tree_leaf_budget != 1:
            s += ", leaf_budget=%d" % self.search_tree_leaf_budget
        if getattr(self, "_query_sample", False):
            s += ", query_sample"
        return s

    def __str__(self):
        return "PyNNDescent(%s, epsilon=%.3f)" % (self._build_str(), self.epsilon)


class PyNNDescentSQ(PyNNDescent):
    """Searches over quantized vectors and reranks the best candidates with exact distances.

    With quantization None it searches the float data as PyNNDescent does (and candidate_width
    is unused), so that one configuration entry can cover both.
    """

    def __init__(
        self,
        metric,
        n_neighbors,
        pruning_degree_multiplier,
        diversify_prob,
        quantization,
        diversify_alpha=1.0,
        rerank_precision="float32",
        quantization_dims=None,
        diversify_method="standard",
        degree_prune_aggressiveness=1.0,
        search_tree_leaf_budget=1,
    ):
        super().__init__(
            metric,
            n_neighbors,
            pruning_degree_multiplier,
            diversify_prob,
            diversify_alpha,
            diversify_method,
            degree_prune_aggressiveness,
            search_tree_leaf_budget,
        )
        self.quantization = quantization
        self.rerank_precision = rerank_precision
        self.quantization_dims = quantization_dims
        self.candidate_width = None

    def _index_kwargs(self):
        kwargs = super()._index_kwargs()
        if self.quantization is None:
            return kwargs
        kwargs["quantization"] = self.quantization
        # Only passed when used, as pynndescent releases before 0.8 lack them.
        if self.rerank_precision != "float32":
            kwargs["rerank_precision"] = self.rerank_precision
        if self.quantization_dims is not None:
            kwargs["quantization_dims"] = self.quantization_dims
        return kwargs

    def set_query_arguments(self, epsilon, candidate_width=None):
        self.epsilon = float(epsilon)
        self.candidate_width = None if candidate_width is None else int(candidate_width)

    def query(self, v, n):
        if self.quantization is None:
            return super().query(v, n)
        return self.index.query_indices(
            v[np.newaxis, :],
            k=n,
            epsilon=self.epsilon,
            candidate_width=max(n, self.candidate_width),
            pre_normalized=self._pre_normalized,
        )[0]

    def __str__(self):
        if self.quantization is None:
            return super().__str__()
        quantization = self.quantization
        if self.rerank_precision != "float32":
            quantization += "/%s" % self.rerank_precision
        if self.quantization_dims is not None:
            quantization += ", dims=%s" % self.quantization_dims
        return "PyNNDescentSQ(%s, quantization=%s, epsilon=%.3f, candidate_width=%s)" % (
            self._build_str(),
            quantization,
            self.epsilon,
            self.candidate_width,
        )
