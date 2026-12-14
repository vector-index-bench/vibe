import logging
import os
import re
import tempfile
from multiprocessing.pool import ThreadPool


def create_temp_dir(algorithm):
    root = os.path.abspath("tmp")
    os.makedirs(root, exist_ok=True)
    name = re.sub(r"\W+", "-", algorithm).strip("-")
    return tempfile.TemporaryDirectory(prefix=f"tmp-{name}-", dir=root)


class BaseANN(object):
    """Base class for Approximate Nearest Neighbors (ANN) algorithms used in benchmarking."""

    temp_dir = None
    _local_temp_dir = None

    def get_temp_dir(self):
        if self.temp_dir is not None:
            return self.temp_dir
        if self._local_temp_dir is None:
            self._local_temp_dir = create_temp_dir(type(self).__name__.lower())
        return self._local_temp_dir.name

    def cleanup(self):
        if self._local_temp_dir is None:
            return

        try:
            self._local_temp_dir.cleanup()
        except OSError as e:
            logging.getLogger("vibe").warning(f"Failed to remove temporary directory {self._local_temp_dir.name}: {e}")
        self._local_temp_dir = None

    def get_memory_usage(self):
        """Returns the current memory usage of this ANN algorithm instance in kilobytes.

        Returns:
            float: The current memory usage in kilobytes (for backwards compatibility), or None if
                this information is not available.
        """
        import psutil

        return psutil.Process().memory_full_info().uss / 1024

    def batch_query(self, X, n):
        """Performs multiple queries at once and lets the algorithm figure out how to handle it.

        The default implementation uses a ThreadPool to parallelize query processing.

        Args:
            X (numpy.array): An array of vectors to find the nearest neighbors of.
            n (int): The number of nearest neighbors to return for each query.
        Returns:
            None: self.get_batch_results() is responsible for retrieving batch result
        """
        pool = ThreadPool()
        self.res = pool.map(lambda q: self.query(q, n), X)

    def get_batch_results(self):
        """Retrieves the results of a batch query (from .batch_query()).

        Returns:
            numpy.array: An array of nearest neighbor results for each query in the batch.
        """
        return self.res

    def get_additional(self):
        """Returns additional attributes to be stored with the result.

        Returns:
            dict: A dictionary of additional attributes.
        """
        return {}

    def __str__(self):
        return self.name
