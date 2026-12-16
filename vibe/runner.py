import argparse
import json
import os
import time
from typing import Optional, Tuple

from vibe.algorithms.base.module import BaseANN

from .definitions import Definition, instantiate_algorithm


def run_individual_query(
    algo: BaseANN, train_size: int, X_test, distance: str, count: int, run_count: int, gpu: bool
) -> Tuple:
    """Runs the test queries and records the search times and nearest neighbors.

    Args:
        algo (BaseANN): An instantiated ANN algorithm.
        train_size (int): The number of vectors in the training set.
        X_test (numpy.ndarray): The test queries.
        distance (str): The distance metric used by the dataset.
        count (int): The number of nearest neighbors to return.
        run_count (int): The number of times to run the queries.
        gpu (bool): Whether to run the queries in GPU mode.

    Returns:
        Tuple: The run attributes, including the best search time and throughput,
            and the per-query times and neighbor IDs from the last run.
    """
    import numpy

    prepared_queries = hasattr(algo, "prepare_batch_query" if gpu else "prepare_query")
    n_queries = len(X_test)
    if run_count < 1 or n_queries == 0 or count < 1:
        raise ValueError("Benchmarking requires at least one neighbor, one query and one run")

    times = numpy.empty(n_queries, dtype=numpy.float64)
    neighbors = numpy.empty((n_queries, count), dtype=numpy.int64)

    def record_neighbors(row: int, ids) -> None:
        if len(ids) > count:
            raise ValueError(f"{algo} returned {len(ids)} results for k={count}")
        # copy the IDs in case the next query reuses the result buffer
        neighbors[row, : len(ids)] = ids

    best_search_time = float("inf")
    best_qps = 0.0
    for i in range(run_count):
        print(f"Run {i + 1}/{run_count}...")
        neighbors.fill(-1)

        if gpu:
            if prepared_queries:
                algo.prepare_batch_query(X_test, count)
                start = time.perf_counter()
                algo.run_batch_query()
            else:
                start = time.perf_counter()
                algo.batch_query(X_test, count)
            total = time.perf_counter() - start

            results = algo.get_batch_results()
            if hasattr(algo, "get_batch_latencies"):
                times[:] = algo.get_batch_latencies()
            else:
                times.fill(total / n_queries)

            if len(results) != n_queries:
                raise ValueError(f"{algo} returned {len(results)} rows for {n_queries} queries")
            for row, ids in enumerate(results):
                record_neighbors(row, ids)
            qps = n_queries / total
        else:
            for row, v in enumerate(X_test):
                if prepared_queries:
                    algo.prepare_query(v, count)
                    start = time.perf_counter()
                    algo.run_prepared_query()
                    times[row] = time.perf_counter() - start
                    ids = algo.get_prepared_query_results()
                else:
                    start = time.perf_counter()
                    ids = algo.query(v, count)
                    times[row] = time.perf_counter() - start
                record_neighbors(row, ids)
                del ids
            qps = n_queries / times.sum()

        if neighbors.min() < -1 or neighbors.max() >= train_size:
            raise ValueError(f"{algo} returned a neighbor outside the training set")
        best_search_time = min(best_search_time, float(times.mean()))
        best_qps = max(best_qps, float(qps))

    verbose = hasattr(algo, "query_verbose")
    attrs = {
        "gpu_mode": gpu,
        "best_search_time": best_search_time,
        "best_qps": best_qps,
        "candidates": numpy.count_nonzero(neighbors != -1) / n_queries,
        "expect_extra": verbose,
        "name": str(algo),
        "run_count": run_count,
        "distance": distance,
        "count": int(count),
    }
    additional = algo.get_additional()
    for k in additional:
        attrs[k] = additional[k]
    return attrs, times, neighbors


def get_dataset_fn(dataset_name: str) -> str:
    """
    Returns the full file path for a given dataset name in the data directory.

    Args:
        dataset_name (str): The name of the dataset.

    Returns:
        str: The full file path of the dataset.
    """
    if not os.path.exists("data"):
        os.mkdir("data")
    return os.path.join("data", f"{dataset_name}.hdf5")


def get_dataset(dataset_name: str):
    """
    Fetches a dataset by downloading it from a known URL or creating it locally
    if it's not already present. The dataset file is then opened for reading,
    and the file handle and the dimension of the dataset are returned.

    Args:
        dataset_name (str): The name of the dataset.

    Returns:
        Tuple[h5py.File, int]: A tuple containing the opened HDF5 file object and
            the dimension of the dataset.
    """
    import h5py

    hdf5_filename = get_dataset_fn(dataset_name)
    hdf5_file = h5py.File(hdf5_filename, "r")

    # cast to integer because the json parser (later on) cannot interpret numpy integers
    dimension = int(hdf5_file.attrs["dimension"])
    return hdf5_file, dimension


def load_and_transform_dataset(dataset_name: str):
    """Loads and transforms the dataset.

    Args:
        dataset_name (str): The name of the dataset.

    Returns:
        Tuple: Transformed datasets.
    """
    import numpy

    D, dimension = get_dataset(dataset_name)
    train = numpy.array(D["train"])
    test = numpy.array(D["test"])
    distance = D.attrs["distance"]

    print(f"Got a train set of size ({train.shape[0]} * {dimension})")
    print(f"Got {len(test)} queries")

    return train, test, distance


def load_ood_data(dataset_name: str):
    import numpy

    D, dimension = get_dataset(dataset_name)
    if "learn" in D and "learn_neighbors" in D:
        learn = numpy.array(D["learn"])
        learn_neighbors = numpy.array(D["learn_neighbors"])
        return learn, learn_neighbors

    return None, None


def build_index(algo: BaseANN, constructor_name, X_train, X_learn, X_learn_neighbors) -> Tuple:
    """Builds the ANN index for a given ANN algorithm on the training data.

    Args:
        algo (Any): The algorithm instance.
        constructor_name (str): Name of the constructor.
        X_train (Any): The training data.
        X_learn (Any): Sample from the query distribution.
        X_learn_neighbors (Any): Nearest neighbors of the query sample in the training data.

    Returns:
        Tuple: The build time and index size.
    """
    memory_usage_before = algo.get_memory_usage()
    t0 = time.time()

    if X_learn is None or X_learn_neighbors is None:
        if not hasattr(algo, "fit"):
            raise NotImplementedError(f"{constructor_name} supports only OOD datasets")
        algo.fit(X_train)
    else:
        algo.fit_ood(X_train, X_learn, X_learn_neighbors)

    build_time = time.time() - t0
    index_size = algo.get_memory_usage() - memory_usage_before

    print("Built index in", build_time)
    print("Index size: ", index_size)

    return build_time, index_size


def run(definition: Definition, dataset_name: str, count: int, run_count: int, temp_dir: Optional[str] = None) -> None:
    """Run the algorithm benchmarking.

    Args:
        definition (Definition): The algorithm definition.
        dataset_name (str): The name of the dataset.
        count (int): The number of results to return.
        run_count (int): The number of runs.
        temp_dir (str, optional): The temporary directory provided by the worker.
    """
    from .results import store_results

    algo = instantiate_algorithm(definition)
    algo.temp_dir = temp_dir
    assert not definition.query_argument_groups or hasattr(algo, "set_query_arguments"), f"""\
error: query argument groups have been specified for {definition.module}.{definition.constructor}({definition.arguments}), but the \
algorithm instantiated from it does not implement the set_query_arguments \
function"""

    X_train, X_test, distance = load_and_transform_dataset(dataset_name)
    if definition.ood:
        X_learn, X_learn_neighbors = load_ood_data(dataset_name)
    else:
        X_learn, X_learn_neighbors = None, None

    try:
        if hasattr(algo, "supports_prepared_queries"):
            algo.supports_prepared_queries()

        build_time, index_size = build_index(algo, definition.constructor, X_train, X_learn, X_learn_neighbors)

        train_size = len(X_train)
        # indexes that need these arrays for queries must keep their own references
        del X_train, X_learn, X_learn_neighbors

        query_argument_groups = definition.query_argument_groups or [[]]  # Ensure at least one iteration

        for pos, query_arguments in enumerate(query_argument_groups, 1):
            print(f"Running query argument group {pos} of {len(query_argument_groups)}...")
            if query_arguments:
                algo.set_query_arguments(*query_arguments)

            descriptor, times, neighbors = run_individual_query(
                algo, train_size, X_test, distance, count, run_count, definition.gpu
            )

            descriptor.update(
                {
                    "build_time": build_time,
                    "index_size": index_size,
                    "algo": definition.algorithm,
                    "dataset": dataset_name,
                }
            )

            store_results(
                dataset_name, count, definition, query_arguments, descriptor, times, neighbors, definition.gpu
            )
    finally:
        algo.cleanup()


def run_from_cmdline():
    """Calls the function `run` using arguments from the command line. See `ArgumentParser` for
    arguments, all run it with `--help`.
    """
    parser = argparse.ArgumentParser(
        """

            NOTICE: You probably want to run.py rather than this script.

"""
    )
    parser.add_argument(
        "--dataset",
        help="Dataset to benchmark on.",
        required=True,
    )
    parser.add_argument("--algorithm", help="Name of algorithm for saving the results.", required=True)
    parser.add_argument(
        "--module", help='Python module containing algorithm. E.g. "vibe.algorithms.lorann"', required=True
    )
    parser.add_argument("--constructor", help='Constructer to load from modulel. E.g. "Lorann"', required=True)
    parser.add_argument(
        "--count", help="K: Number of nearest neighbours for the algorithm to return.", required=True, type=int
    )
    parser.add_argument(
        "--runs",
        help="Number of times to run the algorihm. Will use the fastest run-time over the bunch.",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--gpu",
        help="If included, the algorithm will be run in GPU mode.",
        action="store_true",
    )
    parser.add_argument(
        "--ood",
        help="If included, the algorithm will be run in OOD mode.",
        action="store_true",
    )
    parser.add_argument("--temp-dir", help="Temporary directory managed by the benchmark worker.")
    parser.add_argument("build", help='JSON of arguments to pass to the constructor. E.g. ["cosine", 100]')
    parser.add_argument("queries", help="JSON of arguments to pass to the queries. E.g. [100]", nargs="*", default=[])
    args = parser.parse_args()

    algo_args = json.loads(args.build)
    print(algo_args)
    query_args = [json.loads(q) for q in args.queries]

    definition = Definition(
        algorithm=args.algorithm,
        singularity_image=None,
        module=args.module,
        constructor=args.constructor,
        arguments=algo_args,
        query_argument_groups=query_args,
        disabled=False,
        ood=args.ood,
        gpu=args.gpu,
        tags=[],
    )
    run(definition, args.dataset, args.count, args.runs, temp_dir=args.temp_dir)
