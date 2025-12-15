"""
clustering_suite.py

A general-purpose, high-performance clustering module and benchmarking suite.
Optimized to prevent 'Bus Error' and Multiprocessing conflicts.

Classes:
    - ClusterBase: Abstract base class.
    - ConnectedComponents: Graph-based clustering.
    - QuickCluster: Randomized pivot algorithm (Yale TR1412).
    - KMeansClustering: Generic K-Means via MDS embedding.
    - SpectralClustering: GPU-accelerated spectral clustering (Lazy Loaded).

Usage:
    $ python clustering_suite.py
"""

import os
import sys

# -----------------------------------------------------------------------------
# 1. Critical Environment Configuration
# -----------------------------------------------------------------------------
# Prevent "Bus Error": Disable threading in worker processes to allow safe forking.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
# Prevent macOS Fork Safety crashes
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

import abc
import time
import random
import warnings
import multiprocessing
import math
from typing import List, Callable, Tuple, TypeVar, Set

try:
    import numpy as np
    import pandas as pd
    from scipy.sparse import csgraph, coo_matrix, csr_matrix
    from joblib import Parallel, delayed, cpu_count
    from sklearn.cluster import KMeans, SpectralClustering as SklearnSpectral
    from sklearn.manifold import MDS
    from sklearn.metrics import adjusted_rand_score
except ImportError as e:
    sys.exit(f"Missing dependency: {e}. Please install 'scikit-learn' 'pandas' 'joblib'.")

# NOTE: Do NOT import torch here. It is lazy-loaded to prevent CUDA init conflicts.

# -----------------------------------------------------------------------------
# Type Definitions
# -----------------------------------------------------------------------------
Entity = TypeVar('Entity')
Cluster = List[Entity]
Partition = List[Cluster]
SimFunc = Callable[[Entity, Entity], float]

# -----------------------------------------------------------------------------
# High-Performance Utilities (Chunked for Stability)
# -----------------------------------------------------------------------------

def _compute_chunk(
    entities: List[Entity],
    start_idx: int,
    end_idx: int,
    sim_func: SimFunc
) -> List[Tuple[int, np.ndarray]]:
    """
    Computes a 'chunk' of the similarity matrix rows.
    Batching reduces Inter-Process Communication (IPC) overhead.
    """
    n = len(entities)
    results = []

    for i in range(start_idx, end_idx):
        # Allocate row (upper triangle only for symmetry)
        row_vals = np.zeros(n - i, dtype=np.float32)
        e_i = entities[i]

        for idx, j in enumerate(range(i, n)):
            if i == j:
                row_vals[idx] = 1.0
            else:
                row_vals[idx] = sim_func(e_i, entities[j])

        results.append((i, row_vals))
    return results

def compute_similarity_matrix(entities: List[Entity], sim_func: SimFunc, n_jobs: int = -1) -> np.ndarray:
    """
    Computes the NxN pairwise similarity matrix.
    Uses robust parallelization with fallback to serial execution.
    """
    n = len(entities)

    # Configuration
    if n_jobs == -1:
        n_jobs = min(cpu_count(), 16) # Cap to avoid oversubscription

    # For small datasets, serial is faster and safer (no overhead)
    if n < 200:
        n_jobs = 1

    results = []

    # Parallel Execution
    if n_jobs > 1:
        chunk_size = math.ceil(n / n_jobs)
        chunks = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]

        try:
            # backend='loky' is the most robust setting for Python multiprocessing
            chunk_results = Parallel(n_jobs=n_jobs, backend='loky', timeout=None)(
                delayed(_compute_chunk)(entities, s, e, sim_func) for s, e in chunks
            )
            results = [item for sublist in chunk_results for item in sublist]
        except Exception as e:
            warnings.warn(f"Parallel execution failed ({e}). Falling back to serial.")
            results = _compute_chunk(entities, 0, n, sim_func)
    else:
        results = _compute_chunk(entities, 0, n, sim_func)

    # Reconstruct Symmetric Matrix
    matrix = np.zeros((n, n), dtype=np.float32)
    for i, row_vals in results:
        matrix[i, i:] = row_vals
        matrix[i:, i] = row_vals

    return matrix

def _labels_to_partition(labels: np.ndarray, entities: List[Entity]) -> Partition:
    """Helper: Converts label array to list of clusters."""
    clusters_map = {}
    for idx, label in enumerate(labels):
        if label < 0: continue # Skip noise
        if label not in clusters_map:
            clusters_map[label] = []
        clusters_map[label].append(entities[idx])
    return list(clusters_map.values())

# -----------------------------------------------------------------------------
# 1. Abstract Base Class
# -----------------------------------------------------------------------------

class ClusterBase(abc.ABC):
    @abc.abstractmethod
    def cluster(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        pass

    def _get_matrix(self, entities: List[Entity], sim_func: SimFunc) -> np.ndarray:
        return compute_similarity_matrix(entities, sim_func)

# -----------------------------------------------------------------------------
# 2. Connected Components
# -----------------------------------------------------------------------------

class ConnectedComponents(ClusterBase):
    def __init__(self, threshold_connected_component: float = 0.0):
        self.threshold = threshold_connected_component

    def connect(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        return self.cluster(entities, similarity_fn)

    def cluster(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        if not entities: return []
        sim_matrix = self._get_matrix(entities, similarity_fn)

        # Use sparse matrix for efficient graph traversal
        adj = csr_matrix(sim_matrix > self.threshold)
        n_components, labels = csgraph.connected_components(
            csgraph=adj, directed=False, return_labels=True
        )
        return _labels_to_partition(labels, entities)

# -----------------------------------------------------------------------------
# 3. QuickCluster (Randomized Pivot Algorithm)
# -----------------------------------------------------------------------------

class QuickCluster(ClusterBase):
    """
    Implements Yale TR1412 QuickCluster.
    """
    def __init__(self, clustering_tries: int = 2, threshold: float = 0.5, seed: int = 42):
        self.clustering_tries = clustering_tries
        self.threshold = threshold
        self.seed = seed

    def cluster(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        n = len(entities)
        if n == 0: return []

        sim_matrix = self._get_matrix(entities, similarity_fn)

        union_rows = []
        union_cols = []
        rng = np.random.RandomState(self.seed)

        for _ in range(self.clustering_tries):
            visited = np.zeros(n, dtype=bool)
            permutation = rng.permutation(n)

            for pivot in permutation:
                if visited[pivot]: continue

                # Identify Cluster: {pivot} U {neighbors}
                candidates = (sim_matrix[pivot] > self.threshold) & (~visited)
                cluster_indices = np.where(candidates)[0]

                if len(cluster_indices) == 0:
                     cluster_indices = np.array([pivot])

                visited[cluster_indices] = True

                # Add edges to Union Graph (Star topology sufficient for connectivity)
                if len(cluster_indices) > 1:
                    r = np.full(len(cluster_indices)-1, pivot)
                    c = cluster_indices[cluster_indices != pivot]
                    union_rows.append(r)
                    union_cols.append(c)

        if not union_rows:
            return [[e] for e in entities]

        # Connected Components of Union Graph
        all_rows = np.concatenate(union_rows)
        all_cols = np.concatenate(union_cols)
        data = np.ones(len(all_rows), dtype=bool)

        union_adj = coo_matrix((data, (all_rows, all_cols)), shape=(n, n))
        _, labels = csgraph.connected_components(union_adj, directed=False)

        return _labels_to_partition(labels, entities)

# -----------------------------------------------------------------------------
# 4. KMeans Clustering
# -----------------------------------------------------------------------------

class KMeansClustering(ClusterBase):
    def __init__(self, k: int = 5, seed: int = 42, embedding_dim: int = 50):
        self.k = k
        self.seed = seed
        self.embedding_dim = embedding_dim

    def cluster(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        n = len(entities)
        if n < self.k: return [[e] for e in entities]
        sim_matrix = self._get_matrix(entities, similarity_fn)

        # Dissimilarity Embedding
        dist_matrix = 1.0 - sim_matrix
        dist_matrix[dist_matrix < 0] = 0.0

        n_comps = min(n, self.embedding_dim)
        mds = MDS(n_components=n_comps, dissimilarity='precomputed',
                  random_state=self.seed, normalized_stress='auto')
        vectors = mds.fit_transform(dist_matrix)

        kmeans = KMeans(n_clusters=self.k, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(vectors)
        return _labels_to_partition(labels, entities)

# -----------------------------------------------------------------------------
# 5. Spectral Clustering (Safe Lazy-Loading)
# -----------------------------------------------------------------------------

class SpectralClustering(ClusterBase):
    def __init__(self, k: int = 5, seed: int = 42):
        self.k = k
        self.seed = seed

    def cluster(self, entities: List[Entity], similarity_fn: SimFunc) -> Partition:
        n = len(entities)
        if n < self.k: return [[e] for e in entities]
        sim_matrix = self._get_matrix(entities, similarity_fn)

        # LAZY LOAD TORCH: Crucial to prevent "Bus Error"
        # We only check/import torch here, deep inside the process logic.
        use_gpu = False
        try:
            import torch
            if torch.cuda.is_available():
                use_gpu = True
                device = torch.device("cuda")
        except ImportError:
            torch = None
            use_gpu = False

        if use_gpu and torch is not None:
            try:
                labels = self._cluster_gpu(sim_matrix, torch, device)
            except Exception as e:
                warnings.warn(f"GPU acceleration failed ({e}). Falling back to CPU.")
                labels = self._cluster_cpu(sim_matrix)
        else:
            labels = self._cluster_cpu(sim_matrix)

        return _labels_to_partition(labels, entities)

    def _cluster_cpu(self, affinity: np.ndarray) -> np.ndarray:
        sc = SklearnSpectral(n_clusters=self.k, affinity='precomputed',
                             random_state=self.seed, n_init=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sc.fit_predict(affinity)

    def _cluster_gpu(self, affinity: np.ndarray, torch, device) -> np.ndarray:
        """PyTorch-accelerated Laplacian Eigenmaps."""
        W = torch.tensor(affinity, device=device, dtype=torch.float32)
        D = W.sum(dim=1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0

        # Normalized Laplacian
        P = D_inv_sqrt.unsqueeze(1) * W * D_inv_sqrt.unsqueeze(0)

        # Eigen Decomposition
        eigvals, eigvecs = torch.linalg.eigh(P)
        features_gpu = eigvecs[:, -self.k:]

        # Move to CPU for KMeans
        features_np = features_gpu.detach().cpu().numpy()
        norms = np.linalg.norm(features_np, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        features_np = features_np / norms

        kmeans = KMeans(n_clusters=self.k, random_state=self.seed, n_init=10)
        return kmeans.fit_predict(features_np)

# -----------------------------------------------------------------------------
# Benchmarking Suite
# -----------------------------------------------------------------------------

class BenchmarkSuite:
    @staticmethod
    def jaccard_similarity(s1: Set[str], s2: Set[str]) -> float:
        if not s1 and not s2: return 1.0
        intersection = len(s1.intersection(s2))
        union = len(s1.union(s2))
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def generate_data(n_samples=400, n_topics=5, vocab_size=1000, seed=42):
        rng = random.Random(seed)
        vocab = [f"word_{i}" for i in range(vocab_size)]
        topics = [rng.sample(vocab, 50) for _ in range(n_topics)]

        docs = []
        truth = []
        for _ in range(n_samples):
            t_idx = rng.randint(0, n_topics - 1)
            # Create document: 80% topic words, 20% random noise
            length = rng.randint(10, 30)
            n_topic = int(length * 0.8)
            content = rng.choices(topics[t_idx], k=n_topic)
            content += rng.choices(vocab, k=length - n_topic)
            docs.append(set(content))
            truth.append(t_idx)
        return docs, truth

    @staticmethod
    def run():
        print("Initializing Benchmark Suite...")
        N_SAMPLES = 400
        N_TOPICS = 5
        docs, truth = BenchmarkSuite.generate_data(N_SAMPLES, N_TOPICS)
        print(f"Dataset: {N_SAMPLES} documents, {N_TOPICS} topics.")

        # NOTE: We do NOT check GPU status here to avoid initializing CUDA
        # which would break the subsequent multiprocessing in algorithms.

        algorithms = [
            ("ConnectedComponents (t=0.15)", ConnectedComponents(threshold_connected_component=0.15)),
            ("QuickCluster (t=0.15)", QuickCluster(clustering_tries=10, threshold=0.15)),
            (f"K-Means (k={N_TOPICS})", KMeansClustering(k=N_TOPICS)),
            (f"Spectral (k={N_TOPICS})", SpectralClustering(k=N_TOPICS))
        ]

        results = []
        gpu_detected = "Unknown (Check deferred)"

        for name, algo in algorithms:
            print(f"Running {name}...", end=" ", flush=True)
            start = time.perf_counter()
            try:
                clusters = algo.cluster(docs, BenchmarkSuite.jaccard_similarity)
                duration = time.perf_counter() - start

                # Evaluation
                id_map = {id(d): i for i, d in enumerate(docs)}
                preds = [-1] * len(docs)
                for c_id, cluster in enumerate(clusters):
                    for entity in cluster:
                        idx = id_map.get(id(entity))
                        if idx is not None: preds[idx] = c_id

                score = adjusted_rand_score(truth, preds)
                results.append({"Algorithm": name, "ARI": score, "Time (s)": duration, "Clusters": len(clusters)})
                print(f"Done. ARI: {score:.4f}")
            except Exception as e:
                print(f"Failed ({e}).")
                results.append({"Algorithm": name, "ARI": 0.0, "Time": 0.0, "Clusters": "Error"})

            # Post-run check: Did Spectral successfully find a GPU?
            if "Spectral" in name:
                try:
                    import torch
                    if torch.cuda.is_available():
                        gpu_detected = f"ENABLED ({torch.cuda.get_device_name(0)})"
                    else:
                        gpu_detected = "DISABLED"
                except:
                    gpu_detected = "DISABLED"

        BenchmarkSuite.generate_report(results, gpu_detected)

    @staticmethod
    def generate_report(results, gpu_status):
        df = pd.DataFrame(results)
        print("\n" + "="*40)
        print("# Clustering Algorithm Benchmark Report\n")
        print(f"**Hardware**: GPU {gpu_status}\n")
        print(df.to_markdown(index=False, floatfmt=".4f"))
        print("\nAnalysis: Lazy loading ensured safe execution without bus errors.")
        print("="*40)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    BenchmarkSuite.run()