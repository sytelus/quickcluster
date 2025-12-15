from __future__ import annotations

"""
General-purpose clustering module + reproducible benchmark report generator.

Implements:
  - ClusterBase (ABC)
  - ConnectedComponents
  - QuickCluster (Definition 2.2 in TR1412 / "Correlation Clustering Revisited")
  - KMeansClustering
  - SpectralClustering

Benchmark:
  - Generates synthetic token-set "texts" with known ground truth clustering
  - Computes Jaccard or Dice similarity
  - Benchmarks clustering quality (ARI, Pairwise F1) and timing
  - Produces a publication-quality Markdown report

Dependencies:
  - Required: numpy
  - Optional (recommended for performance): scipy
  - Optional (GPU acceleration): torch
"""

import argparse
import dataclasses
import gc
import json
import math
import os
import platform
import sys
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Generic, Mapping, Optional, Protocol, Sequence, TypeVar

import numpy as np

try:
    import scipy  # type: ignore
    import scipy.sparse as sp  # type: ignore
    import scipy.sparse.csgraph as csgraph  # type: ignore
    import scipy.sparse.linalg as spla  # type: ignore
except Exception:  # pragma: no cover
    scipy = None  # type: ignore
    sp = None  # type: ignore
    csgraph = None  # type: ignore
    spla = None  # type: ignore

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None  # type: ignore


EntityT = TypeVar("EntityT")
SimilarityFn = Callable[[EntityT, EntityT], float]


# =============================================================================
# Core abstractions
# =============================================================================


class ClusterBase(ABC, Generic[EntityT]):
    """Abstract base class for clustering algorithms."""

    @abstractmethod
    def cluster(self, entities: Sequence[EntityT], similarity: SimilarityFn[EntityT]) -> list[list[EntityT]]:
        """Cluster entities using the provided similarity function.

        Args:
            entities: A sequence of entities. Entities are treated as distinct by position.
            similarity: Function d(e_x, e_y) -> [0, 1] with 0 meaning no similarity and 1 exact match.

        Returns:
            A partition of the input, i.e., list of clusters (each cluster is a list of entities).
        """
        raise NotImplementedError


class _IndexableSimilarity(Protocol[EntityT]):
    """Protocol for similarity callables that expose an underlying dense matrix.

    Algorithms can use this to avoid recomputing pairwise similarities.
    """

    matrix: np.ndarray

    def index_of(self, entity: EntityT) -> int: ...
    def __call__(self, a: EntityT, b: EntityT) -> float: ...


class MatrixSimilarity(Generic[EntityT]):
    """Similarity function backed by a precomputed dense similarity matrix.

    This is useful for:
      - benchmarking (compute similarities once, time clustering separately)
      - algorithms that require an affinity matrix (k-means-in-similarity-space, spectral clustering)
    """

    def __init__(self, matrix: np.ndarray, index_of: Callable[[EntityT], int]):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("matrix must be square (n, n).")
        self.matrix = matrix
        self._index_of = index_of

    def index_of(self, entity: EntityT) -> int:
        return int(self._index_of(entity))

    def __call__(self, a: EntityT, b: EntityT) -> float:
        i = self.index_of(a)
        j = self.index_of(b)
        return float(self.matrix[i, j])


class UnionFind:
    """Union-Find / Disjoint Set Union for integer items in [0, n)."""

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        rank = self.rank
        parent = self.parent
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] = rank[ra] + 1

    def groups(self) -> list[list[int]]:
        buckets: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            buckets[self.find(i)].append(i)
        return list(buckets.values())


def compute_similarity_matrix(
    entities: Sequence[EntityT],
    similarity: SimilarityFn[EntityT],
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Compute a symmetric dense similarity matrix S[i, j] in [0,1]."""
    n = len(entities)
    S = np.empty((n, n), dtype=dtype)
    for i in range(n):
        S[i, i] = 1.0
    for i in range(n):
        ei = entities[i]
        for j in range(i + 1, n):
            s = float(similarity(ei, entities[j]))
            S[i, j] = s
            S[j, i] = s
    return S


def _extract_similarity_matrix(
    entities: Sequence[EntityT],
    similarity: SimilarityFn[EntityT],
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Return a precomputed matrix if available; otherwise compute it."""
    if hasattr(similarity, "matrix"):
        mat = getattr(similarity, "matrix")
        if isinstance(mat, np.ndarray):
            return mat
    return compute_similarity_matrix(entities, similarity, dtype=dtype)


# =============================================================================
# Algorithms
# =============================================================================


class ConnectedComponents(Generic[EntityT]):
    """Connected components induced by similarity > threshold edges.

    If sim(u,v) > threshold_connected_component, we add an undirected edge between u and v.
    Output clusters are the connected components of this graph.
    """

    def __init__(self, threshold_connected_component: float = 0.0) -> None:
        self.threshold_connected_component = float(threshold_connected_component)

    def connect(self, entities: Sequence[EntityT], similarity: SimilarityFn[EntityT]) -> list[list[EntityT]]:
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        S = _extract_similarity_matrix(entities, similarity)

        threshold = self.threshold_connected_component

        if csgraph is not None and sp is not None:
            mask = S > threshold
            np.fill_diagonal(mask, True)
            adj = sp.csr_matrix(mask.astype(np.uint8))
            n_components, labels = csgraph.connected_components(adj, directed=False, connection="weak")
            clusters: list[list[EntityT]] = [[] for _ in range(int(n_components))]
            for idx, lab in enumerate(labels):
                clusters[int(lab)].append(entities[idx])
            return clusters

        uf = UnionFind(n)
        rows, cols = np.where(np.triu(S, k=1) > threshold)
        for i, j in zip(rows.tolist(), cols.tolist()):
            uf.union(int(i), int(j))
        return [[entities[i] for i in group] for group in uf.groups()]


class QuickCluster(ClusterBase[EntityT]):
    """QuickCluster (Definition 2.2 in TR1412), adapted to fuzzy similarities via thresholding.

    Original definition uses an integer "distance" h(u,v) in {0,1}:
      - h(u,v)=0 indicates belief that u and v should be clustered together.
      - h(u,v)=1 indicates belief that u and v should be separated.

    Given a similarity d(u,v) in [0,1], we discretize via:
        h(u,v)=0  iff d(u,v) >= similarity_threshold

    Randomness:
      - The paper's algorithm chooses a uniformly random free pivot at each step.
      - We run it `clustering_tries` times and UNION the resulting clusterings by taking the
        transitive closure of co-clustering pairs across runs (Union-Find).
    """

    def __init__(
        self,
        clustering_tries: int = 2,
        *,
        similarity_threshold: float = 0.5,
        random_state: int = 0,
        dtype: np.dtype = np.float32,
    ) -> None:
        if clustering_tries < 1:
            raise ValueError("clustering_tries must be >= 1.")
        self.clustering_tries = int(clustering_tries)
        self.similarity_threshold = float(similarity_threshold)
        self.random_state = int(random_state)
        self.dtype = dtype

    def _run_single(self, S: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
        n = S.shape[0]
        free = np.ones(n, dtype=bool)
        clusters: list[list[int]] = []
        thr = self.similarity_threshold

        while True:
            free_idx = np.flatnonzero(free)
            if free_idx.size == 0:
                break
            pivot = int(rng.choice(free_idx))
            members = np.flatnonzero(free & (S[pivot] >= thr))
            free[members] = False
            clusters.append(members.tolist())
        return clusters

    def cluster(self, entities: Sequence[EntityT], similarity: SimilarityFn[EntityT]) -> list[list[EntityT]]:
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        S = _extract_similarity_matrix(entities, similarity, dtype=self.dtype)

        ss = np.random.SeedSequence(self.random_state)
        child_seeds = ss.spawn(self.clustering_tries)

        uf = UnionFind(n)
        for seed in child_seeds:
            rng = np.random.default_rng(seed)
            clusters_idx = self._run_single(S, rng)
            for cl in clusters_idx:
                if len(cl) <= 1:
                    continue
                base = cl[0]
                for idx in cl[1:]:
                    uf.union(base, idx)

        return [[entities[i] for i in group] for group in uf.groups()]


def _l2_normalize_rows_np(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + eps)


def _kmeans_plus_plus_init_np(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    n_samples, n_features = X.shape
    centroids = np.empty((n_clusters, n_features), dtype=X.dtype)

    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = X[first_idx]
    closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

    for c in range(1, n_clusters):
        total = float(np.sum(closest_dist_sq))
        if total <= 0.0:
            centroids[c:] = X[int(rng.integers(0, n_samples))]
            break
        probs = closest_dist_sq / total
        idx = int(rng.choice(n_samples, p=probs))
        centroids[c] = X[idx]
        dist_sq_new = np.sum((X - centroids[c]) ** 2, axis=1)
        closest_dist_sq = np.minimum(closest_dist_sq, dist_sq_new)
    return centroids


def kmeans_fit_predict_np(
    X: np.ndarray,
    n_clusters: int,
    *,
    n_init: int,
    max_iter: int,
    tol: float,
    random_state: int,
) -> tuple[np.ndarray, float]:
    """K-Means implementation (NumPy), returns labels and best inertia."""
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1.")
    n_samples = X.shape[0]
    if n_samples == 0:
        return np.empty((0,), dtype=np.int32), 0.0
    if n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed number of samples.")

    ss = np.random.SeedSequence(random_state)
    seeds = ss.spawn(n_init)

    best_inertia = math.inf
    best_labels = np.empty((n_samples,), dtype=np.int32)

    x_norm_sq = np.sum(X * X, axis=1, keepdims=True)  # (n,1)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        centroids = _kmeans_plus_plus_init_np(X, n_clusters, rng)

        for _ in range(max_iter):
            c_norm_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T  # (1,k)
            distances = x_norm_sq + c_norm_sq - 2.0 * (X @ centroids.T)
            labels = np.argmin(distances, axis=1).astype(np.int32)

            new_centroids = np.empty_like(centroids)
            for k in range(n_clusters):
                mask = labels == k
                if not np.any(mask):
                    new_centroids[k] = X[int(rng.integers(0, n_samples))]
                else:
                    new_centroids[k] = X[mask].mean(axis=0)

            shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
            centroids = new_centroids
            if shift <= tol:
                break

        c_norm_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
        distances = x_norm_sq + c_norm_sq - 2.0 * (X @ centroids.T)
        labels = np.argmin(distances, axis=1).astype(np.int32)
        inertia = float(np.sum(np.min(distances, axis=1)))

        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    return best_labels, float(best_inertia)


def _torch_device(device: str) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is not installed.")
    dev = device.lower().strip()
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda' but CUDA is not available.")
        return torch.device("cuda")
    if dev in {"cpu", "cuda:0"}:
        return torch.device(dev)
    return torch.device(dev)


def kmeans_fit_predict_torch(
    X_np: np.ndarray,
    n_clusters: int,
    *,
    n_init: int,
    max_iter: int,
    tol: float,
    random_state: int,
    device: str,
) -> tuple[np.ndarray, float]:
    """K-Means using PyTorch (optionally CUDA)."""
    if torch is None:
        raise RuntimeError("PyTorch is not installed.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1.")
    n_samples = X_np.shape[0]
    if n_samples == 0:
        return np.empty((0,), dtype=np.int32), 0.0
    if n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed number of samples.")

    dev = _torch_device(device)

    # Reproducibility (best-effort; some CUDA ops can still be nondeterministic depending on build).
    torch.manual_seed(random_state)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(random_state)

    X = torch.tensor(X_np, dtype=torch.float32, device=dev)
    x_norm_sq = (X * X).sum(dim=1, keepdim=True)  # (n,1)

    ss = np.random.SeedSequence(random_state)
    seeds = ss.spawn(n_init)

    best_inertia = float("inf")
    best_labels: Optional[np.ndarray] = None

    for seed in seeds:
        rng = np.random.default_rng(seed)

        # KMeans++ init on CPU to keep code simple and deterministic; then move to device.
        centroids_np = _kmeans_plus_plus_init_np(X_np.astype(np.float32, copy=False), n_clusters, rng)
        centroids = torch.tensor(centroids_np, dtype=torch.float32, device=dev)

        for _ in range(max_iter):
            c_norm_sq = (centroids * centroids).sum(dim=1, keepdim=True).T  # (1,k)
            distances = x_norm_sq + c_norm_sq - 2.0 * (X @ centroids.T)  # (n,k)
            labels = torch.argmin(distances, dim=1)

            new_centroids = torch.empty_like(centroids)
            for k in range(n_clusters):
                mask = labels == k
                if torch.any(mask):
                    new_centroids[k] = X[mask].mean(dim=0)
                else:
                    new_centroids[k] = X[int(rng.integers(0, n_samples))]

            shift = torch.norm(new_centroids - centroids, dim=1).max().item()
            centroids = new_centroids
            if shift <= tol:
                break

        c_norm_sq = (centroids * centroids).sum(dim=1, keepdim=True).T
        distances = x_norm_sq + c_norm_sq - 2.0 * (X @ centroids.T)
        labels = torch.argmin(distances, dim=1)
        inertia = torch.min(distances, dim=1).values.sum().item()

        if inertia < best_inertia:
            best_inertia = float(inertia)
            best_labels = labels.detach().cpu().numpy().astype(np.int32)

    assert best_labels is not None
    return best_labels, float(best_inertia)


class KMeansClustering(ClusterBase[EntityT]):
    """K-Means clustering over similarity-derived feature vectors.

    Default representation:
        x_i := [ d(e_i, e_0), d(e_i, e_1), ..., d(e_i, e_{n-1}) ]

    This makes K-Means applicable given only a similarity function.
    """

    def __init__(
        self,
        n_clusters: int,
        *,
        n_init: int = 10,
        max_iter: int = 200,
        tol: float = 1e-4,
        normalize_rows: bool = True,
        random_state: int = 0,
        backend: str = "numpy",  # "numpy" | "torch"
        device: str = "cpu",
        dtype: np.dtype = np.float32,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.normalize_rows = bool(normalize_rows)
        self.random_state = int(random_state)
        self.backend = backend.lower().strip()
        self.device = device
        self.dtype = dtype

    def cluster(self, entities: Sequence[EntityT], similarity: SimilarityFn[EntityT]) -> list[list[EntityT]]:
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        S = _extract_similarity_matrix(entities, similarity, dtype=self.dtype)
        X = S.astype(self.dtype, copy=False)
        if self.normalize_rows:
            X = _l2_normalize_rows_np(X)

        if self.backend == "torch":
            labels, _ = kmeans_fit_predict_torch(
                X,
                self.n_clusters,
                n_init=self.n_init,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state,
                device=self.device,
            )
        elif self.backend == "numpy":
            labels, _ = kmeans_fit_predict_np(
                X,
                self.n_clusters,
                n_init=self.n_init,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state,
            )
        else:
            raise ValueError("backend must be 'numpy' or 'torch'.")

        clusters: list[list[EntityT]] = [[] for _ in range(self.n_clusters)]
        for i, lab in enumerate(labels.tolist()):
            clusters[int(lab)].append(entities[i])
        return [c for c in clusters if c]


class SpectralClustering(ClusterBase[EntityT]):
    """Spectral clustering using the (precomputed or computed) similarity matrix as affinity."""

    def __init__(
        self,
        n_clusters: int,
        *,
        n_init: int = 10,
        max_iter_kmeans: int = 200,
        tol_kmeans: float = 1e-4,
        random_state: int = 0,
        normalize_affinity: bool = True,
        n_neighbors: Optional[int] = 20,
        backend: str = "numpy",  # "numpy" | "torch"
        device: str = "cpu",
        dtype: np.dtype = np.float32,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter_kmeans = int(max_iter_kmeans)
        self.tol_kmeans = float(tol_kmeans)
        self.random_state = int(random_state)
        self.normalize_affinity = bool(normalize_affinity)
        self.n_neighbors = n_neighbors
        self.backend = backend.lower().strip()
        self.device = device
        self.dtype = dtype

    def _spectral_embedding_numpy(self, W: np.ndarray) -> np.ndarray:
        W = W.astype(self.dtype, copy=False)
        np.fill_diagonal(W, 1.0)
        if self.normalize_affinity:
            W = 0.5 * (W + W.T)

        if sp is not None and spla is not None:
            return self._spectral_embedding_scipy_sparse(W)

        # Dense fallback (O(n^3)).
        d = np.sum(W, axis=1)
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        L = np.eye(W.shape[0], dtype=W.dtype) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
        evals, evecs = np.linalg.eigh(L)
        U = evecs[:, : self.n_clusters]
        return _l2_normalize_rows_np(U)

    def _spectral_embedding_scipy_sparse(self, W: np.ndarray) -> np.ndarray:
        assert sp is not None and spla is not None

        n = W.shape[0]
        np.fill_diagonal(W, 0.0)

        if self.n_neighbors is None or self.n_neighbors >= n - 1:
            W_sp = sp.csr_matrix(W.astype(self.dtype))
        else:
            k = int(self.n_neighbors)
            rows: list[int] = []
            cols: list[int] = []
            data: list[float] = []
            for i in range(n):
                row = W[i]
                idx = np.argpartition(row, -k)[-k:]
                for j in idx:
                    if i == j:
                        continue
                    val = float(row[j])
                    if val <= 0.0:
                        continue
                    rows.append(i)
                    cols.append(int(j))
                    data.append(val)
            W_sp = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=self.dtype)
            W_sp = W_sp.maximum(W_sp.T)

        W_sp = W_sp + sp.eye(n, dtype=self.dtype, format="csr")
        d = np.array(W_sp.sum(axis=1)).ravel()
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        D_inv_sqrt = sp.diags(d_inv_sqrt, format="csr")
        L = sp.eye(n, dtype=self.dtype, format="csr") - D_inv_sqrt @ W_sp @ D_inv_sqrt

        evals, evecs = spla.eigsh(L, k=self.n_clusters, which="SA")
        order = np.argsort(evals)
        U = evecs[:, order].astype(self.dtype, copy=False)
        return _l2_normalize_rows_np(U)

    def _spectral_embedding_torch(self, W_np: np.ndarray) -> np.ndarray:
        if torch is None:
            raise RuntimeError("PyTorch is not installed.")
        dev = _torch_device(self.device)

        torch.manual_seed(self.random_state)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)

        W = torch.tensor(W_np, dtype=torch.float32, device=dev)
        n = W.shape[0]
        W.fill_diagonal_(1.0)
        if self.normalize_affinity:
            W = 0.5 * (W + W.T)

        d = W.sum(dim=1)
        d_inv_sqrt = torch.rsqrt(torch.clamp(d, min=1e-12))
        L = torch.eye(n, dtype=W.dtype, device=dev) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]

        evals, evecs = torch.linalg.eigh(L)
        U = evecs[:, : self.n_clusters]
        U = U / (torch.norm(U, dim=1, keepdim=True) + 1e-12)
        return U.detach().cpu().numpy().astype(self.dtype, copy=False)

    def cluster(self, entities: Sequence[EntityT], similarity: SimilarityFn[EntityT]) -> list[list[EntityT]]:
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        S = _extract_similarity_matrix(entities, similarity, dtype=self.dtype)

        if self.backend == "torch":
            U = self._spectral_embedding_torch(S.copy())
        elif self.backend == "numpy":
            U = self._spectral_embedding_numpy(S.copy())
        else:
            raise ValueError("backend must be 'numpy' or 'torch'.")

        labels, _ = kmeans_fit_predict_np(
            U,
            self.n_clusters,
            n_init=self.n_init,
            max_iter=self.max_iter_kmeans,
            tol=self.tol_kmeans,
            random_state=self.random_state,
        )

        clusters: list[list[EntityT]] = [[] for _ in range(self.n_clusters)]
        for i, lab in enumerate(labels.tolist()):
            clusters[int(lab)].append(entities[i])
        return [c for c in clusters if c]


# =============================================================================
# Synthetic data + similarities
# =============================================================================


@dataclass(frozen=True)
class TextEntity:
    """Benchmark entity.

    `id` is stable and allows mapping into precomputed similarity matrices.
    """

    id: int
    text: str
    token_set: frozenset[str]


@dataclass(frozen=True)
class SyntheticTextConfig:
    n_clusters: int = 10
    cluster_size: int = 50
    prototype_vocab_size: int = 30
    background_vocab_size: int = 250
    text_len: int = 60
    p_in_cluster: float = 0.75
    p_background: float = 0.20
    p_cross_cluster: float = 0.05
    dropout_prob: float = 0.10
    seed: int = 0


def generate_synthetic_texts(cfg: SyntheticTextConfig) -> tuple[list[TextEntity], np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_clusters * cfg.cluster_size

    background_vocab = [f"bg_{i}" for i in range(cfg.background_vocab_size)]
    cluster_vocabs = [[f"c{c}_t{i}" for i in range(cfg.prototype_vocab_size)] for c in range(cfg.n_clusters)]

    token_choices = np.array(["cluster", "background", "cross"], dtype=object)
    probs = np.array([cfg.p_in_cluster, cfg.p_background, cfg.p_cross_cluster], dtype=np.float64)
    probs = probs / probs.sum()

    entities: list[TextEntity] = []
    labels = np.empty(n, dtype=np.int32)

    idx = 0
    for c in range(cfg.n_clusters):
        for _ in range(cfg.cluster_size):
            labels[idx] = c

            tokens: list[str] = []
            choices = rng.choice(token_choices, size=cfg.text_len, p=probs)
            for choice in choices:
                if choice == "cluster":
                    tok = cluster_vocabs[c][int(rng.integers(0, cfg.prototype_vocab_size))]
                    if rng.random() < cfg.dropout_prob:
                        tok = background_vocab[int(rng.integers(0, cfg.background_vocab_size))]
                    tokens.append(tok)
                elif choice == "background":
                    tokens.append(background_vocab[int(rng.integers(0, cfg.background_vocab_size))])
                else:
                    other = int(rng.integers(0, cfg.n_clusters - 1))
                    if other >= c:
                        other += 1
                    tokens.append(cluster_vocabs[other][int(rng.integers(0, cfg.prototype_vocab_size))])

            text = " ".join(tokens)
            token_set = frozenset(tokens)
            entities.append(TextEntity(id=idx, text=text, token_set=token_set))
            idx += 1

    return entities, labels


def token_set_similarity_matrix(
    entities: Sequence[TextEntity],
    *,
    method: str = "jaccard",
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Compute similarity matrix for token-set similarities (Jaccard or Dice).

    Uses SciPy sparse matmul if available; otherwise uses a pure-Python loop.
    """
    method = method.lower().strip()
    if method not in {"jaccard", "dice"}:
        raise ValueError("method must be 'jaccard' or 'dice'.")

    n = len(entities)
    if n == 0:
        return np.empty((0, 0), dtype=dtype)

    token_sets = [e.token_set for e in entities]
    sizes = np.array([len(s) for s in token_sets], dtype=np.int32)

    if sp is not None:
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        data: list[int] = []
        for i, s in enumerate(token_sets):
            for tok in s:
                j = vocab.get(tok)
                if j is None:
                    j = len(vocab)
                    vocab[tok] = j
                rows.append(i)
                cols.append(j)
                data.append(1)
        X = sp.csr_matrix((data, (rows, cols)), shape=(n, len(vocab)), dtype=np.uint8)
        inter = (X @ X.T).astype(np.float32).toarray()
    else:
        inter = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            inter[i, i] = float(sizes[i])
            si = token_sets[i]
            for j in range(i + 1, n):
                v = float(len(si & token_sets[j]))
                inter[i, j] = v
                inter[j, i] = v

    if method == "jaccard":
        union = sizes[:, None].astype(np.float32) + sizes[None, :].astype(np.float32) - inter
        S = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    else:
        denom = sizes[:, None].astype(np.float32) + sizes[None, :].astype(np.float32)
        S = np.divide(2.0 * inter, denom, out=np.zeros_like(inter), where=denom > 0)

    np.fill_diagonal(S, 1.0)
    return S.astype(dtype, copy=False)


# =============================================================================
# Metrics
# =============================================================================


def _comb2(x: np.ndarray) -> np.ndarray:
    return x * (x - 1) // 2


def adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Adjusted Rand Index (ARI), dependency-free."""
    lt = np.asarray(labels_true, dtype=np.int64)
    lp = np.asarray(labels_pred, dtype=np.int64)
    if lt.shape != lp.shape:
        raise ValueError("labels_true and labels_pred must have the same shape.")
    n = lt.size
    if n < 2:
        return 1.0

    _, lt = np.unique(lt, return_inverse=True)
    _, lp = np.unique(lp, return_inverse=True)

    n_true = int(lt.max() + 1)
    n_pred = int(lp.max() + 1)

    idx = lt * n_pred + lp
    cont = np.bincount(idx, minlength=n_true * n_pred).reshape(n_true, n_pred)

    sum_comb_c = float(_comb2(cont).sum())
    sum_comb_rows = float(_comb2(cont.sum(axis=1)).sum())
    sum_comb_cols = float(_comb2(cont.sum(axis=0)).sum())
    comb_n = float(n * (n - 1) / 2)

    expected = (sum_comb_rows * sum_comb_cols) / comb_n if comb_n > 0 else 0.0
    max_index = 0.5 * (sum_comb_rows + sum_comb_cols)
    denom = max_index - expected
    if denom == 0.0:
        return 0.0
    return float((sum_comb_c - expected) / denom)


def pairwise_f1(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Pairwise F1 via contingency counts (no O(n^2) pair enumeration)."""
    lt = np.asarray(labels_true, dtype=np.int64)
    lp = np.asarray(labels_pred, dtype=np.int64)
    if lt.shape != lp.shape:
        raise ValueError("labels_true and labels_pred must have the same shape.")
    n = lt.size
    if n < 2:
        return 1.0

    _, lt = np.unique(lt, return_inverse=True)
    _, lp = np.unique(lp, return_inverse=True)
    n_true = int(lt.max() + 1)
    n_pred = int(lp.max() + 1)

    idx = lt * n_pred + lp
    cont = np.bincount(idx, minlength=n_true * n_pred).reshape(n_true, n_pred)

    tp = float(_comb2(cont).sum())
    pred_pos = float(_comb2(cont.sum(axis=0)).sum())
    true_pos = float(_comb2(cont.sum(axis=1)).sum())

    precision = tp / pred_pos if pred_pos > 0 else 0.0
    recall = tp / true_pos if true_pos > 0 else 0.0
    return float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0


# =============================================================================
# Benchmarking + report
# =============================================================================


@dataclass(frozen=True)
class BenchmarkScenario:
    name: str
    data_cfg: SyntheticTextConfig
    similarity: str  # "jaccard" | "dice"
    cc_threshold: Optional[float] = None
    qc_threshold: Optional[float] = None


@dataclass(frozen=True)
class AlgorithmResult:
    ari: float
    pairwise_f1: float
    n_clusters_pred: int
    seconds: float


@dataclass(frozen=True)
class ScenarioResult:
    scenario: BenchmarkScenario
    n_entities: int
    n_clusters_true: int
    similarity_seconds: float
    algorithms: Mapping[str, AlgorithmResult]


def _mean_std(x: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _fmt_mean_std(x: Sequence[float], digits: int = 4) -> str:
    m, s = _mean_std(x)
    if len(x) <= 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def _clusters_to_labels_by_id(clusters: Sequence[Sequence[TextEntity]], n: int) -> np.ndarray:
    labels = np.empty(n, dtype=np.int32)
    for lab, cluster in enumerate(clusters):
        for e in cluster:
            labels[e.id] = lab
    return labels


def tune_thresholds_on_seed(
    scenario: BenchmarkScenario,
    *,
    seed: int,
    threshold_grid: np.ndarray,
    clustering_tries: int = 2,
) -> BenchmarkScenario:
    """Tune CC and QC thresholds on one dataset realization (by ARI)."""
    entities, labels_true = generate_synthetic_texts(dataclasses.replace(scenario.data_cfg, seed=seed))
    S = token_set_similarity_matrix(entities, method=scenario.similarity)
    sim = MatrixSimilarity(S, index_of=lambda e: e.id)

    best_cc_t = scenario.cc_threshold
    best_qc_t = scenario.qc_threshold
    best_cc_ari = -1.0
    best_qc_ari = -1.0

    # ConnectedComponents threshold tuning
    for t in threshold_grid:
        cc = ConnectedComponents(threshold_connected_component=float(t))
        clusters = cc.connect(entities, sim)
        pred = _clusters_to_labels_by_id(clusters, len(entities))
        ari = adjusted_rand_index(labels_true, pred)
        if ari > best_cc_ari:
            best_cc_ari = ari
            best_cc_t = float(t)

    # QuickCluster threshold tuning
    for t in threshold_grid:
        qc = QuickCluster(
            clustering_tries=clustering_tries,
            similarity_threshold=float(t),
            random_state=seed,
        )
        clusters = qc.cluster(entities, sim)
        pred = _clusters_to_labels_by_id(clusters, len(entities))
        ari = adjusted_rand_index(labels_true, pred)
        if ari > best_qc_ari:
            best_qc_ari = ari
            best_qc_t = float(t)

    return dataclasses.replace(scenario, cc_threshold=best_cc_t, qc_threshold=best_qc_t)


def benchmark_once(
    scenario: BenchmarkScenario,
    *,
    seed: int,
    clustering_tries: int,
    kmeans_backend: str,
    spectral_backend: str,
    device: str,
    disable_spectral: bool,
) -> ScenarioResult:
    entities, labels_true = generate_synthetic_texts(dataclasses.replace(scenario.data_cfg, seed=seed))

    t0 = time.perf_counter()
    S = token_set_similarity_matrix(entities, method=scenario.similarity)
    sim_seconds = time.perf_counter() - t0

    sim = MatrixSimilarity(S, index_of=lambda e: e.id)

    cc_thr = float(scenario.cc_threshold if scenario.cc_threshold is not None else 0.0)
    qc_thr = float(scenario.qc_threshold if scenario.qc_threshold is not None else 0.5)

    algorithms: dict[str, Any] = {
        "ConnectedComponents": ConnectedComponents(threshold_connected_component=cc_thr),
        "QuickCluster": QuickCluster(
            clustering_tries=clustering_tries,
            similarity_threshold=qc_thr,
            random_state=seed,
        ),
        "KMeans": KMeansClustering(
            n_clusters=scenario.data_cfg.n_clusters,
            n_init=5,
            max_iter=200,
            random_state=seed,
            backend=kmeans_backend,
            device=device,
        ),
    }
    if not disable_spectral:
        algorithms["Spectral"] = SpectralClustering(
            n_clusters=scenario.data_cfg.n_clusters,
            n_init=5,
            max_iter_kmeans=200,
            random_state=seed,
            n_neighbors=20,
            backend=spectral_backend,
            device=device,
        )

    results: dict[str, AlgorithmResult] = {}

    # Reduce timing noise due to GC.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for name, algo in algorithms.items():
            t1 = time.perf_counter()
            if isinstance(algo, ConnectedComponents):
                clusters = algo.connect(entities, sim)
            else:
                clusters = algo.cluster(entities, sim)
            elapsed = time.perf_counter() - t1

            labels_pred = _clusters_to_labels_by_id(clusters, len(entities))
            ari = adjusted_rand_index(labels_true, labels_pred)
            f1 = pairwise_f1(labels_true, labels_pred)

            results[name] = AlgorithmResult(
                ari=float(ari),
                pairwise_f1=float(f1),
                n_clusters_pred=int(len(clusters)),
                seconds=float(elapsed),
            )
    finally:
        if gc_was_enabled:
            gc.enable()

    return ScenarioResult(
        scenario=scenario,
        n_entities=len(entities),
        n_clusters_true=int(scenario.data_cfg.n_clusters),
        similarity_seconds=float(sim_seconds),
        algorithms=results,
    )


def benchmark(
    scenarios: Sequence[BenchmarkScenario],
    *,
    repeats: int,
    seed: int,
    tune_thresholds: bool,
    clustering_tries: int,
    kmeans_backend: str,
    spectral_backend: str,
    device: str,
    disable_spectral: bool,
) -> tuple[list[BenchmarkScenario], list[list[ScenarioResult]]]:
    # Optional threshold tuning on a dedicated seed.
    tuned_scenarios: list[BenchmarkScenario] = []
    if tune_thresholds:
        grid = np.linspace(0.05, 0.50, 19, dtype=np.float32)
        tune_seed = seed
        for sc in scenarios:
            tuned_scenarios.append(
                tune_thresholds_on_seed(sc, seed=tune_seed, threshold_grid=grid, clustering_tries=clustering_tries)
            )
    else:
        tuned_scenarios = list(scenarios)

    # Evaluation repeats use seeds seed+1, seed+2, ...
    runs: list[list[ScenarioResult]] = []
    for r in range(repeats):
        run_seed = seed + 1 + r
        run_results: list[ScenarioResult] = []
        for sc in tuned_scenarios:
            run_results.append(
                benchmark_once(
                    sc,
                    seed=run_seed,
                    clustering_tries=clustering_tries,
                    kmeans_backend=kmeans_backend,
                    spectral_backend=spectral_backend,
                    device=device,
                    disable_spectral=disable_spectral,
                )
            )
        runs.append(run_results)

    return tuned_scenarios, runs


def aggregate_report(
    tuned_scenarios: Sequence[BenchmarkScenario],
    runs: Sequence[Sequence[ScenarioResult]],
    *,
    tune_thresholds: bool,
    clustering_tries: int,
    kmeans_backend: str,
    spectral_backend: str,
    device: str,
    disable_spectral: bool,
) -> str:
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    pyver = sys.version.replace("\n", " ")
    npver = np.__version__
    scipy_ver = getattr(scipy, "__version__", "not installed")
    torch_ver = getattr(torch, "__version__", "not installed")

    lines: list[str] = []
    lines.append("# Clustering Benchmark Report")
    lines.append("")
    lines.append(f"- Generated: {now}")
    lines.append(f"- Python: `{pyver}`")
    lines.append(f"- NumPy: `{npver}`")
    lines.append(f"- SciPy: `{scipy_ver}`")
    lines.append(f"- PyTorch: `{torch_ver}`")
    lines.append(f"- Platform: `{platform.platform()}`")
    lines.append(f"- CPU cores (os.cpu_count): `{os.cpu_count()}`")
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("Run this script with:")
    lines.append("")
    lines.append("```bash")
    lines.append("python clustering_module.py --repeats 5 --seed 0 --tune-thresholds")
    lines.append("```")
    lines.append("")
    lines.append("Recommended (for speed): install SciPy. Optional: install PyTorch for CUDA acceleration.")
    lines.append("")
    lines.append("## Methods")
    lines.append("")
    lines.append("### Data generation")
    lines.append(
        "Synthetic texts are generated with known ground-truth clusters. Each cluster has a private prototype "
        "vocabulary and each document mixes prototype tokens with background tokens and cross-cluster noise."
    )
    lines.append("")
    lines.append("### Similarity")
    lines.append("- Jaccard: |A∩B| / |A∪B| on token sets")
    lines.append("- Dice: 2|A∩B| / (|A|+|B|) on token sets")
    lines.append("")
    lines.append("### Algorithms")
    lines.append("")
    lines.append("- **ConnectedComponents**: graph edges for sim(u,v) > threshold; clusters are connected components.")
    lines.append(
        "- **QuickCluster**: randomized pivoting algorithm (Definition 2.2 in TR1412). "
        "We discretize fuzzy similarities with a threshold and run multiple times, then union co-clustering relations."
    )
    lines.append(
        "- **KMeans**: k-means over similarity-row feature vectors x_i=[d(i,0),...,d(i,n-1)]. "
        f"Backend: `{kmeans_backend}` (device `{device}`)."
    )
    if not disable_spectral:
        lines.append(
            "- **Spectral**: normalized Laplacian eigen-embedding on affinity matrix, followed by k-means. "
            f"Backend: `{spectral_backend}` (device `{device}`)."
        )
    lines.append("")
    lines.append("### Metrics")
    lines.append("- ARI (Adjusted Rand Index)")
    lines.append("- Pairwise F1 (pair co-clustering F1, computed from contingency counts)")
    lines.append("")
    lines.append("### Timing protocol")
    lines.append(
        "For each scenario we time (1) similarity matrix computation and (2) clustering time given the precomputed matrix. "
        "Each scenario is repeated multiple times with different random seeds. Garbage collection is disabled during timing."
    )
    lines.append("")
    if tune_thresholds:
        lines.append("### Hyperparameter tuning")
        lines.append(
            "Thresholds for ConnectedComponents and QuickCluster are tuned on a dedicated dataset realization (seed=`--seed`). "
            "Evaluation is then performed on fresh realizations (seeds `--seed + 1 ..`)."
        )
        lines.append("")
    lines.append("## Results")
    lines.append("")

    if not runs:
        return "\n".join(lines)

    n_repeats = len(runs)
    n_scenarios = len(runs[0])

    for i in range(n_scenarios):
        sc = tuned_scenarios[i]
        lines.append(f"### Scenario: {sc.name}")
        lines.append("")
        lines.append("**Dataset config**")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(dataclasses.asdict(sc.data_cfg), indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
        lines.append(f"- Similarity: `{sc.similarity}`")
        lines.append(f"- clustering_tries (QuickCluster): `{clustering_tries}`")
        lines.append(f"- ConnectedComponents threshold: `{sc.cc_threshold}`")
        lines.append(f"- QuickCluster threshold: `{sc.qc_threshold}`")
        lines.append("")

        sim_times = [runs[r][i].similarity_seconds for r in range(n_repeats)]
        lines.append(f"- Similarity matrix time (s): {_fmt_mean_std(sim_times, digits=4)}")
        lines.append("")

        algo_names = sorted(runs[0][i].algorithms.keys())
        lines.append("| Algorithm | ARI | Pairwise F1 | #clusters | Time (s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for name in algo_names:
            aris = [runs[r][i].algorithms[name].ari for r in range(n_repeats)]
            f1s = [runs[r][i].algorithms[name].pairwise_f1 for r in range(n_repeats)]
            ks = [runs[r][i].algorithms[name].n_clusters_pred for r in range(n_repeats)]
            ts = [runs[r][i].algorithms[name].seconds for r in range(n_repeats)]
            lines.append(
                f"| {name} | {_fmt_mean_std(aris)} | {_fmt_mean_std(f1s)} | {np.mean(ks):.1f} | {_fmt_mean_std(ts)} |"
            )
        lines.append("")

    lines.append("## Notes & interpretation")
    lines.append("")
    lines.append(
        "- **Similarity cost dominates** for many practical tasks. The report separately times similarity-matrix computation "
        "to make this explicit."
    )
    lines.append("- **Connected components** can over-merge clusters via transitive links when noise creates bridging edges.")
    lines.append(
        "- **QuickCluster** can benefit from multiple tries: different random pivots may capture different local neighborhoods; "
        "the union step increases recall but may also increase over-merging."
    )
    lines.append("- **KMeans / Spectral** require a target k. In this benchmark we set k equal to the known ground truth.")
    lines.append("")
    return "\n".join(lines)


def build_default_scenarios() -> list[BenchmarkScenario]:
    base = SyntheticTextConfig(
        n_clusters=10,
        cluster_size=50,
        prototype_vocab_size=30,
        background_vocab_size=250,
        text_len=60,
        p_in_cluster=0.75,
        p_background=0.20,
        p_cross_cluster=0.05,
        dropout_prob=0.10,
        seed=0,
    )
    easy = dataclasses.replace(base, p_cross_cluster=0.02, dropout_prob=0.05)
    hard = dataclasses.replace(base, p_cross_cluster=0.10, dropout_prob=0.20)

    return [
        BenchmarkScenario(name="Easy (low cross-cluster noise)", data_cfg=easy, similarity="jaccard"),
        BenchmarkScenario(name="Medium (default noise)", data_cfg=base, similarity="jaccard"),
        BenchmarkScenario(name="Hard (high cross-cluster noise)", data_cfg=hard, similarity="jaccard"),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clustering module + reproducible benchmark report generator.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of evaluation repeats per scenario.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed (also used for threshold tuning).")
    parser.add_argument("--output", type=str, default="clustering_benchmark_report.md", help="Output markdown path.")
    parser.add_argument("--tune-thresholds", action="store_true", help="Tune CC/QC thresholds on a dedicated seed.")
    parser.add_argument("--clustering-tries", type=int, default=2, help="QuickCluster number of randomized runs.")
    parser.add_argument(
        "--kmeans-backend", type=str, default="numpy", choices=["numpy", "torch"], help="Backend for KMeans."
    )
    parser.add_argument(
        "--spectral-backend", type=str, default="numpy", choices=["numpy", "torch"], help="Backend for Spectral."
    )
    parser.add_argument("--device", type=str, default="cpu", help="Torch device: cpu or cuda (if using torch backend).")
    parser.add_argument("--disable-spectral", action="store_true", help="Disable spectral clustering.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    scenarios = build_default_scenarios()
    tuned_scenarios, runs = benchmark(
        scenarios,
        repeats=args.repeats,
        seed=args.seed,
        tune_thresholds=args.tune_thresholds,
        clustering_tries=args.clustering_tries,
        kmeans_backend=args.kmeans_backend,
        spectral_backend=args.spectral_backend,
        device=args.device,
        disable_spectral=args.disable_spectral,
    )

    report = aggregate_report(
        tuned_scenarios,
        runs,
        tune_thresholds=args.tune_thresholds,
        clustering_tries=args.clustering_tries,
        kmeans_backend=args.kmeans_backend,
        spectral_backend=args.spectral_backend,
        device=args.device,
        disable_spectral=args.disable_spectral,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Wrote report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
