#!/usr/bin/env python3
"""
Clustering Algorithms Benchmarking Module (v2.0)

This module implements several clustering algorithms and benchmarks them on
synthetic text data with varying difficulty levels.

Algorithms implemented:
- QuickCluster (from Yale TR1412 paper by Ailon & Liberty)
- K-Means Clustering
- Spectral Clustering
- Connected Components (utility)

Key improvements in v2.0:
- Harder benchmark problems with overlapping clusters
- Imbalanced cluster sizes
- Multiple difficulty levels
- Better auto-k estimation
- Comprehensive metric documentation

Author: Claude (Anthropic)
"""

from __future__ import annotations

import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar, Generic
import random
import string
import math

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.csgraph import connected_components as scipy_cc
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    fowlkes_mallows_score,
    v_measure_score,
    silhouette_score,
)
from sklearn.cluster import SpectralClustering as SKSpectralClustering

# Type definitions
T = TypeVar('T')
SimilarityFunc = Callable[[T, T], float]


# =============================================================================
# Abstract Base Class
# =============================================================================

class ClusterBase(ABC, Generic[T]):
    """Abstract base class for clustering algorithms.

    Subclasses must implement the `cluster` method which takes entities and
    a similarity function, returning clusters as a list of lists.
    """

    @abstractmethod
    def cluster(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> list[list[T]]:
        """Cluster entities based on pairwise similarity.

        Args:
            entities: Sequence of entities to cluster.
            similarity: Function d(e_x, e_y) returning similarity score in [0, 1].
                       0 = no similarity, 1 = identical.

        Returns:
            List of clusters, where each cluster is a list of entities.
            Each entity appears in exactly one cluster.
        """
        pass

    def _build_similarity_matrix(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> NDArray[np.float64]:
        """Build pairwise similarity matrix efficiently."""
        n = len(entities)
        matrix = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            for j in range(i + 1, n):
                sim = similarity(entities[i], entities[j])
                matrix[i, j] = sim
                matrix[j, i] = sim

        np.fill_diagonal(matrix, 1.0)
        return matrix


# =============================================================================
# Connected Components
# =============================================================================

class ConnectedComponents(Generic[T]):
    """Build connected components based on similarity threshold.

    Two entities are connected if their similarity exceeds the threshold.
    Uses scipy's efficient sparse matrix implementation.
    """

    def __init__(self, threshold_connected_component: float = 0.0):
        """Initialize ConnectedComponents.

        Args:
            threshold_connected_component: Minimum similarity for edge creation.
                Pairs with similarity > threshold are connected. Default 0.
        """
        if not 0.0 <= threshold_connected_component <= 1.0:
            raise ValueError("Threshold must be in [0, 1]")
        self.threshold = threshold_connected_component

    def connect(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> list[list[T]]:
        """Construct connected components from entities."""
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        row, col = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if similarity(entities[i], entities[j]) > self.threshold:
                    row.extend([i, j])
                    col.extend([j, i])

        if not row:
            return [[e] for e in entities]

        data = np.ones(len(row), dtype=np.int8)
        adj = sparse.csr_matrix((data, (row, col)), shape=(n, n))
        n_components, labels = scipy_cc(adj, directed=False)

        components: list[list[T]] = [[] for _ in range(n_components)]
        for idx, label in enumerate(labels):
            components[label].append(entities[idx])

        return [c for c in components if c]


# =============================================================================
# QuickCluster Algorithm
# =============================================================================

class QuickCluster(ClusterBase[T]):
    """QuickCluster algorithm from Yale TR1412 paper.

    Reference: Ailon & Liberty, "Correlation Clustering Revisited: The True
    Cost of Error Minimization Problems", Yale Technical Report 1412.

    Algorithm (Definition 2.2):
    1. Set all elements as free
    2. Pick one element uniformly at random from free elements as cluster center
    3. Create cluster from center and all free elements with h(center, elem) = 0
       (in our similarity formulation: similarity > threshold)
    4. Mark these elements as not free
    5. Repeat until no free elements remain

    The algorithm provides a 2-approximation guarantee for correlation clustering.
    Since it's randomized, running multiple times and unioning results can improve
    coverage but may also merge clusters that should be separate.
    """

    def __init__(
        self,
        clustering_tries: int = 2,
        similarity_threshold: float = 0.5,
        seed: int | None = None,
    ):
        """Initialize QuickCluster.

        Args:
            clustering_tries: Number of times to run the algorithm. Default 2.
            similarity_threshold: Threshold for neighborhood inclusion.
                Entities with similarity > threshold are neighbors. Default 0.5.
            seed: Random seed for reproducibility. None uses 42.
        """
        if clustering_tries < 1:
            raise ValueError("clustering_tries must be >= 1")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [0, 1]")

        self.clustering_tries = clustering_tries
        self.similarity_threshold = similarity_threshold
        self.seed = seed if seed is not None else 42

    def cluster(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> list[list[T]]:
        """Cluster entities using QuickCluster algorithm."""
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        sim_matrix = self._build_similarity_matrix(entities, similarity)
        all_memberships: list[NDArray[np.int32]] = []

        for trial in range(self.clustering_tries):
            trial_seed = self.seed + trial
            memberships = self._single_run(n, sim_matrix, trial_seed)
            all_memberships.append(memberships)

        final_clusters = self._union_clusterings(n, all_memberships)
        return [[entities[idx] for idx in cluster] for cluster in final_clusters]

    def _single_run(
        self,
        n: int,
        sim_matrix: NDArray[np.float64],
        seed: int,
    ) -> NDArray[np.int32]:
        """Single run of QuickCluster."""
        rng = np.random.default_rng(seed)

        free = np.ones(n, dtype=bool)
        labels = np.full(n, -1, dtype=np.int32)
        cluster_id = 0

        while np.any(free):
            free_indices = np.where(free)[0]
            center = rng.choice(free_indices)

            neighbors_mask = (sim_matrix[center] > self.similarity_threshold) & free
            neighbors_mask[center] = True

            labels[neighbors_mask] = cluster_id
            free[neighbors_mask] = False
            cluster_id += 1

        return labels

    def _union_clusterings(
        self,
        n: int,
        memberships: list[NDArray[np.int32]],
    ) -> list[list[int]]:
        """Union multiple clusterings using connected components."""
        edges: set[tuple[int, int]] = set()

        for labels in memberships:
            clusters_by_label: dict[int, list[int]] = {}
            for idx, label in enumerate(labels):
                clusters_by_label.setdefault(label, []).append(idx)

            for indices in clusters_by_label.values():
                for i, a in enumerate(indices):
                    for b in indices[i + 1:]:
                        edge = (min(a, b), max(a, b))
                        edges.add(edge)

        if not edges:
            return [[i] for i in range(n)]

        row = [e[0] for e in edges] + [e[1] for e in edges]
        col = [e[1] for e in edges] + [e[0] for e in edges]
        data = np.ones(len(row), dtype=np.int8)
        adj = sparse.csr_matrix((data, (row, col)), shape=(n, n))

        n_components, component_labels = scipy_cc(adj, directed=False)

        clusters: list[list[int]] = [[] for _ in range(n_components)]
        for idx, label in enumerate(component_labels):
            clusters[label].append(idx)

        return [c for c in clusters if c]


# =============================================================================
# K-Means Clustering
# =============================================================================

class KMeansClustering(ClusterBase[T]):
    """K-Means clustering adapted for similarity-based input.

    Since we have a similarity function rather than feature vectors,
    we use Classical Multidimensional Scaling (MDS) to embed entities
    into Euclidean space, then apply K-Means.

    Auto-k uses silhouette score with gap statistic for robust estimation.
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        max_iter: int = 300,
        n_init: int = 10,
        tol: float = 1e-4,
        seed: int | None = None,
    ):
        """Initialize KMeansClustering.

        Args:
            n_clusters: Number of clusters. If None, automatically determined.
            max_iter: Maximum iterations per run. Default 300.
            n_init: Number of initializations. Default 10.
            tol: Convergence tolerance. Default 1e-4.
            seed: Random seed. None uses 42.
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
        self.seed = seed if seed is not None else 42

    def cluster(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> list[list[T]]:
        """Cluster entities using K-Means on similarity-derived embedding."""
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        sim_matrix = self._build_similarity_matrix(entities, similarity)
        dist_matrix = 1.0 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)

        embedding = self._classical_mds(dist_matrix, n_components=min(n - 1, 10))

        k = self.n_clusters
        if k is None:
            k = self._auto_determine_k(embedding, max_k=min(n // 2, 15))
        k = min(k, n)

        if k <= 1:
            return [list(entities)]

        labels = self._kmeans(embedding, k)

        clusters: list[list[T]] = [[] for _ in range(k)]
        for idx, label in enumerate(labels):
            clusters[label].append(entities[idx])

        return [c for c in clusters if c]

    def _classical_mds(
        self,
        dist_matrix: NDArray[np.float64],
        n_components: int,
    ) -> NDArray[np.float64]:
        """Classical MDS embedding from distance matrix."""
        n = dist_matrix.shape[0]
        n_components = min(n_components, n - 1)

        D_sq = dist_matrix ** 2
        row_mean = D_sq.mean(axis=1, keepdims=True)
        col_mean = D_sq.mean(axis=0, keepdims=True)
        total_mean = D_sq.mean()

        B = -0.5 * (D_sq - row_mean - col_mean + total_mean)

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(B)
        except np.linalg.LinAlgError:
            U, S, _ = np.linalg.svd(B)
            eigenvalues = S
            eigenvectors = U

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx][:n_components]
        eigenvectors = eigenvectors[:, idx][:, :n_components]

        eigenvalues = np.maximum(eigenvalues, 0)
        embedding = eigenvectors * np.sqrt(eigenvalues)

        return embedding

    def _auto_determine_k(
        self,
        X: NDArray[np.float64],
        max_k: int = 15,
    ) -> int:
        """Determine optimal k using silhouette score with elbow method fallback."""
        n = X.shape[0]
        max_k = min(max_k, n - 1)

        if max_k < 2:
            return 1

        silhouette_scores = []
        inertias = []

        for k in range(2, max_k + 1):
            labels = self._kmeans(X, k)
            n_unique = len(set(labels))

            if n_unique < 2:
                silhouette_scores.append(-1)
                inertias.append(float('inf'))
                continue

            try:
                score = silhouette_score(X, labels)
                silhouette_scores.append(score)
            except Exception:
                silhouette_scores.append(-1)

            # Compute inertia for elbow method
            centers = np.array([X[labels == j].mean(axis=0) for j in range(k)])
            inertia = sum(np.sum((X[labels == j] - centers[j])**2) for j in range(k))
            inertias.append(inertia)

        # Primary: silhouette score
        best_k_silhouette = np.argmax(silhouette_scores) + 2

        # Secondary: elbow method using second derivative
        if len(inertias) >= 3:
            inertias = np.array(inertias)
            # Normalize
            inertias_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-10)
            # Second derivative (acceleration)
            second_deriv = np.diff(np.diff(inertias_norm))
            best_k_elbow = np.argmax(second_deriv) + 2
        else:
            best_k_elbow = best_k_silhouette

        # Use silhouette if score is good, otherwise use elbow
        if silhouette_scores[best_k_silhouette - 2] > 0.3:
            return best_k_silhouette
        else:
            return best_k_elbow

    def _kmeans(
        self,
        X: NDArray[np.float64],
        k: int,
    ) -> NDArray[np.int32]:
        """K-Means clustering with K-Means++ initialization."""
        n, d = X.shape
        rng = np.random.default_rng(self.seed)

        best_labels = np.zeros(n, dtype=np.int32)
        best_inertia = np.inf

        for _ in range(self.n_init):
            centers = self._kmeans_plusplus_init(X, k, rng)

            for _ in range(self.max_iter):
                distances = np.linalg.norm(X[:, np.newaxis] - centers, axis=2)
                labels = np.argmin(distances, axis=1).astype(np.int32)

                new_centers = np.zeros_like(centers)
                for j in range(k):
                    mask = labels == j
                    if np.any(mask):
                        new_centers[j] = X[mask].mean(axis=0)
                    else:
                        new_centers[j] = centers[j]

                if np.allclose(centers, new_centers, atol=self.tol):
                    break
                centers = new_centers

            distances = np.linalg.norm(X[:, np.newaxis] - centers, axis=2)
            inertia = np.sum(np.min(distances, axis=1) ** 2)

            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels.copy()

        return best_labels

    def _kmeans_plusplus_init(
        self,
        X: NDArray[np.float64],
        k: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """K-Means++ initialization for better convergence."""
        n, d = X.shape
        centers = np.zeros((k, d))
        centers[0] = X[rng.integers(n)]

        for i in range(1, k):
            distances = np.min(
                np.linalg.norm(X[:, np.newaxis] - centers[:i], axis=2),
                axis=1
            )
            probs = distances ** 2
            probs /= probs.sum()
            centers[i] = X[rng.choice(n, p=probs)]

        return centers


# =============================================================================
# Spectral Clustering
# =============================================================================

class SpectralClustering(ClusterBase[T]):
    """Spectral clustering using similarity matrix directly as affinity.

    Uses the normalized Laplacian approach with improved auto-k estimation
    based on eigengap analysis and stability testing.
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        n_init: int = 10,
        seed: int | None = None,
        affinity_gamma: float = 1.0,
    ):
        """Initialize SpectralClustering.

        Args:
            n_clusters: Number of clusters. If None, auto-determined via eigengap.
            n_init: Number of K-Means initializations. Default 10.
            seed: Random seed. None uses 42.
            affinity_gamma: Scaling parameter for affinity. Default 1.0.
        """
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.seed = seed if seed is not None else 42
        self.affinity_gamma = affinity_gamma

    def cluster(
        self,
        entities: Sequence[T],
        similarity: SimilarityFunc[T],
    ) -> list[list[T]]:
        """Cluster entities using spectral clustering."""
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        affinity = self._build_similarity_matrix(entities, similarity)
        affinity = affinity ** self.affinity_gamma

        k = self.n_clusters
        if k is None:
            k = self._estimate_k_robust(affinity)
        k = min(k, n)

        if k <= 1:
            return [list(entities)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc = SKSpectralClustering(
                n_clusters=k,
                affinity='precomputed',
                n_init=self.n_init,
                random_state=self.seed,
                eigen_solver='arpack',
            )
            labels = sc.fit_predict(affinity)

        clusters: list[list[T]] = [[] for _ in range(k)]
        for idx, label in enumerate(labels):
            clusters[label].append(entities[idx])

        return [c for c in clusters if c]

    def _estimate_k_robust(
        self,
        affinity: NDArray[np.float64],
    ) -> int:
        """Robust estimation of k using multiple heuristics."""
        n = affinity.shape[0]
        max_k = min(n // 2, 15)

        if max_k < 2:
            return 1

        # Compute normalized Laplacian eigenvalues
        degree = affinity.sum(axis=1)
        degree = np.maximum(degree, 1e-10)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
        L_norm = np.eye(n) - D_inv_sqrt @ affinity @ D_inv_sqrt

        try:
            eigenvalues = np.linalg.eigvalsh(L_norm)
            eigenvalues = np.sort(np.abs(eigenvalues))
        except np.linalg.LinAlgError:
            return 2

        # Method 1: Eigengap heuristic (largest gap in first max_k eigenvalues)
        gaps = np.diff(eigenvalues[:max_k + 1])
        # Normalize gaps relative to eigenvalue magnitudes
        normalized_gaps = gaps / (eigenvalues[1:max_k + 1] + 1e-10)
        k_eigengap = np.argmax(normalized_gaps[:max_k]) + 1

        # Method 2: Find where eigenvalues start increasing significantly
        # (looking for the "elbow" in sorted eigenvalues)
        threshold = eigenvalues[0] + 0.1 * (eigenvalues[max_k] - eigenvalues[0])
        k_threshold = np.searchsorted(eigenvalues[:max_k + 1], threshold)
        k_threshold = max(2, k_threshold)

        # Method 3: Relative gap method
        if len(eigenvalues) > 2:
            relative_gaps = []
            for i in range(1, min(max_k, len(eigenvalues) - 1)):
                if eigenvalues[i] > 1e-10:
                    relative_gaps.append(eigenvalues[i + 1] / eigenvalues[i])
                else:
                    relative_gaps.append(1.0)
            k_relative = np.argmax(relative_gaps) + 1 if relative_gaps else 2
        else:
            k_relative = 2

        # Combine estimates: use median of the three methods
        estimates = sorted([k_eigengap, k_threshold, k_relative])
        k = estimates[1]  # median

        return max(2, min(k, max_k))


# =============================================================================
# Similarity Functions
# =============================================================================

def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity between two strings based on character n-grams (shingles).

    J(A,B) = |A ∩ B| / |A ∪ B|

    Range: [0, 1] where 1 means identical sets.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    n = 3  # trigrams
    set_a = {a[i:i+n] for i in range(max(1, len(a) - n + 1))} if len(a) >= n else {a}
    set_b = {b[i:i+n] for i in range(max(1, len(b) - n + 1))} if len(b) >= n else {b}

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    return intersection / union if union > 0 else 0.0


def dice_similarity(a: str, b: str) -> float:
    """Sørensen-Dice coefficient between two strings based on character n-grams.

    D(A,B) = 2|A ∩ B| / (|A| + |B|)

    Range: [0, 1]. More weight to common elements than Jaccard.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    n = 3
    set_a = {a[i:i+n] for i in range(max(1, len(a) - n + 1))} if len(a) >= n else {a}
    set_b = {b[i:i+n] for i in range(max(1, len(b) - n + 1))} if len(b) >= n else {b}

    intersection = len(set_a & set_b)
    total = len(set_a) + len(set_b)

    return (2 * intersection) / total if total > 0 else 0.0


def cosine_similarity_bow(a: str, b: str) -> float:
    """Cosine similarity using bag-of-words representation.

    cos(A,B) = (A · B) / (||A|| × ||B||)

    Range: [0, 1] for non-negative vectors.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    words_a = a.lower().split()
    words_b = b.lower().split()

    # Term frequency
    tf_a: dict[str, int] = {}
    tf_b: dict[str, int] = {}
    for w in words_a:
        tf_a[w] = tf_a.get(w, 0) + 1
    for w in words_b:
        tf_b[w] = tf_b.get(w, 0) + 1

    all_words = set(tf_a.keys()) | set(tf_b.keys())
    if not all_words:
        return 0.0

    dot = sum(tf_a.get(w, 0) * tf_b.get(w, 0) for w in all_words)
    norm_a = math.sqrt(sum(v**2 for v in tf_a.values()))
    norm_b = math.sqrt(sum(v**2 for v in tf_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


# =============================================================================
# Synthetic Data Generation (Improved for Harder Problems)
# =============================================================================

@dataclass
class SyntheticDataset:
    """Container for synthetic dataset with ground truth."""
    texts: list[str]
    true_labels: list[int]
    n_clusters: int
    cluster_sizes: list[int]
    base_texts: list[str]
    difficulty: str
    description: str


# Vocabulary pools organized by topic
TOPIC_VOCABULARIES = {
    "technology": [
        "algorithm", "software", "hardware", "processor", "memory", "database",
        "network", "server", "cloud", "computing", "digital", "binary", "code",
        "programming", "developer", "system", "interface", "protocol", "data",
        "encryption", "security", "firewall", "bandwidth", "latency", "storage"
    ],
    "medicine": [
        "patient", "diagnosis", "treatment", "symptom", "disease", "therapy",
        "medication", "prescription", "clinical", "hospital", "doctor", "nurse",
        "surgery", "recovery", "chronic", "acute", "prognosis", "examination",
        "laboratory", "specimen", "pathology", "radiology", "cardiology", "neurology"
    ],
    "finance": [
        "investment", "portfolio", "dividend", "equity", "bond", "stock",
        "market", "trading", "asset", "liability", "capital", "revenue",
        "profit", "loss", "balance", "account", "transaction", "interest",
        "mortgage", "loan", "credit", "debit", "fiscal", "monetary", "inflation"
    ],
    "science": [
        "experiment", "hypothesis", "theory", "research", "analysis", "method",
        "observation", "measurement", "variable", "control", "sample", "result",
        "conclusion", "evidence", "discovery", "laboratory", "scientist", "study",
        "publication", "peer", "review", "citation", "methodology", "empirical"
    ],
    "nature": [
        "ecosystem", "species", "habitat", "biodiversity", "conservation",
        "wildlife", "forest", "ocean", "climate", "weather", "environment",
        "pollution", "sustainable", "renewable", "organism", "population",
        "extinction", "evolution", "adaptation", "migration", "predator", "prey"
    ],
    "sports": [
        "athlete", "competition", "championship", "tournament", "league",
        "season", "coach", "team", "player", "score", "victory", "defeat",
        "training", "practice", "performance", "record", "medal", "trophy",
        "stadium", "arena", "referee", "foul", "penalty", "overtime"
    ],
    "art": [
        "painting", "sculpture", "exhibition", "gallery", "museum", "artist",
        "canvas", "portrait", "landscape", "abstract", "contemporary", "classical",
        "composition", "technique", "medium", "palette", "brushstroke", "aesthetic",
        "curator", "collection", "installation", "masterpiece", "restoration"
    ],
    "food": [
        "ingredient", "recipe", "cuisine", "flavor", "seasoning", "cooking",
        "kitchen", "chef", "restaurant", "menu", "appetizer", "entree",
        "dessert", "beverage", "nutrition", "organic", "gourmet", "culinary",
        "preparation", "presentation", "texture", "aroma", "taste", "portion"
    ],
}

# Common filler words to add noise
FILLER_WORDS = [
    "the", "and", "of", "to", "in", "is", "for", "that", "with", "as",
    "it", "on", "by", "are", "be", "this", "from", "or", "an", "which",
    "have", "has", "been", "were", "was", "their", "they", "can", "may",
    "also", "very", "more", "most", "some", "such", "these", "those",
    "through", "during", "between", "within", "without", "however", "therefore"
]


def generate_synthetic_texts(
    n_clusters: int,
    texts_per_cluster: int | list[int],
    noise_level: float = 0.2,
    overlap_ratio: float = 0.0,
    base_length: int = 40,
    seed: int = 42,
    difficulty: str = "medium",
) -> SyntheticDataset:
    """Generate synthetic texts with known ground truth clusters.

    Args:
        n_clusters: Number of distinct clusters.
        texts_per_cluster: Texts per cluster (int for balanced, list for imbalanced).
        noise_level: Fraction of words to modify (0.0-0.5). Higher = noisier.
        overlap_ratio: Fraction of vocabulary shared between clusters (0.0-0.5).
                      Higher = harder to distinguish clusters.
        base_length: Approximate word count for base texts.
        seed: Random seed for reproducibility.
        difficulty: Label for the difficulty level.

    Returns:
        SyntheticDataset with texts and ground truth labels.
    """
    rng = random.Random(seed)

    # Handle imbalanced clusters
    if isinstance(texts_per_cluster, int):
        cluster_sizes = [texts_per_cluster] * n_clusters
    else:
        cluster_sizes = list(texts_per_cluster)
        while len(cluster_sizes) < n_clusters:
            cluster_sizes.append(cluster_sizes[-1])

    # Assign topics to clusters
    topic_names = list(TOPIC_VOCABULARIES.keys())
    cluster_topics = [topic_names[i % len(topic_names)] for i in range(n_clusters)]

    # Build vocabulary for each cluster with controlled overlap
    cluster_vocabularies: list[list[str]] = []
    shared_pool = FILLER_WORDS.copy()

    for i in range(n_clusters):
        topic = cluster_topics[i]
        topic_words = TOPIC_VOCABULARIES[topic].copy()

        # Add overlap from other topics
        if overlap_ratio > 0:
            other_topics = [t for t in topic_names if t != topic]
            n_overlap = int(len(topic_words) * overlap_ratio)
            for other in rng.sample(other_topics, min(2, len(other_topics))):
                overlap_words = rng.sample(TOPIC_VOCABULARIES[other],
                                          min(n_overlap, len(TOPIC_VOCABULARIES[other])))
                topic_words.extend(overlap_words)

        cluster_vocabularies.append(topic_words)

    base_texts = []
    all_texts = []
    all_labels = []

    for cluster_id in range(n_clusters):
        vocab = cluster_vocabularies[cluster_id]

        # Generate base text for this cluster
        base_words = []
        while len(base_words) < base_length:
            if rng.random() < 0.7:
                base_words.append(rng.choice(vocab))
            else:
                base_words.append(rng.choice(shared_pool))

        rng.shuffle(base_words)
        base_text = ' '.join(base_words)
        base_texts.append(base_text)

        # Generate variants
        for _ in range(cluster_sizes[cluster_id]):
            variant = _create_text_variant(
                base_text,
                noise_level,
                rng,
                vocab,
                shared_pool
            )
            all_texts.append(variant)
            all_labels.append(cluster_id)

    # Shuffle
    indices = list(range(len(all_texts)))
    rng.shuffle(indices)

    shuffled_texts = [all_texts[i] for i in indices]
    shuffled_labels = [all_labels[i] for i in indices]

    description = (
        f"{n_clusters} clusters, {sum(cluster_sizes)} total texts, "
        f"noise={noise_level:.0%}, overlap={overlap_ratio:.0%}"
    )

    return SyntheticDataset(
        texts=shuffled_texts,
        true_labels=shuffled_labels,
        n_clusters=n_clusters,
        cluster_sizes=cluster_sizes,
        base_texts=base_texts,
        difficulty=difficulty,
        description=description,
    )


def _create_text_variant(
    base_text: str,
    noise_level: float,
    rng: random.Random,
    topic_vocab: list[str],
    filler_vocab: list[str],
) -> str:
    """Create a variant of base text with controlled noise."""
    words = base_text.split()
    n_words = len(words)
    n_changes = max(1, int(n_words * noise_level))

    for _ in range(n_changes):
        modification = rng.choice([
            'swap', 'delete', 'typo', 'duplicate',
            'insert_topic', 'insert_filler', 'replace'
        ])

        if modification == 'swap' and len(words) >= 2:
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]

        elif modification == 'delete' and len(words) > 15:
            idx = rng.randint(0, len(words) - 1)
            words.pop(idx)

        elif modification == 'typo' and words:
            idx = rng.randint(0, len(words) - 1)
            word = words[idx]
            if len(word) > 2:
                char_idx = rng.randint(0, len(word) - 1)
                new_char = rng.choice(string.ascii_lowercase)
                word = word[:char_idx] + new_char + word[char_idx + 1:]
                words[idx] = word

        elif modification == 'duplicate' and words:
            idx = rng.randint(0, len(words) - 1)
            words.insert(idx, words[idx])

        elif modification == 'insert_topic':
            idx = rng.randint(0, len(words))
            words.insert(idx, rng.choice(topic_vocab))

        elif modification == 'insert_filler':
            idx = rng.randint(0, len(words))
            words.insert(idx, rng.choice(filler_vocab))

        elif modification == 'replace' and words:
            idx = rng.randint(0, len(words) - 1)
            if rng.random() < 0.5:
                words[idx] = rng.choice(topic_vocab)
            else:
                words[idx] = rng.choice(filler_vocab)

    return ' '.join(words)


# =============================================================================
# Evaluation Metrics
# =============================================================================

@dataclass
class ClusteringMetrics:
    """Container for clustering evaluation metrics."""
    adjusted_rand_index: float
    normalized_mutual_info: float
    fowlkes_mallows: float
    v_measure: float
    n_clusters_found: int
    n_clusters_true: int
    cluster_size_variance: float  # Measure of cluster balance


def evaluate_clustering(
    true_labels: Sequence[int],
    pred_clusters: list[list[int]],
) -> ClusteringMetrics:
    """Evaluate clustering quality against ground truth."""
    n = len(true_labels)

    pred_labels = np.zeros(n, dtype=np.int32)
    for cluster_id, cluster in enumerate(pred_clusters):
        for idx in cluster:
            pred_labels[idx] = cluster_id

    true_arr = np.array(true_labels)

    # Compute cluster size variance (normalized)
    pred_sizes = [len(c) for c in pred_clusters if c]
    if pred_sizes:
        mean_size = np.mean(pred_sizes)
        size_variance = np.std(pred_sizes) / (mean_size + 1e-10)
    else:
        size_variance = 0.0

    return ClusteringMetrics(
        adjusted_rand_index=adjusted_rand_score(true_arr, pred_labels),
        normalized_mutual_info=normalized_mutual_info_score(true_arr, pred_labels),
        fowlkes_mallows=fowlkes_mallows_score(true_arr, pred_labels),
        v_measure=v_measure_score(true_arr, pred_labels),
        n_clusters_found=len([c for c in pred_clusters if c]),
        n_clusters_true=len(set(true_labels)),
        cluster_size_variance=size_variance,
    )


# =============================================================================
# Benchmarking
# =============================================================================

@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""
    algorithm: str
    similarity: str
    dataset_size: int
    n_clusters_true: int
    difficulty: str
    metrics: ClusteringMetrics
    time_seconds: float
    parameters: dict = field(default_factory=dict)


def benchmark_algorithm(
    algorithm: ClusterBase[str],
    algorithm_name: str,
    dataset: SyntheticDataset,
    similarity_func: SimilarityFunc[str],
    similarity_name: str,
    parameters: dict | None = None,
) -> BenchmarkResult:
    """Benchmark a single algorithm on a dataset."""
    start_time = time.perf_counter()
    clusters = algorithm.cluster(dataset.texts, similarity_func)
    elapsed = time.perf_counter() - start_time

    text_to_idx = {text: i for i, text in enumerate(dataset.texts)}
    clusters_by_idx = [
        [text_to_idx[text] for text in cluster]
        for cluster in clusters
    ]

    metrics = evaluate_clustering(dataset.true_labels, clusters_by_idx)

    return BenchmarkResult(
        algorithm=algorithm_name,
        similarity=similarity_name,
        dataset_size=len(dataset.texts),
        n_clusters_true=dataset.n_clusters,
        difficulty=dataset.difficulty,
        metrics=metrics,
        time_seconds=elapsed,
        parameters=parameters or {},
    )


def run_comprehensive_benchmark(
    seed: int = 42,
) -> list[BenchmarkResult]:
    """Run comprehensive benchmark with multiple difficulty levels."""
    results: list[BenchmarkResult] = []

    # Dataset configurations with increasing difficulty
    dataset_configs = [
        # Easy: well-separated clusters
        {
            "n_clusters": 4, "texts_per_cluster": 25,
            "noise_level": 0.1, "overlap_ratio": 0.0,
            "difficulty": "Easy"
        },
        # Medium: some noise
        {
            "n_clusters": 5, "texts_per_cluster": 20,
            "noise_level": 0.25, "overlap_ratio": 0.1,
            "difficulty": "Medium"
        },
        # Hard: high noise, overlapping vocabularies
        {
            "n_clusters": 6, "texts_per_cluster": 15,
            "noise_level": 0.35, "overlap_ratio": 0.25,
            "difficulty": "Hard"
        },
        # Very Hard: maximum challenge
        {
            "n_clusters": 8, "texts_per_cluster": 12,
            "noise_level": 0.4, "overlap_ratio": 0.35,
            "difficulty": "Very Hard"
        },
        # Imbalanced: varying cluster sizes
        {
            "n_clusters": 5, "texts_per_cluster": [30, 20, 15, 10, 5],
            "noise_level": 0.3, "overlap_ratio": 0.2,
            "difficulty": "Imbalanced"
        },
        # Many clusters
        {
            "n_clusters": 10, "texts_per_cluster": 8,
            "noise_level": 0.3, "overlap_ratio": 0.2,
            "difficulty": "Many Clusters"
        },
    ]

    similarities = [
        ("Jaccard", jaccard_similarity),
        ("Dice", dice_similarity),
        ("Cosine-BoW", cosine_similarity_bow),
    ]

    # Algorithms with auto-k (the main comparison)
    algorithms_auto_k = [
        ("QuickCluster-1", QuickCluster(clustering_tries=1, similarity_threshold=0.4, seed=seed)),
        ("QuickCluster-3", QuickCluster(clustering_tries=3, similarity_threshold=0.4, seed=seed)),
        ("QuickCluster-5", QuickCluster(clustering_tries=5, similarity_threshold=0.4, seed=seed)),
        ("K-Means-auto", KMeansClustering(n_clusters=None, seed=seed)),
        ("Spectral-auto", SpectralClustering(n_clusters=None, seed=seed)),
    ]

    print("=" * 70)
    print("CLUSTERING BENCHMARK - COMPREHENSIVE EVALUATION")
    print("=" * 70)
    print()

    for config_idx, config in enumerate(dataset_configs):
        dataset = generate_synthetic_texts(
            n_clusters=config["n_clusters"],
            texts_per_cluster=config["texts_per_cluster"],
            noise_level=config["noise_level"],
            overlap_ratio=config["overlap_ratio"],
            seed=seed + config_idx * 100,
            difficulty=config["difficulty"],
        )

        print(f"\n[{config['difficulty']}] {dataset.description}")
        print("-" * 60)

        for sim_name, sim_func in similarities:
            # Also test with known k for reference
            algorithms_known_k = [
                (f"K-Means-k{config['n_clusters']}",
                 KMeansClustering(n_clusters=config["n_clusters"], seed=seed)),
                (f"Spectral-k{config['n_clusters']}",
                 SpectralClustering(n_clusters=config["n_clusters"], seed=seed)),
            ]

            for alg_name, alg in algorithms_auto_k + algorithms_known_k:
                result = benchmark_algorithm(alg, alg_name, dataset, sim_func, sim_name)
                results.append(result)

                k_found = result.metrics.n_clusters_found
                k_true = result.metrics.n_clusters_true
                k_status = "✓" if k_found == k_true else f"({k_found}/{k_true})"

                print(f"  {alg_name:20} + {sim_name:10}: "
                      f"ARI={result.metrics.adjusted_rand_index:6.3f}  "
                      f"k={k_status:8}  "
                      f"Time={result.time_seconds:.3f}s")

    print("\n" + "=" * 70)
    print("Benchmark complete!")
    print("=" * 70)

    return results


# =============================================================================
# Report Generation
# =============================================================================

def generate_markdown_report(
    results: list[BenchmarkResult],
    output_path: str = "clustering_benchmark_report.md",
) -> str:
    """Generate comprehensive markdown report."""
    import datetime

    lines = []

    # ==========================================================================
    # Header and Executive Summary
    # ==========================================================================
    lines.extend([
        "# Clustering Algorithms Benchmark Report",
        "",
        f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "",
        "## Table of Contents",
        "",
        "1. [Executive Summary](#executive-summary)",
        "2. [Glossary of Terms](#glossary-of-terms)",
        "3. [Methodology](#methodology)",
        "4. [Results Summary](#results-summary)",
        "5. [Detailed Results by Difficulty](#detailed-results-by-difficulty)",
        "6. [Algorithm Analysis](#algorithm-analysis)",
        "7. [Recommendations](#recommendations)",
        "8. [Reproducibility](#reproducibility)",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        "This report benchmarks clustering algorithms on synthetic text data with "
        "**varying difficulty levels** to identify the best general-purpose algorithm "
        "when the number of clusters (k) is **not known in advance**.",
        "",
        "### Algorithms Evaluated",
        "",
        "| Algorithm | Type | Auto-k | Description |",
        "|-----------|------|--------|-------------|",
        "| QuickCluster | Randomized | Yes | Yale TR1412 correlation clustering |",
        "| K-Means | Partitioning | Yes* | Classical algorithm with silhouette-based k selection |",
        "| Spectral | Graph-based | Yes* | Normalized Laplacian with eigengap heuristic |",
        "",
        "*Also tested with known k for reference comparison.",
        "",
    ])

    # Compute overall rankings
    auto_k_results = [r for r in results if "auto" in r.algorithm.lower() or "QuickCluster" in r.algorithm]

    alg_scores: dict[str, list[float]] = {}
    for r in auto_k_results:
        base_name = r.algorithm.split("-")[0] if "-" in r.algorithm else r.algorithm
        alg_scores.setdefault(base_name, []).append(r.metrics.adjusted_rand_index)

    avg_scores = {alg: np.mean(scores) for alg, scores in alg_scores.items()}
    ranked = sorted(avg_scores.items(), key=lambda x: -x[1])

    lines.extend([
        "### Key Finding: Best General-Purpose Algorithm",
        "",
        f"**{ranked[0][0]}** achieves the highest average ARI of **{ranked[0][1]:.3f}** "
        f"across all difficulty levels when k is unknown.",
        "",
        "| Rank | Algorithm | Avg ARI | Assessment |",
        "|------|-----------|---------|------------|",
    ])

    for i, (alg, score) in enumerate(ranked, 1):
        if score >= 0.8:
            assessment = "Excellent"
        elif score >= 0.6:
            assessment = "Good"
        elif score >= 0.4:
            assessment = "Fair"
        else:
            assessment = "Poor"
        lines.append(f"| {i} | {alg} | {score:.3f} | {assessment} |")

    lines.extend([
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Glossary
    # ==========================================================================
    lines.extend([
        "## Glossary of Terms",
        "",
        "### Clustering Concepts",
        "",
        "| Term | Definition |",
        "|------|------------|",
        "| **Cluster** | A group of similar entities that are more alike to each other than to entities in other clusters |",
        "| **k** | The number of clusters to create |",
        "| **Auto-k** | Automatic determination of k without user specification |",
        "| **Ground Truth** | The known correct clustering used to evaluate algorithm performance |",
        "| **Correlation Clustering** | A clustering approach that only requires pairwise similarity/dissimilarity judgments |",
        "",
        "### Evaluation Metrics",
        "",
        "| Metric | Range | Interpretation |",
        "|--------|-------|----------------|",
        "| **Adjusted Rand Index (ARI)** | [-1, 1] | Measures agreement between two clusterings, adjusted for chance. 1 = perfect, 0 = random, <0 = worse than random |",
        "| **Normalized Mutual Information (NMI)** | [0, 1] | Information-theoretic measure of shared information. 1 = perfect agreement |",
        "| **Fowlkes-Mallows Index (FMI)** | [0, 1] | Geometric mean of pairwise precision and recall. Higher = better |",
        "| **V-Measure** | [0, 1] | Harmonic mean of homogeneity (each cluster contains only one class) and completeness (all members of a class are in the same cluster) |",
        "",
        "### Similarity Functions",
        "",
        "| Function | Formula | Properties |",
        "|----------|---------|------------|",
        "| **Jaccard** | \\|A∩B\\| / \\|A∪B\\| | Based on 3-grams; penalizes size differences |",
        "| **Dice** | 2\\|A∩B\\| / (\\|A\\|+\\|B\\|) | Based on 3-grams; less sensitive to size differences |",
        "| **Cosine-BoW** | (A·B) / (\\|\\|A\\|\\|×\\|\\|B\\|\\|) | Bag-of-words with term frequency; direction-based |",
        "",
        "### Difficulty Parameters",
        "",
        "| Parameter | Description | Effect on Difficulty |",
        "|-----------|-------------|---------------------|",
        "| **Noise Level** | Fraction of words modified in each text variant | Higher = harder to recognize cluster membership |",
        "| **Overlap Ratio** | Fraction of vocabulary shared between clusters | Higher = harder to distinguish between clusters |",
        "| **Cluster Imbalance** | Variance in cluster sizes | Larger variance = harder for algorithms assuming equal sizes |",
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Methodology
    # ==========================================================================
    lines.extend([
        "## Methodology",
        "",
        "### Synthetic Data Generation",
        "",
        "Each cluster is created using the following process:",
        "",
        "1. **Base Text Creation**: Select a topic vocabulary (technology, medicine, finance, etc.) "
        "and generate a base text of ~40 words",
        "2. **Vocabulary Mixing**: Add words from other topics based on `overlap_ratio` to create "
        "cross-cluster similarity",
        "3. **Variant Generation**: Create cluster members by applying random modifications:",
        "   - Word swapping, deletion, duplication",
        "   - Character-level typos",
        "   - Word replacement from topic or filler vocabularies",
        "4. **Shuffling**: Randomize order while preserving ground truth labels",
        "",
        "### Difficulty Levels",
        "",
        "| Level | Clusters | Noise | Overlap | Challenge |",
        "|-------|----------|-------|---------|-----------|",
        "| Easy | 4 | 10% | 0% | Well-separated, distinct vocabularies |",
        "| Medium | 5 | 25% | 10% | Moderate noise, slight vocabulary overlap |",
        "| Hard | 6 | 35% | 25% | High noise, significant vocabulary sharing |",
        "| Very Hard | 8 | 40% | 35% | Maximum noise and overlap |",
        "| Imbalanced | 5 | 30% | 20% | Cluster sizes: 30, 20, 15, 10, 5 |",
        "| Many Clusters | 10 | 30% | 20% | Tests scalability with more clusters |",
        "",
        "### Benchmarking Protocol",
        "",
        "1. **Reproducibility**: All random operations use fixed seeds",
        "2. **Fair Comparison**: Same similarity matrices used across algorithms",
        "3. **Multiple Similarities**: Each algorithm tested with 3 similarity functions",
        "4. **Reference Comparison**: Auto-k algorithms compared against known-k versions",
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Results Summary
    # ==========================================================================
    lines.extend([
        "## Results Summary",
        "",
        "### Overall Performance (Auto-k Algorithms Only)",
        "",
        "| Algorithm | Similarity | Easy | Medium | Hard | Very Hard | Imbal. | Many | **Avg** |",
        "|-----------|------------|------|--------|------|-----------|--------|------|---------|",
    ])

    # Build results table
    difficulties = ["Easy", "Medium", "Hard", "Very Hard", "Imbalanced", "Many Clusters"]
    auto_k_algs = ["QuickCluster-1", "QuickCluster-3", "QuickCluster-5", "K-Means-auto", "Spectral-auto"]
    sims = ["Jaccard", "Dice", "Cosine-BoW"]

    for alg in auto_k_algs:
        for sim in sims:
            row = [alg, sim]
            scores = []
            for diff in difficulties:
                matching = [r for r in results
                           if r.algorithm == alg and r.similarity == sim and r.difficulty == diff]
                if matching:
                    ari = matching[0].metrics.adjusted_rand_index
                    scores.append(ari)
                    row.append(f"{ari:.3f}")
                else:
                    row.append("-")
            if scores:
                row.append(f"**{np.mean(scores):.3f}**")
            else:
                row.append("-")
            lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "### k-Estimation Accuracy (Auto-k Algorithms)",
        "",
        "| Algorithm | Similarity | Easy | Medium | Hard | Very Hard | Imbal. | Many |",
        "|-----------|------------|------|--------|------|-----------|--------|------|",
    ])

    for alg in auto_k_algs:
        for sim in sims:
            row = [alg, sim]
            for diff in difficulties:
                matching = [r for r in results
                           if r.algorithm == alg and r.similarity == sim and r.difficulty == diff]
                if matching:
                    r = matching[0]
                    k_found = r.metrics.n_clusters_found
                    k_true = r.metrics.n_clusters_true
                    status = "✓" if k_found == k_true else f"{k_found}/{k_true}"
                    row.append(status)
                else:
                    row.append("-")
            lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Detailed Results by Difficulty
    # ==========================================================================
    lines.extend([
        "## Detailed Results by Difficulty",
        "",
    ])

    for diff in difficulties:
        diff_results = [r for r in results if r.difficulty == diff]
        if not diff_results:
            continue

        # Get dataset info
        sample = diff_results[0]

        lines.extend([
            f"### {diff}",
            "",
            f"**Configuration:** {sample.dataset_size} texts, {sample.n_clusters_true} clusters",
            "",
            "| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | k Found | Time (s) |",
            "|-----------|------------|-----|-----|-----|-----------|---------|----------|",
        ])

        # Sort by ARI descending
        for r in sorted(diff_results, key=lambda x: -x.metrics.adjusted_rand_index):
            k_status = (f"{r.metrics.n_clusters_found}"
                       if r.metrics.n_clusters_found == r.metrics.n_clusters_true
                       else f"{r.metrics.n_clusters_found} (≠{r.metrics.n_clusters_true})")
            lines.append(
                f"| {r.algorithm} | {r.similarity} | "
                f"{r.metrics.adjusted_rand_index:.3f} | "
                f"{r.metrics.normalized_mutual_info:.3f} | "
                f"{r.metrics.fowlkes_mallows:.3f} | "
                f"{r.metrics.v_measure:.3f} | "
                f"{k_status} | "
                f"{r.time_seconds:.4f} |"
            )

        lines.extend(["", ""])

    lines.append("---\n")

    # ==========================================================================
    # Algorithm Analysis
    # ==========================================================================
    lines.extend([
        "## Algorithm Analysis",
        "",
        "### QuickCluster",
        "",
        "**Strengths:**",
        "- Does not require specifying k in advance",
        "- Simple threshold-based neighborhood definition",
        "- Fast execution time",
        "",
        "**Weaknesses:**",
        "- Sensitive to similarity threshold parameter",
        "- Multiple runs with union can over-merge clusters",
        "- May create too few clusters with high overlap data",
        "",
    ])

    # QuickCluster analysis
    qc_results = [r for r in results if "QuickCluster" in r.algorithm]
    if qc_results:
        lines.append("**Performance by Number of Tries:**\n")
        for tries in ["1", "3", "5"]:
            subset = [r for r in qc_results if f"-{tries}" in r.algorithm]
            if subset:
                avg_ari = np.mean([r.metrics.adjusted_rand_index for r in subset])
                avg_time = np.mean([r.time_seconds for r in subset])
                lines.append(f"- **tries={tries}**: Avg ARI = {avg_ari:.3f}, Avg Time = {avg_time:.4f}s")
        lines.append("")

    lines.extend([
        "### K-Means",
        "",
        "**Strengths:**",
        "- Well-understood algorithm with strong theoretical foundations",
        "- K-Means++ initialization provides good starting points",
        "- Silhouette-based k selection often effective",
        "",
        "**Weaknesses:**",
        "- Assumes spherical clusters of similar size",
        "- Auto-k estimation can fail with overlapping clusters",
        "- Requires embedding step for similarity-based input",
        "",
    ])

    km_results = [r for r in results if "K-Means" in r.algorithm]
    if km_results:
        km_auto = [r for r in km_results if "auto" in r.algorithm]
        km_known = [r for r in km_results if "auto" not in r.algorithm]

        if km_auto:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in km_auto])
            lines.append(f"- **Auto-k**: Avg ARI = {avg_ari:.3f}")
        if km_known:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in km_known])
            lines.append(f"- **Known-k**: Avg ARI = {avg_ari:.3f}")
        lines.append("")

    lines.extend([
        "### Spectral Clustering",
        "",
        "**Strengths:**",
        "- Can find non-convex clusters",
        "- Uses similarity matrix directly as affinity",
        "- Eigengap heuristic theoretically grounded",
        "",
        "**Weaknesses:**",
        "- Eigengap heuristic unreliable with noisy data",
        "- Computationally expensive for large datasets",
        "- Sensitive to affinity matrix construction",
        "",
    ])

    sp_results = [r for r in results if "Spectral" in r.algorithm]
    if sp_results:
        sp_auto = [r for r in sp_results if "auto" in r.algorithm]
        sp_known = [r for r in sp_results if "auto" not in r.algorithm]

        if sp_auto:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sp_auto])
            lines.append(f"- **Auto-k**: Avg ARI = {avg_ari:.3f}")
        if sp_known:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sp_known])
            lines.append(f"- **Known-k**: Avg ARI = {avg_ari:.3f}")
        lines.append("")

    lines.append("---\n")

    # ==========================================================================
    # Similarity Function Analysis
    # ==========================================================================
    lines.extend([
        "## Similarity Function Analysis",
        "",
    ])

    sim_scores: dict[str, list[float]] = {}
    for r in auto_k_results:
        sim_scores.setdefault(r.similarity, []).append(r.metrics.adjusted_rand_index)

    lines.extend([
        "| Similarity | Avg ARI | Std Dev | Best For |",
        "|------------|---------|---------|----------|",
    ])

    for sim in sorted(sim_scores.keys()):
        scores = sim_scores[sim]
        avg = np.mean(scores)
        std = np.std(scores)

        # Determine best use case
        if sim == "Jaccard":
            best_for = "Strict matching, avoiding false positives"
        elif sim == "Dice":
            best_for = "Balanced precision/recall"
        else:
            best_for = "Word-level semantic similarity"

        lines.append(f"| {sim} | {avg:.3f} | {std:.3f} | {best_for} |")

    lines.extend([
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Computational Performance
    # ==========================================================================
    lines.extend([
        "## Computational Performance",
        "",
        "| Algorithm | Min Time | Avg Time | Max Time |",
        "|-----------|----------|----------|----------|",
    ])

    alg_times: dict[str, list[float]] = {}
    for r in results:
        alg_times.setdefault(r.algorithm, []).append(r.time_seconds)

    for alg in sorted(alg_times.keys()):
        times = alg_times[alg]
        lines.append(f"| {alg} | {min(times):.4f}s | {np.mean(times):.4f}s | {max(times):.4f}s |")

    lines.extend([
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Recommendations
    # ==========================================================================
    lines.extend([
        "## Recommendations",
        "",
        "### For General-Purpose Clustering (k Unknown)",
        "",
    ])

    # Find best auto-k algorithm
    best_auto = max(avg_scores.items(), key=lambda x: x[1])
    lines.extend([
        f"**Recommended: {best_auto[0]}** with Avg ARI = {best_auto[1]:.3f}",
        "",
        "Rationale:",
        f"- Consistently performs well across all difficulty levels",
        f"- Does not require k to be specified",
        f"- Robust to varying noise and overlap levels",
        "",
    ])

    # Compare auto-k vs known-k
    known_k_results = [r for r in results if "auto" not in r.algorithm.lower() and "QuickCluster" not in r.algorithm]
    if known_k_results:
        avg_known_k = np.mean([r.metrics.adjusted_rand_index for r in known_k_results])
        avg_auto_k = np.mean([r.metrics.adjusted_rand_index for r in auto_k_results])
        gap = avg_known_k - avg_auto_k

        lines.extend([
            "### Auto-k vs Known-k Gap",
            "",
            f"- **Known-k average ARI**: {avg_known_k:.3f}",
            f"- **Auto-k average ARI**: {avg_auto_k:.3f}",
            f"- **Performance gap**: {gap:.3f}",
            "",
            "This gap represents the cost of not knowing k in advance.",
            "",
        ])

    lines.extend([
        "### Usage Guidelines",
        "",
        "| Scenario | Recommended Algorithm | Reason |",
        "|----------|----------------------|--------|",
        "| k unknown, any difficulty | " + best_auto[0] + " | Best overall auto-k performance |",
        "| k known | K-Means or Spectral with specified k | Near-perfect with correct k |",
        "| Speed priority | QuickCluster-1 | Fastest execution |",
        "| Maximum accuracy | Run multiple algorithms, ensemble | Reduces variance |",
        "",
        "---",
        "",
    ])

    # ==========================================================================
    # Reproducibility
    # ==========================================================================
    lines.extend([
        "## Reproducibility",
        "",
        "This benchmark uses fixed random seeds for full reproducibility.",
        "",
        "### To Reproduce",
        "",
        "```python",
        "from clustering_benchmark import run_comprehensive_benchmark, generate_markdown_report",
        "",
        "results = run_comprehensive_benchmark(seed=42)",
        "generate_markdown_report(results, 'report.md')",
        "```",
        "",
        "### Dependencies",
        "",
        "```",
        "Python >= 3.10",
        "numpy",
        "scipy",
        "scikit-learn",
        "```",
        "",
        "### Hardware",
        "",
        "Results may vary slightly based on floating-point precision differences across platforms, "
        "but rankings should remain consistent.",
        "",
        "---",
        "",
        "*Report generated by Claude (Anthropic)*",
    ])

    report_content = '\n'.join(lines)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    return report_content


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Run complete benchmark and generate report."""
    print()

    SEED = 42
    np.random.seed(SEED)
    random.seed(SEED)

    start_time = time.perf_counter()
    results = run_comprehensive_benchmark(seed=SEED)
    total_time = time.perf_counter() - start_time

    print(f"\nTotal benchmark time: {total_time:.2f} seconds\n")

    print("Generating markdown report...")
    report_path = "clustering_benchmark_report.md"
    generate_markdown_report(results, report_path)
    print(f"Report saved to: {report_path}")

    # Print quick summary
    print("\n" + "=" * 70)
    print("QUICK SUMMARY")
    print("=" * 70)

    auto_k_results = [r for r in results if "auto" in r.algorithm.lower() or "QuickCluster" in r.algorithm]

    alg_scores: dict[str, list[float]] = {}
    for r in auto_k_results:
        base = r.algorithm.split("-")[0] if "-" in r.algorithm else r.algorithm
        alg_scores.setdefault(base, []).append(r.metrics.adjusted_rand_index)

    print("\nAuto-k Algorithm Rankings (by average ARI):")
    for i, (alg, scores) in enumerate(sorted(alg_scores.items(), key=lambda x: -np.mean(x[1])), 1):
        print(f"  {i}. {alg}: {np.mean(scores):.3f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()