#!/usr/bin/env python3
"""
Clustering Algorithms Benchmarking Module

This module implements several clustering algorithms and benchmarks them on synthetic text data.

Algorithms implemented:
- QuickCluster (from Yale TR1412 paper by Ailon & Liberty)
- K-Means Clustering
- Spectral Clustering
- Connected Components (utility)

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

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.csgraph import connected_components as scipy_cc
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    fowlkes_mallows_score,
    v_measure_score,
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

        # Upper triangular computation
        for i in range(n):
            for j in range(i + 1, n):
                sim = similarity(entities[i], entities[j])
                matrix[i, j] = sim
                matrix[j, i] = sim

        # Diagonal is 1 (self-similarity)
        np.fill_diagonal(matrix, 1.0)
        return matrix


# =============================================================================
# Connected Components
# =============================================================================

class ConnectedComponents(Generic[T]):
    """Build connected components based on similarity threshold.

    Two entities are connected if their similarity exceeds the threshold.
    Uses Union-Find for efficient component construction.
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
        """Construct connected components from entities.

        Args:
            entities: Sequence of entities to partition.
            similarity: Pairwise similarity function.

        Returns:
            List of connected components, each containing entities.
        """
        n = len(entities)
        if n == 0:
            return []
        if n == 1:
            return [[entities[0]]]

        # Build adjacency matrix
        row, col = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if similarity(entities[i], entities[j]) > self.threshold:
                    row.extend([i, j])
                    col.extend([j, i])

        if not row:
            # No edges: each entity is its own component
            return [[e] for e in entities]

        # Build sparse adjacency matrix
        data = np.ones(len(row), dtype=np.int8)
        adj = sparse.csr_matrix((data, (row, col)), shape=(n, n))

        # Find connected components using scipy
        n_components, labels = scipy_cc(adj, directed=False)

        # Group entities by component
        components: list[list[T]] = [[] for _ in range(n_components)]
        for idx, label in enumerate(labels):
            components[label].append(entities[idx])

        return [c for c in components if c]  # Filter empty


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
    3. Create cluster from center and all free elements with similarity > threshold
    4. Mark these elements as not free
    5. Repeat until no free elements remain

    Since this is randomized, we run it multiple times and union the results.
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
            seed: Random seed for reproducibility. None for random.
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

        # Build similarity matrix once
        sim_matrix = self._build_similarity_matrix(entities, similarity)

        # Run multiple times and collect all cluster memberships
        all_memberships: list[NDArray[np.int32]] = []

        for trial in range(self.clustering_tries):
            # Deterministic seed for reproducibility
            trial_seed = self.seed + trial
            memberships = self._single_run(n, sim_matrix, trial_seed)
            all_memberships.append(memberships)

        # Union clustering: two elements are in same cluster if they were
        # together in ANY run
        final_clusters = self._union_clusterings(n, all_memberships)

        # Convert indices back to entities
        return [[entities[idx] for idx in cluster] for cluster in final_clusters]

    def _single_run(
        self,
        n: int,
        sim_matrix: NDArray[np.float64],
        seed: int,
    ) -> NDArray[np.int32]:
        """Single run of QuickCluster.

        Returns array of cluster labels.
        """
        rng = np.random.default_rng(seed)

        free = np.ones(n, dtype=bool)
        labels = np.full(n, -1, dtype=np.int32)
        cluster_id = 0

        while np.any(free):
            # Get indices of free elements
            free_indices = np.where(free)[0]

            # Pick random center from free elements
            center = rng.choice(free_indices)

            # Find neighborhood: center + all free elements with sim > threshold
            # In the paper, h(u,v)=0 means similar (we use sim > threshold)
            neighbors_mask = (sim_matrix[center] > self.similarity_threshold) & free
            neighbors_mask[center] = True  # Include center itself

            # Assign cluster
            labels[neighbors_mask] = cluster_id
            free[neighbors_mask] = False
            cluster_id += 1

        return labels

    def _union_clusterings(
        self,
        n: int,
        memberships: list[NDArray[np.int32]],
    ) -> list[list[int]]:
        """Union multiple clusterings using connected components.

        Two elements are in the same final cluster if they appeared together
        in at least one run.
        """
        # Build edge list: connect elements that were ever clustered together
        edges: set[tuple[int, int]] = set()

        for labels in memberships:
            # Group indices by cluster
            clusters_by_label: dict[int, list[int]] = {}
            for idx, label in enumerate(labels):
                clusters_by_label.setdefault(label, []).append(idx)

            # Add edges within each cluster
            for indices in clusters_by_label.values():
                for i, a in enumerate(indices):
                    for b in indices[i + 1:]:
                        edge = (min(a, b), max(a, b))
                        edges.add(edge)

        if not edges:
            # No connections: each element in own cluster
            return [[i] for i in range(n)]

        # Build sparse matrix and find connected components
        row = [e[0] for e in edges] + [e[1] for e in edges]
        col = [e[1] for e in edges] + [e[0] for e in edges]
        data = np.ones(len(row), dtype=np.int8)
        adj = sparse.csr_matrix((data, (row, col)), shape=(n, n))

        n_components, component_labels = scipy_cc(adj, directed=False)

        # Group indices by component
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
    we use the similarity matrix to embed entities and then apply K-Means.

    The embedding uses MDS-like approach: convert similarity to distance,
    then use spectral embedding for coordinates.
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        max_iter: int = 300,
        n_init: int = 10,
        tol: float = 1e-4,
        seed: int | None = None,
        auto_k_method: str = "silhouette",
    ):
        """Initialize KMeansClustering.

        Args:
            n_clusters: Number of clusters. If None, automatically determined.
            max_iter: Maximum iterations per run. Default 300.
            n_init: Number of initializations. Default 10.
            tol: Convergence tolerance. Default 1e-4.
            seed: Random seed. None for random.
            auto_k_method: Method for auto-determining k. "silhouette" or "elbow".
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
        self.seed = seed if seed is not None else 42
        self.auto_k_method = auto_k_method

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

        # Build similarity matrix
        sim_matrix = self._build_similarity_matrix(entities, similarity)

        # Convert to distance matrix (1 - similarity)
        dist_matrix = 1.0 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)

        # Embed using classical MDS
        embedding = self._classical_mds(dist_matrix, n_components=min(n - 1, 10))

        # Determine k
        k = self.n_clusters
        if k is None:
            k = self._auto_determine_k(embedding, max_k=min(n // 2, 10))
        k = min(k, n)

        if k <= 1:
            return [[e] for e in entities]

        # Run K-Means
        labels = self._kmeans(embedding, k)

        # Group entities by label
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

        # Double centering
        D_sq = dist_matrix ** 2
        row_mean = D_sq.mean(axis=1, keepdims=True)
        col_mean = D_sq.mean(axis=0, keepdims=True)
        total_mean = D_sq.mean()

        B = -0.5 * (D_sq - row_mean - col_mean + total_mean)

        # Eigendecomposition
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(B)
        except np.linalg.LinAlgError:
            # Fallback: use SVD
            U, S, _ = np.linalg.svd(B)
            eigenvalues = S
            eigenvectors = U

        # Sort descending and take top components
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx][:n_components]
        eigenvectors = eigenvectors[:, idx][:, :n_components]

        # Compute coordinates
        eigenvalues = np.maximum(eigenvalues, 0)  # Ensure non-negative
        embedding = eigenvectors * np.sqrt(eigenvalues)

        return embedding

    def _auto_determine_k(
        self,
        X: NDArray[np.float64],
        max_k: int = 10,
    ) -> int:
        """Automatically determine optimal k using silhouette score."""
        from sklearn.metrics import silhouette_score

        n = X.shape[0]
        max_k = min(max_k, n - 1)

        if max_k < 2:
            return 1

        best_k = 2
        best_score = -1.0

        for k in range(2, max_k + 1):
            labels = self._kmeans(X, k)
            n_unique = len(set(labels))
            if n_unique < 2:
                continue
            try:
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue

        return best_k

    def _kmeans(
        self,
        X: NDArray[np.float64],
        k: int,
    ) -> NDArray[np.int32]:
        """K-Means clustering implementation."""
        n, d = X.shape
        rng = np.random.default_rng(self.seed)

        best_labels = np.zeros(n, dtype=np.int32)
        best_inertia = np.inf

        for init in range(self.n_init):
            # K-Means++ initialization
            centers = self._kmeans_plusplus_init(X, k, rng)

            for _ in range(self.max_iter):
                # Assignment step
                distances = np.linalg.norm(X[:, np.newaxis] - centers, axis=2)
                labels = np.argmin(distances, axis=1).astype(np.int32)

                # Update step
                new_centers = np.zeros_like(centers)
                for j in range(k):
                    mask = labels == j
                    if np.any(mask):
                        new_centers[j] = X[mask].mean(axis=0)
                    else:
                        new_centers[j] = centers[j]

                # Check convergence
                if np.allclose(centers, new_centers, atol=self.tol):
                    break
                centers = new_centers

            # Compute inertia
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
        """K-Means++ initialization."""
        n, d = X.shape
        centers = np.zeros((k, d))

        # First center: random
        centers[0] = X[rng.integers(n)]

        for i in range(1, k):
            # Compute distances to nearest center
            distances = np.min(
                np.linalg.norm(X[:, np.newaxis] - centers[:i], axis=2),
                axis=1
            )
            # Sample proportional to distance squared
            probs = distances ** 2
            probs /= probs.sum()
            centers[i] = X[rng.choice(n, p=probs)]

        return centers


# =============================================================================
# Spectral Clustering
# =============================================================================

class SpectralClustering(ClusterBase[T]):
    """Spectral clustering using similarity matrix directly.

    Uses the normalized Laplacian approach:
    1. Build affinity matrix from similarities
    2. Compute normalized Laplacian
    3. Find k smallest eigenvectors
    4. Cluster in eigenspace using K-Means
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        eigen_solver: str = "arpack",
        n_init: int = 10,
        seed: int | None = None,
        affinity_gamma: float = 1.0,
    ):
        """Initialize SpectralClustering.

        Args:
            n_clusters: Number of clusters. If None, auto-determined.
            eigen_solver: Solver for eigendecomposition. "arpack" or "dense".
            n_init: Number of K-Means initializations. Default 10.
            seed: Random seed. None for random.
            affinity_gamma: Scaling parameter for affinity. Default 1.0.
        """
        self.n_clusters = n_clusters
        self.eigen_solver = eigen_solver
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

        # Build similarity matrix (this IS our affinity)
        affinity = self._build_similarity_matrix(entities, similarity)

        # Apply gamma scaling
        affinity = affinity ** self.affinity_gamma

        # Determine k
        k = self.n_clusters
        if k is None:
            k = self._estimate_k_from_eigenvalues(affinity)
        k = min(k, n)

        if k <= 1:
            return [[e] for e in entities]

        # Use sklearn's implementation for robustness
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc = SKSpectralClustering(
                n_clusters=k,
                affinity='precomputed',
                n_init=self.n_init,
                random_state=self.seed,
                eigen_solver=self.eigen_solver if n > 10 else 'dense',
            )
            labels = sc.fit_predict(affinity)

        # Group entities by label
        clusters: list[list[T]] = [[] for _ in range(k)]
        for idx, label in enumerate(labels):
            clusters[label].append(entities[idx])

        return [c for c in clusters if c]

    def _estimate_k_from_eigenvalues(
        self,
        affinity: NDArray[np.float64],
    ) -> int:
        """Estimate number of clusters from eigengap heuristic."""
        n = affinity.shape[0]

        # Compute normalized Laplacian
        degree = affinity.sum(axis=1)
        degree = np.maximum(degree, 1e-10)  # Avoid division by zero
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
        L_norm = np.eye(n) - D_inv_sqrt @ affinity @ D_inv_sqrt

        # Compute eigenvalues
        try:
            eigenvalues = np.linalg.eigvalsh(L_norm)
            eigenvalues = np.sort(eigenvalues)
        except np.linalg.LinAlgError:
            return 2

        # Find eigengap
        max_k = min(n // 2, 10)
        if max_k < 2:
            return 1

        gaps = np.diff(eigenvalues[:max_k + 1])
        k = np.argmax(gaps) + 1

        return max(2, min(k, max_k))


# =============================================================================
# Similarity Functions
# =============================================================================

def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity between two strings based on character n-grams."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    # Use 3-grams (shingles)
    n = 3
    set_a = {a[i:i+n] for i in range(len(a) - n + 1)} if len(a) >= n else {a}
    set_b = {b[i:i+n] for i in range(len(b) - n + 1)} if len(b) >= n else {b}

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    return intersection / union if union > 0 else 0.0


def dice_similarity(a: str, b: str) -> float:
    """Dice coefficient between two strings based on character n-grams."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    # Use 3-grams
    n = 3
    set_a = {a[i:i+n] for i in range(len(a) - n + 1)} if len(a) >= n else {a}
    set_b = {b[i:i+n] for i in range(len(b) - n + 1)} if len(b) >= n else {b}

    intersection = len(set_a & set_b)
    total = len(set_a) + len(set_b)

    return (2 * intersection) / total if total > 0 else 0.0


def cosine_similarity_tfidf(a: str, b: str) -> float:
    """Cosine similarity using word overlap."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    words_a = set(a.lower().split())
    words_b = set(b.lower().split())

    all_words = words_a | words_b
    if not all_words:
        return 0.0

    # Simple TF (binary)
    vec_a = np.array([1.0 if w in words_a else 0.0 for w in all_words])
    vec_b = np.array([1.0 if w in words_b else 0.0 for w in all_words])

    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


# =============================================================================
# Synthetic Data Generation
# =============================================================================

@dataclass
class SyntheticDataset:
    """Container for synthetic dataset with ground truth."""
    texts: list[str]
    true_labels: list[int]
    n_clusters: int
    cluster_sizes: list[int]
    base_texts: list[str]


def generate_synthetic_texts(
    n_clusters: int,
    texts_per_cluster: int,
    noise_level: float = 0.2,
    base_length: int = 50,
    seed: int = 42,
) -> SyntheticDataset:
    """Generate synthetic texts with known ground truth clusters.

    Each cluster has a base template, and variants are created by:
    - Adding/removing words
    - Swapping characters
    - Inserting typos

    Args:
        n_clusters: Number of distinct clusters.
        texts_per_cluster: Number of texts per cluster.
        noise_level: Fraction of modifications to apply. Default 0.2.
        base_length: Approximate word count for base texts. Default 50.
        seed: Random seed for reproducibility.

    Returns:
        SyntheticDataset with texts and ground truth labels.
    """
    rng = random.Random(seed)

    # Topics for generating distinct base texts
    topics = [
        "The advancement of artificial intelligence in healthcare diagnostics",
        "Climate change effects on coastal ecosystems and marine biodiversity",
        "Modern architectural designs incorporating sustainable materials",
        "Financial markets and algorithmic trading strategies",
        "Quantum computing applications in cryptography research",
        "Ancient civilizations and archaeological discoveries",
        "Renewable energy sources and grid infrastructure",
        "Space exploration and Mars colonization efforts",
        "Genomic medicine and personalized treatment approaches",
        "Urban planning and smart city technologies",
        "Machine learning models for natural language processing",
        "Oceanographic research and deep sea exploration",
        "Agricultural innovations and food security challenges",
        "Cybersecurity threats and network defense strategies",
        "Behavioral economics and consumer decision making",
    ]

    # Extend topics if needed
    while len(topics) < n_clusters:
        topics.append(f"Topic {len(topics) + 1} about various scientific advances")

    # Word pools for text generation
    common_words = [
        "the", "and", "of", "to", "in", "is", "for", "that", "with", "as",
        "it", "on", "by", "are", "be", "this", "from", "or", "an", "which",
        "have", "has", "been", "were", "was", "their", "they", "can", "may",
        "research", "study", "analysis", "development", "approach", "system",
        "method", "data", "model", "results", "technology", "process", "theory",
    ]

    base_texts = []
    all_texts = []
    all_labels = []
    cluster_sizes = []

    for cluster_id in range(n_clusters):
        # Generate base text for this cluster
        topic = topics[cluster_id % len(topics)]
        topic_words = topic.lower().split()

        # Build base text with topic-specific vocabulary
        base_words = topic_words.copy()
        while len(base_words) < base_length:
            if rng.random() < 0.7:
                base_words.append(rng.choice(topic_words))
            else:
                base_words.append(rng.choice(common_words))

        rng.shuffle(base_words)
        base_text = ' '.join(base_words)
        base_texts.append(base_text)

        # Generate variants
        cluster_texts = []
        for _ in range(texts_per_cluster):
            variant = _create_text_variant(base_text, noise_level, rng)
            cluster_texts.append(variant)
            all_texts.append(variant)
            all_labels.append(cluster_id)

        cluster_sizes.append(texts_per_cluster)

    # Shuffle while maintaining label correspondence
    indices = list(range(len(all_texts)))
    rng.shuffle(indices)

    shuffled_texts = [all_texts[i] for i in indices]
    shuffled_labels = [all_labels[i] for i in indices]

    return SyntheticDataset(
        texts=shuffled_texts,
        true_labels=shuffled_labels,
        n_clusters=n_clusters,
        cluster_sizes=cluster_sizes,
        base_texts=base_texts,
    )


def _create_text_variant(
    base_text: str,
    noise_level: float,
    rng: random.Random,
) -> str:
    """Create a variant of base text with controlled noise."""
    words = base_text.split()
    n_words = len(words)
    n_changes = max(1, int(n_words * noise_level))

    # Apply random modifications
    for _ in range(n_changes):
        modification = rng.choice(['swap', 'delete', 'typo', 'duplicate', 'insert'])

        if modification == 'swap' and len(words) >= 2:
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]

        elif modification == 'delete' and len(words) > 10:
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

        elif modification == 'insert':
            filler = rng.choice(['also', 'very', 'more', 'then', 'thus', 'hence'])
            idx = rng.randint(0, len(words))
            words.insert(idx, filler)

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


def evaluate_clustering(
    true_labels: Sequence[int],
    pred_clusters: list[list[int]],
) -> ClusteringMetrics:
    """Evaluate clustering quality against ground truth.

    Args:
        true_labels: Ground truth cluster assignments (by index).
        pred_clusters: Predicted clusters as lists of entity indices.

    Returns:
        ClusteringMetrics with various quality scores.
    """
    n = len(true_labels)

    # Convert predicted clusters to label array
    pred_labels = np.zeros(n, dtype=np.int32)
    for cluster_id, cluster in enumerate(pred_clusters):
        for idx in cluster:
            pred_labels[idx] = cluster_id

    true_arr = np.array(true_labels)

    return ClusteringMetrics(
        adjusted_rand_index=adjusted_rand_score(true_arr, pred_labels),
        normalized_mutual_info=normalized_mutual_info_score(true_arr, pred_labels),
        fowlkes_mallows=fowlkes_mallows_score(true_arr, pred_labels),
        v_measure=v_measure_score(true_arr, pred_labels),
        n_clusters_found=len(pred_clusters),
        n_clusters_true=len(set(true_labels)),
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
    n_clusters: int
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
    """Benchmark a single algorithm on a dataset.

    Args:
        algorithm: Clustering algorithm instance.
        algorithm_name: Name for reporting.
        dataset: Synthetic dataset with ground truth.
        similarity_func: Similarity function to use.
        similarity_name: Name of similarity function.
        parameters: Algorithm parameters for reporting.

    Returns:
        BenchmarkResult with metrics and timing.
    """
    # Time the clustering
    start_time = time.perf_counter()
    clusters = algorithm.cluster(dataset.texts, similarity_func)
    elapsed = time.perf_counter() - start_time

    # Convert clusters to indices for evaluation
    text_to_idx = {text: i for i, text in enumerate(dataset.texts)}
    clusters_by_idx = [
        [text_to_idx[text] for text in cluster]
        for cluster in clusters
    ]

    # Evaluate
    metrics = evaluate_clustering(dataset.true_labels, clusters_by_idx)

    return BenchmarkResult(
        algorithm=algorithm_name,
        similarity=similarity_name,
        dataset_size=len(dataset.texts),
        n_clusters=dataset.n_clusters,
        metrics=metrics,
        time_seconds=elapsed,
        parameters=parameters or {},
    )


def run_comprehensive_benchmark(
    seed: int = 42,
) -> list[BenchmarkResult]:
    """Run comprehensive benchmark across all algorithms and configurations.

    Returns:
        List of BenchmarkResult for all configurations.
    """
    results: list[BenchmarkResult] = []

    # Dataset configurations
    dataset_configs = [
        {"n_clusters": 3, "texts_per_cluster": 20, "noise_level": 0.15},
        {"n_clusters": 5, "texts_per_cluster": 15, "noise_level": 0.2},
        {"n_clusters": 7, "texts_per_cluster": 10, "noise_level": 0.25},
        {"n_clusters": 10, "texts_per_cluster": 8, "noise_level": 0.2},
    ]

    # Similarity functions
    similarities = [
        ("Jaccard", jaccard_similarity),
        ("Dice", dice_similarity),
        ("Cosine-TF", cosine_similarity_tfidf),
    ]

    # Algorithms
    algorithms = [
        ("QuickCluster (tries=1)", QuickCluster(clustering_tries=1, seed=seed)),
        ("QuickCluster (tries=3)", QuickCluster(clustering_tries=3, seed=seed)),
        ("QuickCluster (tries=5)", QuickCluster(clustering_tries=5, seed=seed)),
        ("K-Means (auto-k)", KMeansClustering(n_clusters=None, seed=seed)),
        ("Spectral (auto-k)", SpectralClustering(n_clusters=None, seed=seed)),
    ]

    total_runs = len(dataset_configs) * len(similarities) * len(algorithms)
    current_run = 0

    print("Starting comprehensive benchmark...")
    print(f"Total configurations: {total_runs}")
    print("-" * 60)

    for config_idx, config in enumerate(dataset_configs):
        # Generate dataset
        dataset = generate_synthetic_texts(
            n_clusters=config["n_clusters"],
            texts_per_cluster=config["texts_per_cluster"],
            noise_level=config["noise_level"],
            seed=seed + config_idx,
        )

        print(f"\nDataset: {config['n_clusters']} clusters, "
              f"{config['texts_per_cluster']} texts/cluster, "
              f"noise={config['noise_level']}")

        for sim_name, sim_func in similarities:
            for alg_name, alg in algorithms:
                current_run += 1

                # Add algorithms with true k for comparison
                if "auto-k" in alg_name:
                    # Test with true k as well
                    if "K-Means" in alg_name:
                        alg_fixed = KMeansClustering(
                            n_clusters=config["n_clusters"],
                            seed=seed
                        )
                        results.append(benchmark_algorithm(
                            alg_fixed,
                            f"K-Means (k={config['n_clusters']})",
                            dataset,
                            sim_func,
                            sim_name,
                            {"n_clusters": config["n_clusters"]},
                        ))
                    elif "Spectral" in alg_name:
                        alg_fixed = SpectralClustering(
                            n_clusters=config["n_clusters"],
                            seed=seed
                        )
                        results.append(benchmark_algorithm(
                            alg_fixed,
                            f"Spectral (k={config['n_clusters']})",
                            dataset,
                            sim_func,
                            sim_name,
                            {"n_clusters": config["n_clusters"]},
                        ))

                # Run benchmark
                result = benchmark_algorithm(
                    alg,
                    alg_name,
                    dataset,
                    sim_func,
                    sim_name,
                )
                results.append(result)

                print(f"  [{current_run}/{total_runs}] {alg_name} + {sim_name}: "
                      f"ARI={result.metrics.adjusted_rand_index:.3f}, "
                      f"Time={result.time_seconds:.3f}s")

    print("\n" + "=" * 60)
    print("Benchmark complete!")

    return results


# =============================================================================
# Report Generation
# =============================================================================

def generate_markdown_report(
    results: list[BenchmarkResult],
    output_path: str = "clustering_benchmark_report.md",
) -> str:
    """Generate comprehensive markdown report from benchmark results.

    Args:
        results: List of benchmark results.
        output_path: Path for output file.

    Returns:
        Report content as string.
    """
    import datetime

    report_lines = []

    # Header
    report_lines.extend([
        "# Clustering Algorithms Benchmark Report",
        "",
        f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Executive Summary",
        "",
        "This report presents a comprehensive benchmark of clustering algorithms on "
        "synthetic text data with known ground truth. The algorithms evaluated include:",
        "",
        "- **QuickCluster**: Randomized algorithm from Yale TR1412 (Ailon & Liberty)",
        "- **K-Means**: Classical partitioning algorithm with MDS embedding",
        "- **Spectral Clustering**: Graph-based algorithm using normalized Laplacian",
        "",
        "---",
        "",
    ])

    # Methodology
    report_lines.extend([
        "## Methodology",
        "",
        "### Synthetic Data Generation",
        "",
        "Datasets are generated with the following process:",
        "",
        "1. Create `n_clusters` distinct base texts using topic-specific vocabulary",
        "2. Generate variants for each cluster by applying controlled noise:",
        "   - Word swapping, deletion, duplication",
        "   - Character-level typos",
        "   - Filler word insertion",
        "3. Shuffle all texts while preserving ground truth labels",
        "",
        "### Similarity Functions",
        "",
        "| Function | Description |",
        "|----------|-------------|",
        "| Jaccard | Set intersection over union of 3-grams |",
        "| Dice | 2×intersection / sum of set sizes (3-grams) |",
        "| Cosine-TF | Cosine similarity on binary word vectors |",
        "",
        "### Evaluation Metrics",
        "",
        "| Metric | Range | Description |",
        "|--------|-------|-------------|",
        "| Adjusted Rand Index (ARI) | [-1, 1] | Similarity of partitions, adjusted for chance |",
        "| Normalized Mutual Information (NMI) | [0, 1] | Information-theoretic measure |",
        "| Fowlkes-Mallows Index (FMI) | [0, 1] | Geometric mean of precision and recall |",
        "| V-Measure | [0, 1] | Harmonic mean of homogeneity and completeness |",
        "",
        "---",
        "",
    ])

    # Results tables
    report_lines.extend([
        "## Results",
        "",
        "### Performance by Algorithm and Similarity Function",
        "",
    ])

    # Aggregate results by algorithm
    alg_results: dict[str, list[BenchmarkResult]] = {}
    for r in results:
        alg_results.setdefault(r.algorithm, []).append(r)

    # Summary table
    report_lines.extend([
        "| Algorithm | Sim. | Avg ARI | Avg NMI | Avg FMI | Avg Time (s) |",
        "|-----------|------|---------|---------|---------|--------------|",
    ])

    for alg_name in sorted(alg_results.keys()):
        alg_res = alg_results[alg_name]
        # Group by similarity
        sim_groups: dict[str, list[BenchmarkResult]] = {}
        for r in alg_res:
            sim_groups.setdefault(r.similarity, []).append(r)

        for sim_name in sorted(sim_groups.keys()):
            sim_res = sim_groups[sim_name]
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sim_res])
            avg_nmi = np.mean([r.metrics.normalized_mutual_info for r in sim_res])
            avg_fmi = np.mean([r.metrics.fowlkes_mallows for r in sim_res])
            avg_time = np.mean([r.time_seconds for r in sim_res])

            report_lines.append(
                f"| {alg_name} | {sim_name} | {avg_ari:.3f} | {avg_nmi:.3f} | "
                f"{avg_fmi:.3f} | {avg_time:.4f} |"
            )

    report_lines.append("")

    # Detailed results by dataset size
    report_lines.extend([
        "### Detailed Results by Dataset Configuration",
        "",
    ])

    # Group by dataset configuration
    config_results: dict[tuple[int, int], list[BenchmarkResult]] = {}
    for r in results:
        key = (r.dataset_size, r.n_clusters)
        config_results.setdefault(key, []).append(r)

    for (size, n_clusters), config_res in sorted(config_results.items()):
        report_lines.extend([
            f"#### Dataset: {size} texts, {n_clusters} clusters",
            "",
            "| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | Clusters Found | Time (s) |",
            "|-----------|------------|-----|-----|-----|-----------|----------------|----------|",
        ])

        for r in sorted(config_res, key=lambda x: (-x.metrics.adjusted_rand_index, x.algorithm)):
            report_lines.append(
                f"| {r.algorithm} | {r.similarity} | "
                f"{r.metrics.adjusted_rand_index:.3f} | "
                f"{r.metrics.normalized_mutual_info:.3f} | "
                f"{r.metrics.fowlkes_mallows:.3f} | "
                f"{r.metrics.v_measure:.3f} | "
                f"{r.metrics.n_clusters_found} | "
                f"{r.time_seconds:.4f} |"
            )

        report_lines.extend(["", ""])

    # Algorithm comparison
    report_lines.extend([
        "## Algorithm Analysis",
        "",
        "### QuickCluster",
        "",
        "The QuickCluster algorithm from Yale TR1412 is a randomized correlation "
        "clustering approach. Key observations:",
        "",
    ])

    # Analyze QuickCluster results
    qc_results = [r for r in results if "QuickCluster" in r.algorithm]
    if qc_results:
        qc_by_tries: dict[str, list[BenchmarkResult]] = {}
        for r in qc_results:
            qc_by_tries.setdefault(r.algorithm, []).append(r)

        for alg_name in sorted(qc_by_tries.keys()):
            res = qc_by_tries[alg_name]
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in res])
            avg_time = np.mean([r.time_seconds for r in res])
            report_lines.append(
                f"- **{alg_name}**: Average ARI = {avg_ari:.3f}, "
                f"Average time = {avg_time:.4f}s"
            )

    report_lines.extend([
        "",
        "### K-Means Clustering",
        "",
        "K-Means uses MDS embedding of the similarity matrix to create feature "
        "vectors, then applies standard K-Means with K-Means++ initialization.",
        "",
    ])

    # K-Means analysis
    km_results = [r for r in results if "K-Means" in r.algorithm]
    if km_results:
        km_auto = [r for r in km_results if "auto-k" in r.algorithm]
        km_fixed = [r for r in km_results if "auto-k" not in r.algorithm]

        if km_auto:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in km_auto])
            report_lines.append(f"- **Auto-k**: Average ARI = {avg_ari:.3f}")
        if km_fixed:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in km_fixed])
            report_lines.append(f"- **Known k**: Average ARI = {avg_ari:.3f}")

    report_lines.extend([
        "",
        "### Spectral Clustering",
        "",
        "Spectral clustering uses the similarity matrix directly as the affinity "
        "matrix, computing the normalized graph Laplacian and clustering in eigenspace.",
        "",
    ])

    # Spectral analysis
    sp_results = [r for r in results if "Spectral" in r.algorithm]
    if sp_results:
        sp_auto = [r for r in sp_results if "auto-k" in r.algorithm]
        sp_fixed = [r for r in sp_results if "auto-k" not in r.algorithm]

        if sp_auto:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sp_auto])
            report_lines.append(f"- **Auto-k**: Average ARI = {avg_ari:.3f}")
        if sp_fixed:
            avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sp_fixed])
            report_lines.append(f"- **Known k**: Average ARI = {avg_ari:.3f}")

    # Similarity function analysis
    report_lines.extend([
        "",
        "## Similarity Function Analysis",
        "",
        "Performance varies significantly with choice of similarity function:",
        "",
        "| Similarity | Avg ARI | Avg NMI | Best Algorithm |",
        "|------------|---------|---------|----------------|",
    ])

    sim_results: dict[str, list[BenchmarkResult]] = {}
    for r in results:
        sim_results.setdefault(r.similarity, []).append(r)

    for sim_name in sorted(sim_results.keys()):
        sim_res = sim_results[sim_name]
        avg_ari = np.mean([r.metrics.adjusted_rand_index for r in sim_res])
        avg_nmi = np.mean([r.metrics.normalized_mutual_info for r in sim_res])

        # Find best algorithm for this similarity
        best = max(sim_res, key=lambda x: x.metrics.adjusted_rand_index)
        report_lines.append(
            f"| {sim_name} | {avg_ari:.3f} | {avg_nmi:.3f} | {best.algorithm} |"
        )

    # Timing analysis
    report_lines.extend([
        "",
        "## Computational Performance",
        "",
        "### Average Execution Time by Algorithm",
        "",
        "| Algorithm | Min Time (s) | Avg Time (s) | Max Time (s) |",
        "|-----------|--------------|--------------|--------------|",
    ])

    for alg_name in sorted(alg_results.keys()):
        alg_res = alg_results[alg_name]
        times = [r.time_seconds for r in alg_res]
        report_lines.append(
            f"| {alg_name} | {min(times):.4f} | {np.mean(times):.4f} | {max(times):.4f} |"
        )

    # Conclusions
    report_lines.extend([
        "",
        "## Conclusions and Recommendations",
        "",
        "### Key Findings",
        "",
    ])

    # Find overall best
    best_result = max(results, key=lambda x: x.metrics.adjusted_rand_index)
    report_lines.extend([
        f"1. **Best Overall Performance**: {best_result.algorithm} with "
        f"{best_result.similarity} similarity achieved the highest single ARI of "
        f"{best_result.metrics.adjusted_rand_index:.3f}",
        "",
    ])

    # Average performance ranking
    alg_avg_ari = {
        alg: np.mean([r.metrics.adjusted_rand_index for r in res])
        for alg, res in alg_results.items()
    }
    ranked = sorted(alg_avg_ari.items(), key=lambda x: -x[1])

    report_lines.extend([
        "2. **Algorithm Ranking** (by average ARI):",
        "",
    ])
    for i, (alg, ari) in enumerate(ranked, 1):
        report_lines.append(f"   {i}. {alg}: {ari:.3f}")

    report_lines.extend([
        "",
        "### Recommendations",
        "",
        "- **For best accuracy with unknown k**: Use Spectral Clustering with "
        "eigengap heuristic",
        "- **For speed with reasonable accuracy**: Use QuickCluster with 3 tries",
        "- **When k is known**: K-Means or Spectral with specified k typically "
        "outperform auto-k methods",
        "",
        "---",
        "",
        "## Reproducibility",
        "",
        "This benchmark uses fixed random seeds throughout for full reproducibility. "
        "To reproduce these results:",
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
        "- Python 3.10+",
        "- NumPy",
        "- SciPy",
        "- scikit-learn",
        "",
        "---",
        "",
        "*Report generated by Claude (Anthropic)*",
    ])

    report_content = '\n'.join(report_lines)

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    return report_content


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Run complete benchmark and generate report."""
    print("=" * 70)
    print("CLUSTERING ALGORITHMS BENCHMARK")
    print("=" * 70)
    print()

    # Set random seed for reproducibility
    SEED = 42
    np.random.seed(SEED)
    random.seed(SEED)

    # Run benchmark
    print("Running comprehensive benchmark...")
    print("This may take a few minutes depending on your hardware.")
    print()

    start_time = time.perf_counter()
    results = run_comprehensive_benchmark(seed=SEED)
    total_time = time.perf_counter() - start_time

    print()
    print(f"Total benchmark time: {total_time:.2f} seconds")
    print()

    # Generate report
    print("Generating markdown report...")
    report_path = "clustering_benchmark_report.md"
    report_content = generate_markdown_report(results, report_path)

    print(f"Report saved to: {report_path}")
    print()

    # Print summary statistics
    print("=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    # Best results by metric
    best_ari = max(results, key=lambda x: x.metrics.adjusted_rand_index)
    best_nmi = max(results, key=lambda x: x.metrics.normalized_mutual_info)
    fastest = min(results, key=lambda x: x.time_seconds)

    print(f"\nBest ARI: {best_ari.metrics.adjusted_rand_index:.4f}")
    print(f"  Algorithm: {best_ari.algorithm}")
    print(f"  Similarity: {best_ari.similarity}")
    print(f"  Dataset: {best_ari.dataset_size} texts, {best_ari.n_clusters} clusters")

    print(f"\nBest NMI: {best_nmi.metrics.normalized_mutual_info:.4f}")
    print(f"  Algorithm: {best_nmi.algorithm}")
    print(f"  Similarity: {best_nmi.similarity}")

    print(f"\nFastest Run: {fastest.time_seconds:.4f}s")
    print(f"  Algorithm: {fastest.algorithm}")
    print(f"  Dataset size: {fastest.dataset_size}")

    print()
    print("=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()