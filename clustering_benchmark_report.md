# Clustering Algorithms Benchmark Report

**Generated:** 2025-12-15 00:24:50

## Executive Summary

This report presents a comprehensive benchmark of clustering algorithms on synthetic text data with known ground truth. The algorithms evaluated include:

- **QuickCluster**: Randomized algorithm from Yale TR1412 (Ailon & Liberty)
- **K-Means**: Classical partitioning algorithm with MDS embedding
- **Spectral Clustering**: Graph-based algorithm using normalized Laplacian

---

## Methodology

### Synthetic Data Generation

Datasets are generated with the following process:

1. Create `n_clusters` distinct base texts using topic-specific vocabulary
2. Generate variants for each cluster by applying controlled noise:
   - Word swapping, deletion, duplication
   - Character-level typos
   - Filler word insertion
3. Shuffle all texts while preserving ground truth labels

### Similarity Functions

| Function | Description |
|----------|-------------|
| Jaccard | Set intersection over union of 3-grams |
| Dice | 2×intersection / sum of set sizes (3-grams) |
| Cosine-TF | Cosine similarity on binary word vectors |

### Evaluation Metrics

| Metric | Range | Description |
|--------|-------|-------------|
| Adjusted Rand Index (ARI) | [-1, 1] | Similarity of partitions, adjusted for chance |
| Normalized Mutual Information (NMI) | [0, 1] | Information-theoretic measure |
| Fowlkes-Mallows Index (FMI) | [0, 1] | Geometric mean of precision and recall |
| V-Measure | [0, 1] | Harmonic mean of homogeneity and completeness |

---

## Results

### Performance by Algorithm and Similarity Function

| Algorithm | Sim. | Avg ARI | Avg NMI | Avg FMI | Avg Time (s) |
|-----------|------|---------|---------|---------|--------------|
| K-Means (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.1118 |
| K-Means (auto-k) | Dice | 1.000 | 1.000 | 1.000 | 0.2392 |
| K-Means (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 0.2557 |
| K-Means (k=10) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0686 |
| K-Means (k=10) | Dice | 1.000 | 1.000 | 1.000 | 0.1831 |
| K-Means (k=10) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1928 |
| K-Means (k=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0413 |
| K-Means (k=3) | Dice | 1.000 | 1.000 | 1.000 | 0.0916 |
| K-Means (k=3) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1095 |
| K-Means (k=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0540 |
| K-Means (k=5) | Dice | 1.000 | 1.000 | 1.000 | 0.1575 |
| K-Means (k=5) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1669 |
| K-Means (k=7) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0534 |
| K-Means (k=7) | Dice | 1.000 | 1.000 | 1.000 | 0.1342 |
| K-Means (k=7) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1446 |
| QuickCluster (tries=1) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0570 |
| QuickCluster (tries=1) | Dice | 1.000 | 1.000 | 1.000 | 0.1763 |
| QuickCluster (tries=1) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1910 |
| QuickCluster (tries=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0529 |
| QuickCluster (tries=3) | Dice | 1.000 | 1.000 | 1.000 | 0.1393 |
| QuickCluster (tries=3) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1471 |
| QuickCluster (tries=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0586 |
| QuickCluster (tries=5) | Dice | 1.000 | 1.000 | 1.000 | 0.1329 |
| QuickCluster (tries=5) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1525 |
| Spectral (auto-k) | Cosine-TF | 0.607 | 0.743 | 0.731 | 0.0581 |
| Spectral (auto-k) | Dice | 0.297 | 0.531 | 0.551 | 0.1821 |
| Spectral (auto-k) | Jaccard | 0.534 | 0.649 | 0.686 | 0.1963 |
| Spectral (k=10) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0889 |
| Spectral (k=10) | Dice | 1.000 | 1.000 | 1.000 | 0.2083 |
| Spectral (k=10) | Jaccard | 1.000 | 1.000 | 1.000 | 0.2279 |
| Spectral (k=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0395 |
| Spectral (k=3) | Dice | 1.000 | 1.000 | 1.000 | 0.1262 |
| Spectral (k=3) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1566 |
| Spectral (k=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0714 |
| Spectral (k=5) | Dice | 1.000 | 1.000 | 1.000 | 0.1949 |
| Spectral (k=5) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1968 |
| Spectral (k=7) | Cosine-TF | 1.000 | 1.000 | 1.000 | 0.0571 |
| Spectral (k=7) | Dice | 1.000 | 1.000 | 1.000 | 0.1784 |
| Spectral (k=7) | Jaccard | 1.000 | 1.000 | 1.000 | 0.1823 |

### Detailed Results by Dataset Configuration

#### Dataset: 60 texts, 3 clusters

| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | Clusters Found | Time (s) |
|-----------|------------|-----|-----|-----|-----------|----------------|----------|
| K-Means (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1973 |
| K-Means (auto-k) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1770 |
| K-Means (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0817 |
| K-Means (k=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1095 |
| K-Means (k=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0916 |
| K-Means (k=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0413 |
| QuickCluster (tries=1) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0996 |
| QuickCluster (tries=1) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1337 |
| QuickCluster (tries=1) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0381 |
| QuickCluster (tries=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0967 |
| QuickCluster (tries=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1108 |
| QuickCluster (tries=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0304 |
| QuickCluster (tries=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0982 |
| QuickCluster (tries=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0900 |
| QuickCluster (tries=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0393 |
| Spectral (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1365 |
| Spectral (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0454 |
| Spectral (k=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1566 |
| Spectral (k=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.1262 |
| Spectral (k=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 0.0395 |
| Spectral (auto-k) | Dice | 0.563 | 0.734 | 0.767 | 0.734 | 2 | 0.1218 |


#### Dataset: 70 texts, 7 clusters

| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | Clusters Found | Time (s) |
|-----------|------------|-----|-----|-----|-----------|----------------|----------|
| K-Means (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.2394 |
| K-Means (auto-k) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.2456 |
| K-Means (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1068 |
| K-Means (k=7) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1446 |
| K-Means (k=7) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1342 |
| K-Means (k=7) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.0534 |
| QuickCluster (tries=1) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1998 |
| QuickCluster (tries=1) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1759 |
| QuickCluster (tries=1) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.0515 |
| QuickCluster (tries=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1424 |
| QuickCluster (tries=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1308 |
| QuickCluster (tries=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.0599 |
| QuickCluster (tries=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1423 |
| QuickCluster (tries=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1281 |
| QuickCluster (tries=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.0547 |
| Spectral (k=7) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1823 |
| Spectral (k=7) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.1784 |
| Spectral (k=7) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 7 | 0.0571 |
| Spectral (auto-k) | Cosine-TF | 0.258 | 0.520 | 0.509 | 0.520 | 2 | 0.0491 |
| Spectral (auto-k) | Jaccard | 0.094 | 0.348 | 0.417 | 0.348 | 2 | 0.2045 |
| Spectral (auto-k) | Dice | 0.094 | 0.348 | 0.417 | 0.348 | 2 | 0.1984 |


#### Dataset: 75 texts, 5 clusters

| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | Clusters Found | Time (s) |
|-----------|------------|-----|-----|-----|-----------|----------------|----------|
| K-Means (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.2788 |
| K-Means (auto-k) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.2565 |
| K-Means (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1189 |
| K-Means (k=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1669 |
| K-Means (k=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1575 |
| K-Means (k=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0540 |
| QuickCluster (tries=1) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.2311 |
| QuickCluster (tries=1) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1796 |
| QuickCluster (tries=1) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0678 |
| QuickCluster (tries=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1632 |
| QuickCluster (tries=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1488 |
| QuickCluster (tries=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0557 |
| QuickCluster (tries=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1880 |
| QuickCluster (tries=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1476 |
| QuickCluster (tries=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0658 |
| Spectral (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.2072 |
| Spectral (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0642 |
| Spectral (k=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1968 |
| Spectral (k=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.1949 |
| Spectral (k=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 5 | 0.0714 |
| Spectral (auto-k) | Dice | 0.362 | 0.590 | 0.607 | 0.590 | 2 | 0.2080 |


#### Dataset: 80 texts, 10 clusters

| Algorithm | Similarity | ARI | NMI | FMI | V-Measure | Clusters Found | Time (s) |
|-----------|------------|-----|-----|-----|-----------|----------------|----------|
| K-Means (auto-k) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.3075 |
| K-Means (auto-k) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.2778 |
| K-Means (auto-k) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1398 |
| K-Means (k=10) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1928 |
| K-Means (k=10) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1831 |
| K-Means (k=10) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.0686 |
| QuickCluster (tries=1) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.2334 |
| QuickCluster (tries=1) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.2160 |
| QuickCluster (tries=1) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.0706 |
| QuickCluster (tries=3) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1863 |
| QuickCluster (tries=3) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1668 |
| QuickCluster (tries=3) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.0655 |
| QuickCluster (tries=5) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1816 |
| QuickCluster (tries=5) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.1659 |
| QuickCluster (tries=5) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.0745 |
| Spectral (k=10) | Jaccard | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.2279 |
| Spectral (k=10) | Dice | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.2083 |
| Spectral (k=10) | Cosine-TF | 1.000 | 1.000 | 1.000 | 1.000 | 10 | 0.0889 |
| Spectral (auto-k) | Dice | 0.168 | 0.452 | 0.415 | 0.452 | 2 | 0.2004 |
| Spectral (auto-k) | Cosine-TF | 0.168 | 0.452 | 0.415 | 0.452 | 2 | 0.0738 |
| Spectral (auto-k) | Jaccard | 0.042 | 0.247 | 0.329 | 0.247 | 2 | 0.2369 |


## Algorithm Analysis

### QuickCluster

The QuickCluster algorithm from Yale TR1412 is a randomized correlation clustering approach. Key observations:

- **QuickCluster (tries=1)**: Average ARI = 1.000, Average time = 0.1414s
- **QuickCluster (tries=3)**: Average ARI = 1.000, Average time = 0.1131s
- **QuickCluster (tries=5)**: Average ARI = 1.000, Average time = 0.1147s

### K-Means Clustering

K-Means uses MDS embedding of the similarity matrix to create feature vectors, then applies standard K-Means with K-Means++ initialization.

- **Auto-k**: Average ARI = 1.000
- **Known k**: Average ARI = 1.000

### Spectral Clustering

Spectral clustering uses the similarity matrix directly as the affinity matrix, computing the normalized graph Laplacian and clustering in eigenspace.

- **Auto-k**: Average ARI = 0.479
- **Known k**: Average ARI = 1.000

## Similarity Function Analysis

Performance varies significantly with choice of similarity function:

| Similarity | Avg ARI | Avg NMI | Best Algorithm |
|------------|---------|---------|----------------|
| Cosine-TF | 0.944 | 0.963 | QuickCluster (tries=1) |
| Dice | 0.900 | 0.933 | QuickCluster (tries=1) |
| Jaccard | 0.933 | 0.950 | QuickCluster (tries=1) |

## Computational Performance

### Average Execution Time by Algorithm

| Algorithm | Min Time (s) | Avg Time (s) | Max Time (s) |
|-----------|--------------|--------------|--------------|
| K-Means (auto-k) | 0.0817 | 0.2022 | 0.3075 |
| K-Means (k=10) | 0.0686 | 0.1482 | 0.1928 |
| K-Means (k=3) | 0.0413 | 0.0808 | 0.1095 |
| K-Means (k=5) | 0.0540 | 0.1261 | 0.1669 |
| K-Means (k=7) | 0.0534 | 0.1108 | 0.1446 |
| QuickCluster (tries=1) | 0.0381 | 0.1414 | 0.2334 |
| QuickCluster (tries=3) | 0.0304 | 0.1131 | 0.1863 |
| QuickCluster (tries=5) | 0.0393 | 0.1147 | 0.1880 |
| Spectral (auto-k) | 0.0454 | 0.1455 | 0.2369 |
| Spectral (k=10) | 0.0889 | 0.1750 | 0.2279 |
| Spectral (k=3) | 0.0395 | 0.1074 | 0.1566 |
| Spectral (k=5) | 0.0714 | 0.1544 | 0.1968 |
| Spectral (k=7) | 0.0571 | 0.1393 | 0.1823 |

## Conclusions and Recommendations

### Key Findings

1. **Best Overall Performance**: QuickCluster (tries=1) with Jaccard similarity achieved the highest single ARI of 1.000

2. **Algorithm Ranking** (by average ARI):

   1. QuickCluster (tries=1): 1.000
   2. QuickCluster (tries=3): 1.000
   3. QuickCluster (tries=5): 1.000
   4. K-Means (k=3): 1.000
   5. K-Means (auto-k): 1.000
   6. Spectral (k=3): 1.000
   7. K-Means (k=5): 1.000
   8. Spectral (k=5): 1.000
   9. K-Means (k=7): 1.000
   10. Spectral (k=7): 1.000
   11. K-Means (k=10): 1.000
   12. Spectral (k=10): 1.000
   13. Spectral (auto-k): 0.479

### Recommendations

- **For best accuracy with unknown k**: Use Spectral Clustering with eigengap heuristic
- **For speed with reasonable accuracy**: Use QuickCluster with 3 tries
- **When k is known**: K-Means or Spectral with specified k typically outperform auto-k methods

---

## Reproducibility

This benchmark uses fixed random seeds throughout for full reproducibility. To reproduce these results:

```python
from clustering_benchmark import run_comprehensive_benchmark, generate_markdown_report

results = run_comprehensive_benchmark(seed=42)
generate_markdown_report(results, 'report.md')
```

### Dependencies

- Python 3.10+
- NumPy
- SciPy
- scikit-learn

---

*Report generated by Claude (Anthropic)*