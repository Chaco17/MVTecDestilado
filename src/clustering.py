"""Outlier analysis with DBSCAN on reduced embeddings (PCA and t-SNE).

DBSCAN groups the points that lie in dense regions and labels as noise (-1) the points that are not
close enough to any dense region. Here noise is interpreted as a possible anomaly.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.anomaly import detection_metrics


def reduce_embeddings(embeddings, method, seed=42, perplexity=30):
    """2D projection of standardized embeddings with PCA or t-SNE. Returns the points and, for PCA,
    the fraction of variance explained by the two components."""
    x = StandardScaler().fit_transform(embeddings)
    if method == "pca":
        pca = PCA(n_components=2, random_state=seed)
        return pca.fit_transform(x), pca.explained_variance_ratio_
    if method == "tsne":
        tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed)
        return tsne.fit_transform(x), None
    raise ValueError(method)


def k_distances(points, k):
    """Distance of every point to its k-th nearest neighbor (itself excluded), sorted increasingly.
    The k-distance graph is the usual way to choose eps for DBSCAN with min_samples = k."""
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)
    return np.sort(distances[:, k])


def knee_eps(sorted_k_distances):
    """eps at the knee of the k-distance graph: the point farthest from the straight line that joins
    its first and last points. Below it the distances grow slowly (dense regions), above it they grow fast."""
    y = np.asarray(sorted_k_distances)
    x = np.linspace(0, 1, len(y))
    y_norm = (y - y.min()) / (y.max() - y.min())
    return float(y[np.argmax(x - y_norm)])


def run_dbscan(points, eps, min_samples):
    """DBSCAN labels: -1 for noise, 0..k-1 for the clusters."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points)


def dbscan_summary(true_labels, cluster_labels):
    """Clusters, noise fraction and detection metrics taking noise (-1) as the anomaly prediction."""
    predictions = (np.asarray(cluster_labels) == -1).astype(int)
    metrics = detection_metrics(true_labels, predictions)
    return {"clusters": int(len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)),
            "fraccion de ruido": float(predictions.mean()), **metrics}


def dbscan_sensitivity(points, true_labels, eps_values, min_samples_values):
    """DBSCAN summary for every combination of eps and min_samples."""
    rows = []
    for min_samples in min_samples_values:
        for eps in eps_values:
            labels = run_dbscan(points, eps, min_samples)
            rows.append({"eps": eps, "min_samples": min_samples, **dbscan_summary(true_labels, labels)})
    return pd.DataFrame(rows)
