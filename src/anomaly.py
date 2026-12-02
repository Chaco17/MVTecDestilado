"""Anomaly detection with embeddings: extraction of the embeddings of every model and split, and the
normal distribution of each category (mean and Ledoit-Wolf covariance) with the distances to it.

The embeddings of each model are saved in outputs/embeddings/<name>.npz (one array per split) so the
notebook does not have to compute them again. The order of the rows is the order of the datasets of
the DataModule, and split_index() gives the category, label and defect of each row.
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf, empirical_covariance
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from src.models.cnn import ResNet18Stem
from src.utils import resolve_path

SPLITS = ("train", "val", "test")


def split_datasets(datamodule):
    """The three datasets of the DataModule. train is only used here to estimate the normal distribution."""
    return {"train": datamodule.train_set, "val": datamodule.val_set, "test": datamodule.test_set}


def split_index(datamodule):
    """Category, label (0 normal, 1 anomaly), defect type and path of every row of every split."""
    columns = ["category", "label", "defect", "path"]
    return {split: ds.index[columns].reset_index(drop=True) for split, ds in split_datasets(datamodule).items()}


@torch.no_grad()
def compute_embeddings(embed_fn, dataset, device="cuda", batch_size=64):
    """Embeddings [N, d] of a dataset in its original order (no shuffling), as a float32 numpy array."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    chunks = [embed_fn(batch["image"].to(device)).float().cpu() for batch in loader]
    return torch.cat(chunks).numpy()


def load_or_extract(name, build_model, datamodule, recompute=False, device="cuda",
                    out_dir="outputs/embeddings"):
    """Embeddings of one model for the three splits, read from disk if they were already extracted.

    build_model returns a module whose get_embedding(x) (or forward, for the references) gives the
    embedding. It is only called when the embeddings have to be computed.
    """
    path = resolve_path(out_dir) / f"{name}.npz"
    if path.exists() and not recompute:
        with np.load(path) as data:
            return {split: data[split] for split in SPLITS}, 0.0

    model = build_model().to(device).eval()
    embed_fn = getattr(model, "get_embedding", model)
    start = time.perf_counter()
    embeddings = {split: compute_embeddings(embed_fn, ds, device) for split, ds in split_datasets(datamodule).items()}
    seconds = time.perf_counter() - start
    model.to("cpu")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **embeddings)
    return embeddings, seconds


@torch.no_grad()
def compute_reconstruction_errors(model, dataset, device="cuda", batch_size=32):
    """Mean squared reconstruction error of every image of a dataset, for an autoencoder with a
    reconstruct(x) method that returns the reconstruction with skips first (model C)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    errors = []
    for batch in loader:
        x = batch["image"].to(device)
        recon = model.reconstruct(x)[0]
        errors.append(((recon.float() - x) ** 2).mean(dim=(1, 2, 3)).cpu())
    return torch.cat(errors).numpy()


def load_or_reconstruct(name, build_model, datamodule, recompute=False, device="cuda", out_dir="outputs/embeddings"):
    """Reconstruction error of every image of the three splits, read from disk if already computed."""
    path = resolve_path(out_dir) / f"{name}_reconstruccion.npz"
    if path.exists() and not recompute:
        with np.load(path) as data:
            return {split: data[split] for split in SPLITS}
    model = build_model().to(device).eval()
    errors = {split: compute_reconstruction_errors(model, ds, device) for split, ds in split_datasets(datamodule).items()}
    model.to("cpu")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **errors)
    return errors


def pooled(module):
    """Embedding of a convolutional module: global average pooling of its output feature map."""
    return torch.nn.Sequential(module, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())


def reference_builders(seed, teacher_weights="IMAGENET1K_V1"):
    """Reference embeddings that are not trained in this project.

    - ref-red_sin_entrenar: the same backbone as models A and B with random weights. It shows how much
      of the result comes only from the architecture.
    - ref-teacher_conv3_x: the ResNet-18 of ImageNet up to conv3_x, the part of the teacher that model B
      imitates. It is the reasonable ceiling for B.
    - ref-teacher_completo: the full ResNet-18 of ImageNet up to its average pooling (512 dimensions).
    """
    def random_stem():
        torch.manual_seed(seed)
        return pooled(ResNet18Stem())

    def teacher_full():
        teacher = resnet18(weights=teacher_weights)
        return torch.nn.Sequential(*list(teacher.children())[:-1], torch.nn.Flatten())

    return {
        "ref-red_sin_entrenar": random_stem,
        "ref-teacher_conv3_x": lambda: pooled(ResNet18Stem(weights=teacher_weights)),
        "ref-teacher_completo": teacher_full,
    }


def fit_normal_distributions(train_embeddings, train_categories):
    """One multivariate Gaussian N(mu, Sigma) per category, fitted on the train embeddings of that category.

    Sigma is estimated with Ledoit-Wolf: Sigma = (1 - a) * S + a * (trace(S) / d) * I, where S is the sample
    covariance and the shrinkage a in [0, 1] is chosen analytically to minimize the expected estimation
    error. It keeps Sigma invertible when there are few images for the number of dimensions.
    """
    train_categories = np.asarray(train_categories)
    return {category: LedoitWolf().fit(train_embeddings[train_categories == category])
            for category in np.unique(train_categories)}


def mahalanobis_distance(fits, embeddings, categories):
    """Mahalanobis distance sqrt((z - mu)^T Sigma^-1 (z - mu)) of every embedding to the normal
    distribution of its own category."""
    categories = np.asarray(categories)
    distances = np.empty(len(embeddings))
    for category, fit in fits.items():
        mask = categories == category
        distances[mask] = np.sqrt(fit.mahalanobis(embeddings[mask]))  # sklearn returns the squared distance
    return distances


def distances_by_split(fits, embeddings, index, distance=None):
    """Distance of every image of every split to the normal distribution of its category.

    embeddings and index are dicts keyed by split, distance is mahalanobis_distance by default."""
    distance = distance or mahalanobis_distance
    return {split: distance(fits, embeddings[split], index[split]["category"]) for split in embeddings}


def separation_summary(distances, test_index):
    """Median test distance of normal and anomalous images, and how much farther the anomalies are."""
    labels = test_index["label"].to_numpy()
    normal, anomalous = np.median(distances[labels == 0]), np.median(distances[labels == 1])
    return {"mediana normales": normal, "mediana anomalas": anomalous, "anomalas / normales": anomalous / normal}


def percentile_thresholds(val_distances, val_categories, percentile=95):
    """One threshold per category: the given percentile of the distances of its normal validation images.
    With percentile p, about (100 - p) % of the normal images of a category are expected above it."""
    val_categories = np.asarray(val_categories)
    return {category: np.percentile(val_distances[val_categories == category], percentile)
            for category in np.unique(val_categories)}


def classify(distances, categories, thresholds):
    """1 (anomaly) when the distance is above the threshold of the image's category, 0 (normal) otherwise."""
    categories = np.asarray(categories)
    limits = np.array([thresholds[c] for c in categories])
    return (distances > limits).astype(int)


def detection_metrics(labels, predictions):
    """Confusion matrix counts (anomaly = positive class) and the metrics derived from it."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "precision": precision, "recall": recall, "F1": f1,
            "accuracy": (tp + tn) / len(labels), "falsas alarmas": fp / (fp + tn) if fp + tn else 0.0}


def evaluate_threshold(distances, index, percentile=95):
    """Classify the test images with the per category percentile threshold of the validation distances.

    Returns the metrics of every category, plus a 'promedio' row (mean of the categories, as MVTec AD
    reports its results) and a 'global' row (all the test images together)."""
    thresholds = percentile_thresholds(distances["val"], index["val"]["category"], percentile)
    test = index["test"]
    predictions = classify(distances["test"], test["category"], thresholds)
    rows = {}
    for category in thresholds:
        mask = (test["category"] == category).to_numpy()
        rows[category] = {"umbral": thresholds[category],
                          **detection_metrics(test["label"].to_numpy()[mask], predictions[mask])}
    table = pd.DataFrame(rows).T
    metrics = ["precision", "recall", "F1", "accuracy", "falsas alarmas"]
    table.loc["promedio"] = table[metrics].mean()
    table.loc["global"] = pd.Series(detection_metrics(test["label"].to_numpy(), predictions))
    return table


def euclidean_distance(fits, embeddings, categories):
    """Euclidean distance ||z - mu|| of every embedding to the mean of its own category (ignores Sigma)."""
    categories = np.asarray(categories)
    distances = np.empty(len(embeddings))
    for category, fit in fits.items():
        mask = categories == category
        distances[mask] = np.linalg.norm(embeddings[mask] - fit.location_, axis=1)
    return distances


def covariance_diagnostics(train_embeddings, train_categories, fits):
    """Per category: number of images, dimension, dimensions without variance, Ledoit-Wolf shrinkage and
    condition number of the sample
    covariance S and of the regularized Sigma (a huge condition number means S is practically singular)."""
    train_categories = np.asarray(train_categories)
    rows = []
    for category, fit in fits.items():
        x = train_embeddings[train_categories == category]
        rows.append({
            "categoria": category,
            "n imagenes": x.shape[0],
            "dimension": x.shape[1],
            "dimensiones constantes": int((x.std(axis=0) < 1e-6).sum()),  # zero variance, e.g. dead ReLU channels
            "shrinkage": fit.shrinkage_,
            "condicion S muestral": np.linalg.cond(empirical_covariance(x)),
            "condicion Sigma Ledoit-Wolf": np.linalg.cond(fit.covariance_),
        })
    return pd.DataFrame(rows).set_index("categoria")


def embeddings_summary(embeddings, seconds, kinds):
    """One row per model with its embedding dimension, the number of rows of each split and checks."""
    rows = []
    for name, emb in embeddings.items():
        rows.append({
            "modelo": name,
            "tipo": kinds[name],
            "dimension": emb["train"].shape[1],
            **{f"n {split}": emb[split].shape[0] for split in SPLITS},
            "valores finitos": all(np.isfinite(emb[split]).all() for split in SPLITS),
            "segundos de extraccion": round(seconds[name], 1) if seconds[name] else "desde disco",
        })
    return pd.DataFrame(rows).set_index("modelo")
