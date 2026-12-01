"""Analysis of model C (notebooks/modelo_c.ipynb): reconstructions and a first look at its embedding.

- Plotly figures of original images, reconstructions and error maps, in the style of src/reporting.py
  (they are shown in the notebook and logged to W&B with src.reporting.log_figures).
- Scores of the test images (Mahalanobis distance of the embedding and reconstruction error) and their
  AUROC per category. It is only a preview to compare the model C runs with each other; the full
  anomaly detector of the project is in notebooks/anomalias.ipynb.
- W&B: the AUROC of each run is written to the summary of its training run (so it appears as a column
  in the runs table of W&B), and the analysis run of model C receives the figures, the AUROC tables as
  wandb.Table and the reconstructions as wandb.Image.
"""
import base64
import io

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import wandb
from PIL import Image
from plotly.subplots import make_subplots
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from src.reporting import LAYOUT
from src.utils import resolve_path


def to_uint8(images, mean, std):
    """Undo the ImageNet normalization: [B, 3, H, W] tensor -> [B, H, W, 3] uint8 array."""
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    images = (images.detach().float().cpu() * std + mean).clamp(0, 1)
    return (images.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def error_map(images, recons):
    """Per pixel squared error averaged over the channels (in the normalized space): [B, H, W]."""
    return ((recons.float().cpu() - images.float().cpu()) ** 2).mean(dim=1).numpy()


def pick_examples(dataset, categories, seed=0):
    """Positions in dataset (the test set) of one normal and one defective image per category."""
    rng = np.random.default_rng(seed)
    index = dataset.index
    rows = []
    for category in categories:
        for label in (0, 1):
            candidates = np.flatnonzero((index["category"] == category).to_numpy() & (index["label"] == label).to_numpy())
            i = int(rng.choice(candidates))
            rows.append({"position": i, "category": category, "label": label, "defect": index.loc[i, "defect"]})
    return pd.DataFrame(rows)


def stack_images(dataset, positions):
    return torch.stack([dataset[int(i)]["image"] for i in positions])


@torch.no_grad()
def reconstruct(model, images, device, batch_size=32):
    """Reconstructions of a model C module with the skips and with z alone, both on CPU."""
    model.to(device).eval()
    full, z_only = [], []
    for chunk in images.split(batch_size):
        a, b = model.reconstruct(chunk.to(device))
        full.append(a.float().cpu())
        z_only.append(b.float().cpu())
    return torch.cat(full), torch.cat(z_only)


def _image_trace(array):
    """Image trace stored as an embedded PNG: much lighter than a matrix of pixels in the .ipynb and in W&B."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return go.Image(source="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(), hoverinfo="skip")


def reconstruction_figure(images, recons, recons_z, labels, mean, std, title, zmax=None):
    """One row per image: original, reconstruction, reconstruction from z alone and error map.

    labels is the text of each row (e.g. "carpet / color"). The error map is the squared error of the
    full reconstruction, with the same color scale in every row so the rows can be compared.
    """
    originals, full, z_only = (to_uint8(t, mean, std) for t in (images, recons, recons_z))
    errors = error_map(images, recons)
    zmax = zmax or float(np.quantile(errors, 0.99))
    # The heatmap stores numbers, so it is averaged over 2x2 blocks (112x112) to keep the figure light
    h, w = errors.shape[1:]
    errors = errors.reshape(len(errors), h // 2, 2, w // 2, 2).mean(axis=(2, 4)).round(4)
    columns = ["original", "reconstruccion", "reconstruccion solo con z", "error (reconstruccion)"]
    n = len(images)
    fig = make_subplots(rows=n, cols=4, horizontal_spacing=0.01, vertical_spacing=0.01,
                        column_titles=columns, row_titles=list(labels))
    for i in range(n):
        fig.add_trace(_image_trace(originals[i]), row=i + 1, col=1)
        fig.add_trace(_image_trace(full[i]), row=i + 1, col=2)
        fig.add_trace(_image_trace(z_only[i]), row=i + 1, col=3)
        fig.add_trace(go.Heatmap(z=errors[i][::-1], colorscale="Inferno", zmin=0, zmax=zmax,
                                 showscale=(i == 0), colorbar=dict(title="error", len=0.3, y=1, yanchor="top"),
                                 hovertemplate="error %{z:.3f}<extra></extra>"), row=i + 1, col=4)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.for_each_yaxis(lambda ax: ax.update(scaleanchor=ax.anchor) if ax.anchor else None)
    fig.update_annotations(font_size=11)
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, height=190 * n + 100, width=900,
                      margin=dict(l=20, r=120, t=90, b=20))
    return fig


def runs_reconstruction_figure(images, recons_by_run, labels, mean, std, title):
    """One column per image and one row for the original plus one per run (reconstruction with skips)."""
    rows = {"original": to_uint8(images, mean, std)}
    rows.update({name: to_uint8(r, mean, std) for name, r in recons_by_run.items()})
    n_rows, n_cols = len(rows), len(images)
    fig = make_subplots(rows=n_rows, cols=n_cols, horizontal_spacing=0.005, vertical_spacing=0.01,
                        column_titles=list(labels), row_titles=[name.replace("C-unet_ae-", "") for name in rows])
    for i, array in enumerate(rows.values(), start=1):
        for j in range(n_cols):
            fig.add_trace(_image_trace(array[j]), row=i, col=j + 1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_annotations(font_size=10)
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, height=150 * n_rows + 100,
                      width=max(900, 130 * n_cols), margin=dict(l=20, r=170, t=90, b=20))
    return fig


@torch.no_grad()
def collect_outputs(model, loader, device):
    """Embedding, reconstruction error (with skips) and labels of every image of a loader."""
    model.to(device).eval()
    embeddings, errors, categories, labels = [], [], [], []
    for batch in loader:
        x = batch["image"].to(device)
        z, features = model.net.encode(x)
        recon = model.net.decode(z, features)
        embeddings.append(z.float().cpu())
        errors.append(((recon.float() - x) ** 2).mean(dim=(1, 2, 3)).cpu())
        categories.append(batch["category"])
        labels.append(batch["label"])
    return {
        "embedding": torch.cat(embeddings).numpy().astype(np.float64),
        "recon_error": torch.cat(errors).numpy(),
        "category": torch.cat(categories).numpy(),
        "label": torch.cat(labels).numpy(),
    }


def mahalanobis_scores(fit_embeddings, embeddings):
    """Squared Mahalanobis distance of each embedding to the Gaussian fitted on fit_embeddings.

    The covariance is estimated with Ledoit-Wolf shrinkage: with ~200 normal images per category and
    z_dim of 128 or 256, the sample covariance is singular or badly conditioned and cannot be inverted.
    """
    estimator = LedoitWolf().fit(fit_embeddings)
    diff = embeddings - estimator.location_
    return np.einsum("ij,jk,ik->i", diff, estimator.precision_, diff)


def anomaly_auroc(fit_outputs, test_outputs, categories):
    """AUROC per category of two anomaly scores: Mahalanobis distance of z and reconstruction error.

    The normal distribution of each category is fitted on fit_outputs (normal images only).
    """
    rows = []
    for c, name in enumerate(categories):
        fit = fit_outputs["category"] == c
        test = test_outputs["category"] == c
        labels = test_outputs["label"][test]
        mahalanobis = mahalanobis_scores(fit_outputs["embedding"][fit], test_outputs["embedding"][test])
        rows.append({
            "categoria": name,
            "AUROC Mahalanobis (z)": roc_auc_score(labels, mahalanobis),
            "AUROC error de reconstruccion": roc_auc_score(labels, test_outputs["recon_error"][test]),
        })
    table = pd.DataFrame(rows).set_index("categoria")
    table.loc["promedio"] = table.mean()
    return table


def reconstruction_image(images, recons, recons_z, mean, std, zmax=None):
    """The same content as reconstruction_figure as one uint8 picture [H, W, 3] for wandb.Image.

    One row per image with four columns: original, reconstruction, reconstruction from z alone and the
    squared error of the reconstruction (inferno color map, same scale in every row).
    """
    originals, full, z_only = (to_uint8(t, mean, std) for t in (images, recons, recons_z))
    errors = error_map(images, recons)
    zmax = zmax or float(np.quantile(errors, 0.99))
    colored = (matplotlib.colormaps["inferno"](np.clip(errors / zmax, 0, 1))[..., :3] * 255).astype(np.uint8)
    pad = lambda a: np.pad(a, ((2, 2), (2, 2), (0, 0)), constant_values=255)
    rows = [np.concatenate([pad(a[i]) for a in (originals, full, z_only, colored)], axis=1) for i in range(len(images))]
    return np.concatenate(rows, axis=0)


def _run_path(results):
    """entity/project/run_id of a training run, taken from the W&B URL saved by run_experiment."""
    url = results.get("wandb_url")
    if not url or "/runs/" not in url:
        return None
    # .../<entity>/<project>/runs/<id>, whatever the host (wandb.ai or a dedicated W&B server)
    base, run_id = url.rstrip("/").split("/runs/")
    entity, project = base.split("/")[-2:]
    return f"{entity}/{project}/{run_id.split('/')[0]}"

def update_run_summary(results, values):
    """Write values (e.g. the AUROC of the embedding) to the summary of an existing training run.

    The run is not resumed, the W&B API edits its summary, so the run keeps its history and its state.
    """
    path = _run_path(results)
    if path is None:
        print(f"{results['run']}: sin URL de W&B, no se actualiza su resumen")
        return
    try:
        run = wandb.Api().run(path)
        run.summary.update({k: float(v) for k, v in values.items()})
        print(f"{results['run']}: resumen de W&B actualizado")
    except Exception as error:  # no connection or no permission: the analysis can go on
        print(f"{results['run']}: no se pudo actualizar el resumen de W&B ({error})")


def log_analysis(cfg, run_id, name, notes, figures=None, tables=None, images=None):
    """Log plotly figures, DataFrames (as wandb.Table) and pictures (as wandb.Image) to a W&B analysis run.

    Same analysis run convention as src.reporting.log_figures: fixed id, resume="allow", group "analisis".
    images maps a W&B key to a (uint8 array, caption) pair.
    """
    run = wandb.init(
        project=cfg.logger.project,
        entity=cfg.logger.entity,
        id=run_id,
        name=name,
        group="analisis",
        job_type="analysis",
        tags=["analisis"],
        notes=notes,
        resume="allow",
        dir=str(resolve_path(cfg.logger.save_dir)),
    )
    payload = {key: wandb.Plotly(fig) for key, fig in (figures or {}).items()}
    payload.update({key: wandb.Table(dataframe=df.reset_index()) for key, df in (tables or {}).items()})
    payload.update({key: wandb.Image(array, caption=caption) for key, (array, caption) in (images or {}).items()})
    run.log(payload)
    url = run.url
    run.finish()
    print("Analisis registrado en W&B:", url)
