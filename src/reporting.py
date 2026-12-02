"""Tables of the training runs and charts, shared by the notebooks of the models.

The charts are plotly figures. Each one is shown in the notebook (it is stored inside the .ipynb, so it
can be seen without a W&B account) and the same figure is logged to a W&B "analysis" run
(job_type "analysis", group "analisis"). Every analysis run has a fixed id and is opened with
resume="allow", so executing the notebook again updates the same run instead of creating a duplicate.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import wandb
from plotly.subplots import make_subplots

from src.utils import resolve_path

# Categorical colors in a fixed order (validated palette: the first three are distinguishable with
# color vision deficiencies). Train is always slot 1 and validation slot 2.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TRAIN_COLOR, VAL_COLOR, GUIDE_COLOR = COLORS[0], COLORS[1], "#898781"
LAYOUT = dict(template="plotly_white", font=dict(size=12), hovermode="x unified",
              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def runs_table(results, metrics=("loss", "acc")):
    """One row per run with its best epoch (lowest val/loss) and the test metrics.

    results maps a run name to the dict returned by src.training.run_experiment.
    """
    rows = []
    for name, r in results.items():
        row = {
            "corrida": name,
            "epocas": r["epochs"],
            "parada temprana": r["stopped_early"],
            "mejor epoca": r["best_epoch"],
        }
        for metric in metrics:
            for stage in ("train", "val"):
                row[f"{stage}/{metric}"] = r["best"].get(f"{stage}/{metric}")
            row[f"test/{metric}"] = r["test"].get(f"test/{metric}")
        row["minutos"] = r["minutes"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("corrida")


def train_val_figure(results, metrics, title, max_cols=5):
    """Grid with one panel per run and metric, each with the train and validation curves. Runs go in
    columns (at most max_cols per block of rows) and metrics in rows. metrics is a list of
    (metric, label, log_y). The dotted line marks the best epoch."""
    names = list(results)
    cols = min(len(names), max_cols)
    blocks = -(-len(names) // cols)  # ceil
    n_rows = blocks * len(metrics)
    titles = [""] * (n_rows * cols)
    for k, name in enumerate(names):
        for i, (_, label, _) in enumerate(metrics):
            titles[((k // cols) * len(metrics) + i) * cols + k % cols] = f"{name}<br>{label}"
    fig = make_subplots(rows=n_rows, cols=cols, subplot_titles=titles,
                        vertical_spacing=min(0.12, 0.5 / n_rows), horizontal_spacing=0.05)
    for k, name in enumerate(names):
        j = k % cols + 1
        history = results[name]["history"]
        epochs = [h["epoch"] for h in history]
        for m, (metric, label, log_y) in enumerate(metrics):
            i = (k // cols) * len(metrics) + m + 1
            for stage, color, dash, stage_name in (("train", TRAIN_COLOR, "solid", "entrenamiento"),
                                                   ("val", VAL_COLOR, "dash", "validacion")):
                fig.add_trace(go.Scatter(
                    x=epochs, y=[h.get(f"{stage}/{metric}") for h in history], mode="lines",
                    name=stage_name, legendgroup=stage, showlegend=(i == 1 and j == 1),
                    line=dict(color=color, width=2, dash=dash),
                    hovertemplate=f"{stage_name}: %{{y:.4g}}<extra></extra>"), row=i, col=j)
            fig.add_vline(x=results[name]["best_epoch"], line=dict(color=GUIDE_COLOR, width=1, dash="dot"), row=i, col=j)
            if log_y:
                fig.update_yaxes(type="log", row=i, col=j)
            fig.update_xaxes(title_text="epoca" if m == len(metrics) - 1 else None, row=i, col=j)
    fig.update_annotations(font_size=10)
    fig.update_layout(**LAYOUT, title=title, height=260 * n_rows + 120)
    return fig


def runs_figure(results, key, label, log_y=False, title=None):
    """One line per run with the same metric (e.g. val/loss) by epoch, colors in fixed order.
    Only for a few runs (at most 8 colors), for more runs use best_metric_figure."""
    assert len(results) <= len(COLORS), "too many runs for distinct colors, use best_metric_figure"
    fig = go.Figure()
    for color, (name, r) in zip(COLORS, results.items()):
        fig.add_trace(go.Scatter(
            x=[h["epoch"] for h in r["history"]], y=[h.get(key) for h in r["history"]], mode="lines",
            name=name, line=dict(color=color, width=2), hovertemplate=f"{name}: %{{y:.4g}}<extra></extra>"))
    fig.update_layout(**LAYOUT, title=title or label, xaxis_title="epoca", yaxis_title=label, height=420)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def best_metric_figure(results, key, title, value_format=".3g", log_x=False):
    """Horizontal bars with the value of a metric at the best epoch of every run, to compare many runs."""
    df = pd.DataFrame({"corrida": list(results), key: [r["best"].get(key) for r in results.values()]})
    fig = bar_figure(df, "corrida", key, title, value_format)
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def bar_figure(df, label, value, title, value_format=".3g"):
    """Horizontal bars, one per row of the DataFrame, with the value written at the end of each bar."""
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", marker=dict(color=COLORS[0]),
        text=[format(v, value_format) for v in df[value]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:" + value_format + "}<extra></extra>"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, xaxis_title=value,
                      yaxis=dict(autorange="reversed"), height=110 + 45 * len(df), margin=dict(r=80))
    return fig


def grouped_bar_figure(df, label, values, title, value_format=".3g", value_title=None):
    """Horizontal grouped bars: one group per row of the DataFrame and one bar per column in values,
    colors in fixed order."""
    fig = go.Figure()
    for color, value in zip(COLORS, values):
        fig.add_trace(go.Bar(
            x=df[value], y=df[label], orientation="h", name=value, marker=dict(color=color),
            text=[format(v, value_format) for v in df[value]], textposition="outside", cliponaxis=False,
            hovertemplate=f"{value}: %{{x:{value_format}}}<extra></extra>"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, barmode="group", xaxis_title=value_title,
                      yaxis=dict(autorange="reversed"), height=120 + 32 * len(df) * len(values), margin=dict(r=80))
    return fig


def distance_box_figure(df, title, group="category", value="distancia", hue="tipo", log_y=True, order=None):
    """Box plots of a distance by group (e.g. category), one box per hue level (e.g. normal and anomalous)."""
    fig = go.Figure()
    for color, level in zip(COLORS, (order or sorted(df[hue].unique()))):
        part = df[df[hue] == level]
        fig.add_trace(go.Box(x=part[group], y=part[value], name=level, marker=dict(color=color, size=3),
                             line=dict(width=1.5), boxpoints="outliers"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, boxmode="group", yaxis_title=value, height=460)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def scatter_figure(df, x, y, label, title, x_title=None, y_title=None, log_x=False):
    """One labeled point per row (at most 8 rows), colors in fixed order, e.g. F1 against parameters."""
    fig = go.Figure()
    for color, (_, row) in zip(COLORS, df.iterrows()):
        fig.add_trace(go.Scatter(x=[row[x]], y=[row[y]], mode="markers+text", name=str(row[label]),
                                 text=[str(row[label])], textposition="top center", marker=dict(color=color, size=12),
                                 hovertemplate=f"{row[label]}: %{{x:.3g}}, %{{y:.3f}}<extra></extra>"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, xaxis_title=x_title or x, yaxis_title=y_title or y,
                      height=460, showlegend=False)
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def points_figure(df, x, y, color, title, order, x_title=None, y_title=None, hover=None):
    """2D scatter of many points colored by a categorical column (at most 8 levels, in the given order)."""
    assert len(order) <= len(COLORS)
    fig = go.Figure()
    for c, level in zip(COLORS, order):
        part = df[df[color] == level]
        fig.add_trace(go.Scattergl(
            x=part[x], y=part[y], mode="markers", name=f"{level} ({len(part)})",
            marker=dict(color=c, size=6, opacity=0.75, line=dict(width=0.5, color="white")),
            text=part[hover] if hover else None,
            hovertemplate=("%{text}<extra></extra>" if hover else f"{level}<extra></extra>")))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, xaxis_title=x_title or x,
                      yaxis_title=y_title or y, height=520)
    return fig


def k_distance_figure(k_distances_by_name, eps_by_name, k, title):
    """Sorted k-distance graph of each projection, with a horizontal line at the eps chosen at its knee."""
    fig = make_subplots(rows=1, cols=len(k_distances_by_name), subplot_titles=list(k_distances_by_name))
    for j, (name, dist) in enumerate(k_distances_by_name.items(), start=1):
        fig.add_trace(go.Scatter(x=np.arange(len(dist)), y=dist, mode="lines", line=dict(color=COLORS[0], width=2),
                                 name=name, showlegend=False,
                                 hovertemplate=f"punto %{{x}}: distancia al vecino {k} %{{y:.3f}}<extra></extra>"),
                      row=1, col=j)
        fig.add_hline(y=eps_by_name[name], line=dict(color=COLORS[1], width=1.5, dash="dash"), row=1, col=j,
                      annotation_text=f"eps = {eps_by_name[name]:.3f}", annotation_position="top left")
        fig.update_xaxes(title_text="puntos ordenados", row=1, col=j)
        fig.update_yaxes(title_text=f"distancia al vecino {k}", row=1, col=j)
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, height=420)
    return fig


def lines_figure(df, x, y, group, title, x_title=None, y_title=None):
    """One line per group of a long DataFrame (columns x, y and group), colors in fixed order."""
    fig = go.Figure()
    for color, (name, part) in zip(COLORS, df.groupby(group, sort=False)):
        fig.add_trace(go.Scatter(x=part[x], y=part[y], mode="lines+markers", name=str(name),
                                 line=dict(color=color, width=2), marker=dict(size=8),
                                 hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>"))
    fig.update_layout(**LAYOUT, title=title, xaxis_title=x_title or x, yaxis_title=y_title or y, height=420)
    return fig


def heatmap_figure(df, title, value_format=".2f", colorbar_title=None):
    """Heatmap of a DataFrame (rows by columns) in one sequential hue, with the value written in each cell."""
    fig = go.Figure(go.Heatmap(
        z=df.values, x=list(df.columns), y=list(df.index), colorscale="Blues",
        text=[[format(v, value_format) for v in row] for row in df.values], texttemplate="%{text}",
        colorbar=dict(title=colorbar_title), hovertemplate="%{y} | %{x}: %{z:" + value_format + "}<extra></extra>"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title=title, yaxis=dict(autorange="reversed"),
                      height=140 + 34 * len(df))
    return fig


def log_figures(cfg, run_id, name, notes, figures):
    """Log plotly figures to the W&B analysis run of a notebook section and print its link.

    figures maps a W&B key (e.g. "curvas/modelo_a") to a plotly figure.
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
        settings=wandb.Settings(silent=True),  # only the link printed below is shown in the notebook
    )
    run.log({key: wandb.Plotly(fig) for key, fig in figures.items()})
    url = run.url
    run.finish()
    print("Graficos registrados en W&B:", url)
