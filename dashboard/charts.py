"""Plotly figures for the dashboard. Each function draws the rows it is given."""

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# The CPU is the baseline, so it is grey. Colour is kept for the GPUs.
DEVICE_COLORS = {"cpu": "#737a83", "cuda": "#4f8a10", "mps": "#1f5fbf"}
SHORT_NAMES = {"cpu": "CPU", "cuda": "CUDA GPU", "mps": "Apple GPU"}
INK, MUTED, GRID, AXIS = "#16191d", "#5f666e", "#eceef0", "#aab0b7"
FONT = "IBM Plex Sans, Helvetica Neue, Arial, sans-serif"
FAMILIES = [
    "Matrix multiply", "Elementwise", "Reduction", "Sort",
    "MLP inference", "CNN inference", "MLP training", "CNN training",
]
LABEL_GAP_PX = 16


def _style(figure: go.Figure, height: int, margin: dict) -> None:
    figure.update_layout(
        height=height, margin=margin, showlegend=False,
        paper_bgcolor="white", plot_bgcolor="white",
        font={"family": FONT, "size": 13, "color": INK},
        hoverlabel={"bgcolor": "white", "bordercolor": AXIS,
                    "font": {"family": FONT, "size": 13, "color": INK}},
    )
    ticks = {"tickfont": {"color": MUTED, "size": 12}, "zeroline": False, "fixedrange": True}
    figure.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", ticklen=4,
                        tickcolor=AXIS, tickangle=0, **ticks)
    figure.update_yaxes(gridcolor=GRID, **ticks)


def _axis_titles(figure: go.Figure, x: str, y: str) -> None:
    """Put the y title above the plot, reading left to right, instead of rotating it."""
    figure.update_xaxes(title={"text": x, "font": {"color": MUTED, "size": 12}, "standoff": 8})
    figure.add_annotation(x=0, xref="paper", xanchor="left", xshift=-46, y=1, yref="paper",
                          yanchor="bottom", yshift=10, text=y, showarrow=False,
                          font={"color": MUTED, "size": 12})


def short_number(value: float) -> str:
    """10000 -> 10K, so size labels fit under small panels."""
    for limit, suffix in ((1_000_000, "M"), (10_000, "K")):
        if value >= limit:
            return f"{value / (1000 if suffix == 'K' else limit):g}{suffix}"
    return f"{value:,.0f}"


def speedup_label(value: float) -> str:
    return f"{value:.0f}×" if value >= 10 else f"{value:.1f}×" if value >= 1 else f"{value:.2f}×"


def _lines(frame: pd.DataFrame):
    """One group per device and precision, with full precision first."""
    groups = frame.groupby(["device", "dtype"], dropna=False)
    for (device, dtype), group in sorted(groups, key=lambda g: (g[0][0], g[0][1] == "float16")):
        name = SHORT_NAMES[device] + (", float16" if dtype == "float16" else "")
        yield device, dtype == "float16", name, group


def _line_style(device: str, half: bool) -> dict:
    """float16 keeps the device colour and is told apart by a dotted line and open markers."""
    color = DEVICE_COLORS[device]
    return {
        "line": {"color": color, "width": 2, "dash": "dot" if half else "solid"},
        "marker": {"size": 7, "color": "white" if half else color,
                   "line": {"color": color, "width": 2}},
    }


def crossover_panels(pairs: pd.DataFrame) -> go.Figure:
    """GPU speed relative to the CPU as the work grows, one panel per kind of workload."""
    present = list(dict.fromkeys(pairs["family"]))
    families = [name for name in FAMILIES if name in present]
    families += [name for name in present if name not in FAMILIES]
    columns = min(4, len(families))
    rows = math.ceil(len(families) / columns)
    figure = make_subplots(rows=rows, cols=columns, shared_yaxes=True,
                           horizontal_spacing=0.035, vertical_spacing=0.30 / rows)
    low = math.log10(min(0.5, pairs["speedup"].min())) - 0.45
    high = math.log10(max(2.0, pairs["speedup"].max())) + 0.30

    for index, family in enumerate(families):
        row, column = index // columns + 1, index % columns + 1
        panel = pairs[pairs["family"] == family]
        sizes = sorted(panel["scale"].unique())
        position = {size: number for number, size in enumerate(sizes)}
        for device, group in panel.groupby("device"):
            group = group.sort_values("scale")
            color = DEVICE_COLORS[device]
            last = len(group) - 1
            figure.add_scatter(
                x=group["scale"].map(position), y=group["speedup"], row=row, col=column,
                mode="lines+markers+text", line={"color": color, "width": 2},
                marker={"size": 8, "line": {"color": color, "width": 2},
                        "color": ["white" if noisy else color for noisy in group["noisy"]]},
                # First and last values only. Hovering gives the rest.
                text=[speedup_label(value) if i in (0, last) else ""
                      for i, value in enumerate(group["speedup"])],
                textposition=["bottom center" if i == 0 and last > 0 else "top center"
                              for i in range(len(group))],
                textfont={"color": INK, "size": 12}, cliponaxis=False,
                customdata=group[["case", "cpu_median_ms", "gpu_median_ms"]],
                hovertemplate=(
                    f"<b>%{{customdata[0]}}</b><br>{SHORT_NAMES[device]}: "
                    "%{y:.2f}× the CPU's speed<br>CPU %{customdata[1]:.3f} ms, "
                    "GPU %{customdata[2]:.3f} ms<extra></extra>"
                ),
            )
        axis = "" if index == 0 else str(index + 1)
        figure.add_annotation(text=f"<b>{family}</b>", x=0, xref=f"x{axis} domain", xanchor="left",
                              y=1, yref=f"y{axis} domain", yanchor="bottom", yshift=8,
                              showarrow=False, font={"size": 13, "color": INK})
        figure.update_xaxes(row=row, col=column, range=[-0.45, len(sizes) - 0.55],
                            tickvals=list(position.values()),
                            ticktext=[short_number(size) for size in sizes])

    _style(figure, 60 + 235 * rows, {"l": 48, "r": 12, "t": 34, "b": 30})
    figure.update_yaxes(type="log", range=[low, high], tickvals=[0.1, 1, 10, 100],
                        ticktext=["0.1×", "1×", "10×", "100×"])
    # Everything under the line is work the CPU finishes first.
    figure.add_hrect(y0=10 ** (low - 1), y1=1, fillcolor="#f4f5f6", line_width=0, layer="below",
                     row="all", col="all")
    figure.add_hline(y=1, line={"color": INK, "width": 1}, layer="below", row="all", col="all")
    return figure


def _label_line_ends(figure: go.Figure, ends: list[tuple[str, float]], plot_px: float) -> None:
    """Name each line at its right end, pushing labels apart where lines finish close together.

    ends holds (name, height from 0 to 1 within the plot).
    """
    previous = None
    for name, height in sorted(ends, key=lambda end: end[1]):
        pixel = height * plot_px
        if previous is not None:
            pixel = max(pixel, previous + LABEL_GAP_PX)
        previous = pixel
        figure.add_annotation(x=1, xref="paper", xanchor="left", xshift=4, y=0, yref="paper",
                              yanchor="middle", yshift=pixel, text=name, showarrow=False,
                              font={"size": 12, "color": INK})


def scaling_chart(
    frame: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, log_y: bool = False
) -> go.Figure:
    """One line per device and precision against problem size."""
    frame = frame.dropna(subset=[y])
    height, margin = 320, {"l": 48, "r": 122, "t": 40, "b": 48}
    if log_y:
        low = math.floor(math.log10(frame[y].min()))
        high = math.log10(frame[y].max()) + 0.15
    else:
        low, high = 0.0, float(frame[y].max()) * 1.08

    figure, ends = go.Figure(), []
    sizes = sorted(frame[x].unique())
    position = {size: number for number, size in enumerate(sizes)}
    for device, half, name, group in _lines(frame):
        group = group.sort_values(x)
        figure.add_scatter(
            x=group[x].map(position), y=group[y], mode="lines+markers", name=name,
            customdata=group[x], cliponaxis=False, **_line_style(device, half),
            hovertemplate=f"<b>{name}</b><br>{x_title} %{{customdata:,}}<br>"
                          f"%{{y:,.3~f}} {y_title}<extra></extra>",
        )
        value = math.log10(group[y].iloc[-1]) if log_y else group[y].iloc[-1]
        ends.append((name, (value - low) / (high - low)))

    _style(figure, height, margin)
    _axis_titles(figure, x_title, y_title)
    figure.update_xaxes(tickvals=list(position.values()), ticktext=[f"{int(s):,}" for s in sizes],
                        range=[-0.15, len(sizes) - 0.95])
    if log_y:
        powers = range(low, math.floor(high) + 1)
        figure.update_yaxes(type="log", range=[low, high], tickvals=[10.0**p for p in powers],
                            ticktext=[f"{10.0**p:,g}" for p in powers])
    else:
        figure.update_yaxes(range=[low, high], nticks=6, tickformat="~s" if high > 9999 else ",")
    _label_line_ends(figure, ends, height - margin["t"] - margin["b"])
    return figure


def tradeoff_chart(frame: pd.DataFrame) -> go.Figure:
    """Time per batch against throughput. Moving right along a line means a larger batch."""
    figure = go.Figure()
    for device, half, name, group in _lines(frame):
        group = group.sort_values("batch_size")
        figure.add_scatter(
            x=group["median_ms"], y=group["throughput"], mode="lines+markers+text", name=name,
            text=["" if half else f"{int(size)}" for size in group["batch_size"]],
            # The GPU's first point sits close to the CPU line, so its label goes below.
            textposition=["bottom center" if device == "cpu" or i == 0 else "top center"
                          for i in range(len(group))],
            textfont={"size": 11, "color": MUTED}, customdata=group["batch_size"],
            cliponaxis=False, **_line_style(device, half),
            hovertemplate=f"<b>{name}</b><br>Batch %{{customdata}}<br>%{{x:,.2f}} ms per batch<br>"
                          "%{y:,.0f} samples/s<extra></extra>",
        )
    _style(figure, 320, {"l": 48, "r": 24, "t": 40, "b": 48})
    _axis_titles(figure, "Median time per batch, ms (log scale)", "Samples per second")
    low = math.log10(frame["median_ms"].min()) - 0.1
    high = math.log10(frame["median_ms"].max()) + 0.1
    ticks = [value for power in range(-3, 6) for value in (10.0**power, 3 * 10.0**power)
             if low <= math.log10(value) <= high]
    figure.update_xaxes(type="log", range=[low, high], tickvals=ticks,
                        ticktext=[f"{tick:,g}" for tick in ticks])
    top = float(frame["throughput"].max()) * 1.12
    figure.update_yaxes(range=[-0.08 * top, top], nticks=6,
                        tickformat="~s" if top > 9999 else ",")
    return figure


def history_chart(frame: pd.DataFrame) -> go.Figure:
    """Median per run for one case. Runs are evenly spaced, in the order they were made."""
    frame = frame.sort_values("started_at")
    runs = list(dict.fromkeys(frame["run_id"]))
    labels = frame.drop_duplicates("run_id")["started_at"].dt.strftime("%d %b<br>%H:%M")
    figure = go.Figure()
    for (device, machine), group in frame.groupby(["device", "device_name"]):
        color = DEVICE_COLORS[device]
        figure.add_scatter(
            x=[runs.index(run) for run in group["run_id"]], y=group["median_ms"],
            mode="lines+markers", line={"color": color, "width": 2},
            marker={"size": 8, "color": color},
            error_y={"type": "data", "array": group["p95_ms"] - group["median_ms"],
                     "arrayminus": group["median_ms"] - group["min_ms"], "thickness": 1,
                     "width": 5, "color": color},
            hovertemplate=f"<b>{machine}</b><br>median %{{y:.3f}} ms<extra></extra>",
        )
        # Named above its first point, because different machines appear in different runs.
        figure.add_annotation(x=runs.index(group["run_id"].iloc[0]), y=group["p95_ms"].iloc[0],
                              text=machine if device != "cpu" else f"{machine} CPU",
                              showarrow=False, xanchor="left", xshift=-4, yanchor="bottom",
                              yshift=5, font={"size": 12, "color": INK})
    _style(figure, 320, {"l": 48, "r": 24, "t": 40, "b": 60})
    _axis_titles(figure, "Run start (UTC)", "Milliseconds")
    figure.update_xaxes(tickvals=list(range(len(runs))), ticktext=list(labels),
                        range=[-0.15, max(len(runs) - 1, 1) + 0.15])
    figure.update_yaxes(range=[0, float(frame["p95_ms"].max()) * 1.2], nticks=6)
    return figure
