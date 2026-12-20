"""Plotly figures for the dashboard. Each function takes a results frame and draws it as is."""

import pandas as pd
import plotly.graph_objects as go

from gpuinsight.analytics.analysis import DEVICE_LABELS

# Colour always follows the device, whatever the filters show.
DEVICE_COLORS = {"cpu": "#257de0", "cuda": "#00b894", "mps": "#f47230"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(figure: go.Figure, x_title: str, y_title: str, height: int = 340) -> go.Figure:
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False,
            "tickfont": {"color": MUTED}, "title_font": {"color": MUTED, "size": 13}}
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 36, "b": 8},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK, "size": 13},
        hoverlabel={"bgcolor": "white", "font": {"color": INK}},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom",
                "font": {"color": INK}},
        showlegend=True,
    )
    figure.update_xaxes(title_text=x_title, automargin=True, **axis)
    figure.update_yaxes(title_text=y_title, automargin=True, **axis)
    return figure


def _lines(frame: pd.DataFrame):
    """One group per device and precision, with full precision first."""
    groups = frame.groupby(["device", "dtype"], dropna=False)
    for (device, dtype), group in sorted(groups, key=lambda g: (g[0][0], g[0][1] == "float16")):
        yield device, dtype, group


def speedup_chart(pairs: pd.DataFrame) -> go.Figure:
    """One dot per comparable pair, on a log axis so 2x faster and 2x slower look equally far."""
    ordered = pairs.sort_values("speedup")
    figure = go.Figure()
    for device, group in ordered.groupby("device", sort=False):
        figure.add_scatter(
            x=group["speedup"], y=group["case"], mode="markers", name=DEVICE_LABELS[device],
            marker={"size": 11, "color": DEVICE_COLORS[device],
                    "symbol": ["circle-open" if noisy else "circle" for noisy in group["noisy"]],
                    "line": {"width": 2, "color": DEVICE_COLORS[device]}},
            customdata=group[["cpu_median_ms", "gpu_median_ms"]],
            hovertemplate="%{y}<br>%{x:.2f}× CPU speed<br>CPU %{customdata[0]:.3f} ms, "
                          "GPU %{customdata[1]:.3f} ms<extra></extra>",
        )
    figure.add_vline(x=1, line={"color": MUTED, "width": 1.5, "dash": "dash"})
    # On a log axis Plotly places annotations by exponent, so x=0 means 10^0 = 1.
    figure.add_annotation(x=0, y=1, yref="paper", yanchor="bottom", showarrow=False,
                          text="Same speed as CPU", font={"color": MUTED})
    _style(figure, "Speed relative to CPU (log scale)", "", 120 + 24 * ordered["case"].nunique())
    figure.update_xaxes(type="log", tickvals=[0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100],
                        ticktext=["0.05×", "0.1×", "0.25×", "0.5×", "1×", "2×", "5×", "10×",
                                  "25×", "50×", "100×"])
    figure.update_yaxes(categoryorder="array", categoryarray=list(dict.fromkeys(ordered["case"])))
    return figure


def scaling_chart(
    frame: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, log_y: bool = False
) -> go.Figure:
    """A line per device. Half precision uses the same colour with a dotted line."""
    figure = go.Figure()
    for device, dtype, group in _lines(frame):
        group = group.dropna(subset=[y]).sort_values(x)
        if group.empty:
            continue
        half = dtype == "float16"
        figure.add_scatter(
            x=group[x], y=group[y], mode="lines+markers",
            name=DEVICE_LABELS[device] + (", half precision" if half else ""),
            line={"color": DEVICE_COLORS[device], "width": 2, "dash": "dot" if half else "solid"},
            marker={"size": 8, "symbol": "diamond" if half else "circle"},
            hovertemplate="%{x:,}: %{y:,.4~g}",
        )
    _style(figure, x_title, y_title)
    sizes = sorted(frame[x].dropna().unique())
    figure.update_xaxes(type="log", tickvals=sizes, ticktext=[f"{int(size):,}" for size in sizes])
    figure.update_yaxes(**({"type": "log", "dtick": 1} if log_y else {"rangemode": "tozero"}))
    figure.update_layout(hovermode="x unified")
    return figure


def tradeoff_chart(frame: pd.DataFrame) -> go.Figure:
    """Latency against throughput. Each point is a batch size."""
    figure = go.Figure()
    for device, dtype, group in _lines(frame):
        group = group.sort_values("batch_size")
        half = dtype == "float16"
        figure.add_scatter(
            x=group["median_ms"], y=group["throughput"], mode="lines+markers+text",
            name=DEVICE_LABELS[device] + (", half precision" if half else ""),
            # Only the largest batch is labelled. Hovering gives the rest.
            text=[""] * (len(group) - 1) + [f"batch {int(group['batch_size'].iloc[-1])}"],
            textposition="top center",
            textfont={"color": MUTED, "size": 12},
            line={"color": DEVICE_COLORS[device], "width": 2, "dash": "dot" if half else "solid"},
            marker={"size": 8, "symbol": "diamond" if half else "circle"},
            customdata=group["batch_size"],
            hovertemplate="Batch %{customdata}<br>%{x:.2f} ms per batch<br>"
                          "%{y:,.0f} samples/s<extra></extra>",
        )
    _style(figure, "Median time per batch, ms (log scale)", "Samples per second", 380)
    figure.update_xaxes(type="log", dtick=1)
    figure.update_yaxes(rangemode="tozero")
    return figure


def history_chart(frame: pd.DataFrame) -> go.Figure:
    """Median per run for one case. Separate lines per machine, so hosts are never joined up."""
    figure = go.Figure()
    symbols = ("circle", "square", "diamond", "triangle-up", "cross")
    seen: dict[str, int] = {}
    for (device, name), group in frame.groupby(["device", "device_name"]):
        # Colour shows the device type, so two CPUs need different marker shapes.
        symbol = symbols[seen.get(device, 0) % len(symbols)]
        seen[device] = seen.get(device, 0) + 1
        group = group.sort_values("started_at")
        figure.add_scatter(
            x=group["started_at"], y=group["median_ms"], mode="lines+markers",
            name=f"{DEVICE_LABELS[device]}: {name}",
            line={"color": DEVICE_COLORS[device], "width": 2}, marker={"size": 9, "symbol": symbol},
            error_y={"type": "data", "array": group["p95_ms"] - group["median_ms"],
                     "arrayminus": group["median_ms"] - group["min_ms"], "thickness": 1,
                     "width": 4},
            hovertemplate="%{x|%d %b %Y %H:%M}<br>median %{y:.3f} ms<extra></extra>",
        )
    _style(figure, "Run start (UTC)", "Median time, ms")
    figure.update_yaxes(rangemode="tozero")
    return figure
