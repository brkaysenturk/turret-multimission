"""Turret Multi-Mission platformu icin birlesik IEEE / Lisans Tezi Matplotlib stili."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE: dict[str, str] = {
    "navy": "#1B4F72",
    "crimson": "#A93226",
    "teal": "#117A65",
    "amber": "#B9770E",
    "purple": "#6C3483",
    "slate": "#4A5568",
    "light_gray": "#94A3B8",
    "sky": "#2E86C1",
    "emerald": "#1E8449",
    "coral": "#C0392B",
    "indigo": "#3B5998",
    "charcoal": "#1E293B",
}


def apply_thesis_style() -> None:
    """Configure global Matplotlib rcParams for publication-grade thesis plots."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#2E3440",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D8DEE9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#0F172A",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.fancybox": True,
            "figure.titlesize": 13.0,
            "figure.titleweight": "bold",
            "lines.linewidth": 1.8,
            "patch.linewidth": 0.9,
            "savefig.dpi": 300,
        }
    )


def style_axes(
    ax: plt.Axes | Iterable[plt.Axes],
    *,
    keep_box: bool = False,
    grid_axis: str = "both",
    grid: bool = True,
) -> None:
    """Apply consistent thesis spine, tick, and grid styling to one or more axes."""
    axes_list = list(ax) if isinstance(ax, (list, tuple)) else [ax]
    for item in axes_list:
        item.set_axisbelow(True)
        item.spines["top"].set_visible(keep_box)
        item.spines["right"].set_visible(keep_box)
        item.spines["left"].set_color("#2E3440")
        item.spines["bottom"].set_color("#2E3440")
        if keep_box:
            item.spines["top"].set_color("#2E3440")
            item.spines["right"].set_color("#2E3440")
        if grid:
            item.grid(
                True,
                axis=grid_axis,
                color="#D8DEE9",
                linestyle="--",
                linewidth=0.6,
                alpha=0.75,
            )
        else:
            item.grid(False)


def style_table(
    tbl: mpl.table.Table,
    *,
    header_bg: str = "#1B4F72",
    stripe_bg: str = "#F8FAFC",
    border_color: str = "#CBD5E1",
    font_size: float = 9.0,
) -> None:
    """Style a Matplotlib table with clean IEEE booktabs-inspired formatting."""
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    cells = tbl.get_celld()
    for (row, _col), cell in cells.items():
        cell.set_edgecolor(border_color)
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor(header_bg)
            cell.set_text_props(weight="bold", color="#FFFFFF")
        else:
            cell.set_facecolor(stripe_bg if row % 2 == 1 else "#FFFFFF")
            cell.set_text_props(color="#0F172A")


def safe_savefig(
    fig: plt.Figure,
    path: str | Path,
    dpi: int = 300,
    pad_inches: float = 0.14,
) -> Path:
    """Save figure atomically at publication DPI and close it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}_tmp{out.suffix}")
    fig.savefig(
        str(tmp),
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="#FFFFFF",
    )
    tmp.replace(out)
    plt.close(fig)
    return out
