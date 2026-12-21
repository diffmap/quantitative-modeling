"""Shared figure style and output helpers for the project notebooks.

Each notebook writes its figures to `figures/` and its tables to `tables/`.
The LaTeX report of the project includes these files, so the report and the notebook show the same results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

# Categorical colors in a fixed order. Lines also use a different dash pattern for each series,
# because 4 colors on one plot are not fully separable for color-blind readers.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"]
SERIES_DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e1"


def use_report_style() -> None:
    """Set the matplotlib style that all project figures use."""
    mpl.rcParams.update(
        {
            "figure.figsize": (7.0, 3.4),
            "figure.dpi": 110,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "axes.prop_cycle": mpl.cycler(color=SERIES_COLORS[:4], linestyle=SERIES_DASHES[:4]),
        }
    )


def save_figure(fig: plt.Figure, name: str, folder: str | Path = "figures") -> Path:
    """Write the figure as a vector PDF for the LaTeX report and return the path."""
    path = Path(folder) / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def _latex_escape(text: object) -> str:
    out = str(text)
    for char, replacement in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                              ("$", r"\$"), ("#", r"\#"), ("_", r"\_")]:
        out = out.replace(char, replacement)
    return out


def save_table(table: pd.DataFrame, name: str, digits: int = 2,
               folder: str | Path = "tables") -> Path:
    """Write the table as a LaTeX booktabs tabular and return the path.

    The report puts the tabular in a table environment and adds the caption.
    """
    columns = [_latex_escape(table.index.name or "")] + [_latex_escape(c) for c in table.columns]
    lines = [
        r"\begin{tabular}{l" + "r" * len(table.columns) + "}",
        r"\toprule",
        " & ".join(columns) + r" \\",
        r"\midrule",
    ]
    for label, row in table.iterrows():
        cells = [f"{v:,.{digits}f}" if isinstance(v, float) else _latex_escape(v) for v in row]
        lines.append(" & ".join([_latex_escape(label), *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path = Path(folder) / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path
