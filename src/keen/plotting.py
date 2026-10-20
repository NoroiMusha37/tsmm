from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"

STYLE = {
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 200,
}


def new_figure(nrows: int = 1, ncols: int = 1, width: float = 6.4, height: float = 3.4) -> tuple[Figure, object]:
    plt.rcParams.update(STYLE)
    return plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)


def save_figure(fig: Figure, name: str, root: Path = FIGURES_DIR) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"{name}.{ext}" for ext in ("pdf", "png")]
    for path in paths:
        fig.savefig(path, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    plt.close(fig)
    return paths
