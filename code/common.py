"""Shared paths and plot style."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# Problem setup shared by steps 2 and 3
M = 50          # elements per half -> 2M = 100-element filled array
D_SPACING = 0.5 # wavelengths
U0 = 0.025      # sidelobe region is |u| >= U0 (full-array first null is at 0.02)


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
    })
