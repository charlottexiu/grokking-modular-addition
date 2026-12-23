"""Shared matplotlib settings, so that figure text stays readable at the size printed in the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HALF = (8, 3.1)   # two panels side by side
THIRD = (9, 2.9)  # three panels side by side


def apply():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Times New Roman" if "Times New Roman" in installed else "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
    })
