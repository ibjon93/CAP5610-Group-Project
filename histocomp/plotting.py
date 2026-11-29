"""One shared look for every figure in the project."""
import matplotlib

matplotlib.use("Agg")  # write figures to files; no pop-up windows
import matplotlib.pyplot as plt

# Colour roles: BLUE is the main series, ORANGE the second series,
# GREY is context (e.g. "all other classes"). Text uses INK / MUTED, never series colours.
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c2"
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e6e5e0"

# Fixed categorical order (never cycled): used when one chart needs several series
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Each method keeps the SAME colour in every figure of the project
METHOD_COLORS = {
    "jpeg_payload": BLUE,     # JPEG, header shared (our main baseline)
    "jpeg_file": ORANGE,      # JPEG, full file
    "coin": AQUA,             # COIN, one network per image (Step 3)
    "coinpp": "#6250d6",      # COIN++ (Step 4), violet  (latent 128 = main model)
    "coinpp_w256": "#008300", # COIN++ width 256, latent 128
    "coinpp_d256": "#e87ba4", # COIN++ latent 256, pink
    "coinpp_d512": "#eda100", # COIN++ latent 512, yellow
}


def apply_style():
    """Recessive axes, no top/right frame, tight saving."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
    })
