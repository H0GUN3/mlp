import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
OUT = Path(__file__).resolve().parent / "fig"
EQUATIONS = {
    "eq1": r"$\hat{\mathbf{y}}^{S}_{i} = \mathbf{W}\,\mathbf{z}_{i} + \mathbf{b}$",
    "eq2": r"$\min_{\mathbf{W},\,\mathbf{b}}\ \sum_{i=1}^{N} \left\Vert \hat{\mathbf{y}}^{T}_{i} - \hat{\mathbf{y}}^{S}_{i} \right\Vert_2^{2} + \alpha \left\Vert \mathbf{W} \right\Vert_F^{2}$",
    "eq3": r"$s = \frac{1}{C}\sum_{c=1}^{C} \left( e^{\mathrm{time}}_{c} + 0.05\, e^{\mathrm{freq}}_{c} \right)$",
}
for name, tex in EQUATIONS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=30, color="#111111")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    print(name, "ok")
